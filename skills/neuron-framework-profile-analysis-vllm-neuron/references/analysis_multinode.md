# Analyzing Serve Captures: DI Roles, Multi-Node, Gigakernel NEFFs

Steps for a short serve capture (a few rounds) of one large NEFF, taken per the
profiling skill's
[DI role](../../neuron-framework-profiling-vllm-neuron/references/serve_profiling.md#profiling-a-di-deployment)
and [multi-rank / multi-node](../../neuron-framework-profiling-vllm-neuron/references/serve_profiling.md#multi-rank--multi-node-capture)
sections. Three things differ from the long-session workflow in
[system-trace-queries.md](system-trace-queries.md):

- **The first and last executions in the window can be cold, skewed or truncated.** A
  fixed "drop the first N" rule throws away the whole capture or keeps a bad round.
  Classify each execution instead (§2).
- **Ranks are not equivalent across nodes.** Launch time differs, and the first cross-node
  collective of a round absorbs the difference. Report skew per rank and per node (§3).
- **One execution is a whole round.** A gigakernel decode NEFF runs every layer plus MTP
  and sampling; a DI prefill role runs one execution per request (one ISL-8192 chunk).
  The step is one execution (§4); per-layer cost comes from splitting it (§5).

**Single-node DI** (1P1D on one instance, the shape vLLM-Neuron's DI tests use): §0-2, §4
and §5 apply. §3 does not: there are no cross-node collectives and no cross-node skew. A
standalone replay is still impossible, because the TP collectives need the live server.

Inputs come from the profiling skill: `manifest.json` (`capture_context`: profiler config,
role, connector, `server_round_ms`) and `capture.json` (`target_neff_matched`), written by
its driver or by `profile_run.py --validate`
([Verify the capture](../../neuron-framework-profiling-vllm-neuron/SKILL.md#verify-the-capture-before-handing-it-off),
which also defines the trace hash). All rules of the SKILL.md verification discipline apply:
every compared number comes from the same capture (rule 2), and every computed metric is
shown with its query (rule 7). Tables are read with `read_table`
([SKILL.md Step 2](../SKILL.md#step-2-load-and-query-parquet)), which handles sharded
`Name_0..N.parquet`.

---

## 0. Ingest

| Requirement / failure | Symptom | Fix |
|---|---|---|
| `libnrt.so.1` on the loader path (off-device host) | `neuron-explorer view` exits at start with a shared-library load error | `dpkg-deb -x aws-neuronx-runtime-lib_*.deb /tmp/nrt && export LD_LIBRARY_PATH=/tmp/nrt/opt/aws/neuron/lib:$LD_LIBRARY_PATH`, same runtime version as the capture node |
| `--display-name` with `--ingest-only` | ingest refuses to run, or names profiles you cannot pair with a node | `--display-name <run>_decode_n<k>`, one per node |
| Host RAM and time | ingest OOM-killed, or 0-byte parquet ([traps](../../neuron-framework-profiling-vllm-neuron/references/traps.md#session-ntff-too-large-to-ingest)) | Budget 30-35× the NTFF (1.58 GB needed ~48 GB, 6.1 GB ~200 GB) and 20-30 min per 5 GB on a trn2 for one ingest at a time; concurrent ingests share the
CPU (5-6 at once: 50-54 min each for 3.4-5.7 GB). Prefer ingesting on the capture node once its server is down; bound it with `timeout` |
| Two ingests at once | the second refuses: "the running server uses …" | run one `--ingest-only` at a time, or give both the same `--data-path` |
| One ingest per node | two nodes' NTFFs in one `-d` dir give profiles you cannot tell apart | stage `capture_minimal/` per node: `*.pb`, `*.ntff`, the node's own NEFFs |
| Ingest panics (`Unknown Block ID`) on a valid-looking NTFF | no device profile | it depends on the capture ([traps](../../neuron-framework-profiling-vllm-neuron/references/traps.md#ntff-ingest-panics-with-unknown-block-id)): ingest another window from the same server (its own `<timestamp>/` directory: `profile_run.py --validate --session N`, then stage per SKILL.md 1a). Else ingest system-only (`*.pb` + NEFF, no NTFF): it still gives `nc_exec_running` rounds and `cc_running`, enough for §2's round check and §4's step |
| Device rounds stop while the system trace continues | fewer device executions than system rounds | the INSTRUCTION buffer filled ([traps](../../neuron-framework-profiling-vllm-neuron/references/traps.md#truncated-executions-and-the-instruction-buffer)): the last device execution is truncated and the device rounds are the first ones after arming (§2). The NTFF size alone does not show it |

```bash
for n in 0 1; do
  timeout 7200 neuron-explorer view -d "$STAGE/decode_n$n/capture_minimal" \
      --data-path "$NE/decode_n$n" --display-name "${RUN}_decode_n$n" --ingest-only
  find "$NE/decode_n$n" -name '*.parquet' -size 0 -print   # any output = failed ingest
done
```

---

## 1. Per-execution table

One row per execution of the **target** NEFF, per profiled node: device round from the
device profile's `execution_index`, host gaps from the system trace.

```python
import json, numpy as np, pandas as pd

def union_ns(s, e, lo=None, hi=None):
    s = np.asarray(s, np.int64); e = np.asarray(e, np.int64)
    if lo is not None:
        s, e = np.maximum(s, lo), np.minimum(e, hi); k = e > s; s, e = s[k], e[k]
    if not len(s): return 0
    o = np.argsort(s); s, e = s[o], e[o]; run = np.maximum.accumulate(e)
    new = np.r_[True, s[1:] > run[:-1]]; g = np.cumsum(new) - 1
    return int((pd.Series(run).groupby(g).max().to_numpy() - s[new]).sum())

def width(rg):
    try:
        v = json.loads(rg) if isinstance(rg, str) else rg
        return len(v[0]) if len(v) and hasattr(v[0], "__len__") else len(v)
    except Exception:
        return -1

inst = read_table(dev_d, "Instruction",
                  columns=["execution_index", "start_ts", "end_ts", "duration_ns", "engine",
                           "pcore_idx", "nki_source_location", "layer", "hbm_read_bytes"])
cc = read_table(dev_d, "CcOp")
cc = cc[cc.operation.astype(str).str.lower() != "invalid"].copy()
cc["key"] = cc.operation.astype(str) + "/w" + cc.replica_group.map(width).astype(str)

capture_instructions = len(inst)    # every NEFF in the capture fills the same buffer
EXEC_SPAN_MS = {}                   # execution_index -> runtime span (ms), see below
execs = []
for ex, g in inst.groupby("execution_index"):
    lo, hi = int(g.start_ts.min()), int(g.end_ts.max())
    c = cc[(cc.start_ts >= lo) & (cc.start_ts < hi)].sort_values("start_ts")
    execs.append({"execution_index": int(ex), "lo": lo, "hi": hi,
                  "device_ms": (hi - lo) / 1e6, "instructions": len(g),
                  "exec_span_ms": EXEC_SPAN_MS.get(int(ex)),   # runtime's span, if known
                  "cc_wall_ms": union_ns(c.start_ts, c.end_ts, lo, hi) / 1e6,
                  "ops": list(zip(c.key, c.duration_ns / 1e6))})
```

`EXEC_SPAN_MS` maps `execution_index` to the runtime's own span of that execution:
`ExecutionInfo` end − start, or the matching `nc_exec_running` slice of the system trace
(`{}` if neither is at hand). It catches an execution the buffer cut that is still the
largest in the capture. `ExecutionInfo` can list executions that have no instructions.
If its start/end is NaN (measured on a cut `max_iterations=1` window), use the matching
`nc_exec_running` duration; a NaN span left in comes back `suspect`, never `accept`.

If the session holds more than one NEFF (a barrier graph, another bucket), keep only the
target's executions: the ones whose instructions carry the target kernels'
`nki_source_location` (contains `_tkg` for decode, `_cte` for prefill, the rule and
counts of the profiling skill's phase check). `capture.json` `target_neff_matched: false` means the target never
ran in the window; re-capture rather than analyze.

---

## 2. Accept complete, warm executions

Classify with the profiling skill's
[`capture_checks.cold_capture_verdict`](../../neuron-framework-profiling-vllm-neuron/references/capture_checks.py),
so capture and analysis share one set of thresholds (defined there, not here):

```python
import sys; sys.path.insert(0, f"{PROFILING_SKILL}/references")
from capture_checks import cold_capture_verdict

ctx = json.load(open(f"{PROFILE_DIR}/manifest.json")).get("capture_context", {})
buf = ctx.get("profiler_buffer_env")                 # the SERVER's NEURON_RT_PROFILE_BUF_*
verdict = cold_capture_verdict(execs, server_round_ms=ctx.get("server_round_ms"),
                               buffer_env=buf if isinstance(buf, dict) else None,
                               capture_instructions=capture_instructions,
                               expected_instructions=ctx.get("complete_round_instructions"))
accepted = [execs[i] for i in verdict["accepted"]]
ONE_OFF = False   # True for a 1-prompt device-vs-system check: one complete round, no step
if ONE_OFF:
    assert len(accepted) == 1, "the one execution is not proven complete: re-capture"
else:
    assert verdict["usable_for_timing"], "fewer than 2 accepted executions: re-capture"
```

A one-off check compares its single accepted execution with the same execution's
`nc_exec_running`; never report it as a steady-state step.

- **`truncated`**: the profiler cut the execution. Under async scheduling it arms and stops
  while an execution is in flight, so the first and last recorded executions are often
  partial; a full INSTRUCTION buffer (§0) also ends the trace inside one, and a graph
  larger than the buffer is never recorded whole. Measured: gemma4 TP16 decode executions
  of 2.24 M and 0.66 M instructions against 2.74 M complete; gpt-oss ended on an 8.3 ms
  execution against 20.26 ms; a gemma4 TP16 prefill capture at default buffers held one
  execution of 8,388,571 instructions (the 2^23 capacity) and 694.7 ms against 735.0 ms.
  Pass `instructions`, `exec_span_ms` and the buffer env (as above). When no execution
  is shown complete (no runtime span, no `expected_instructions` from an earlier
  capture), a round far shorter than the server round is also caught, so pass
  `server_round_ms` (for a prefill role, the direct `max_tokens=1` TTFT). A lone cut
  execution is otherwise the "largest" and only these catch it (measured `max=1`: 2.5 M
  and 3.7 M of 8.86 M instructions in two runs, 359.9 ms against 751.9 ms). With none of
  them, a lone execution comes back `suspect`. `profiler_buffer_env: "unknown"`
  falls back to the default capacity: get the server's real value.
- **System-only rounds** (the ingest-panic fallback): pass `system_only=True`. The first
  and last rounds of the window carry profiler start and stop overhead (measured 1228.5
  and 1220.1 ms against 1209.4 ms steady) and come back `suspect`.
- **`cold`** needs both the first-ops signature and a round well above the server round;
  **`suspect`** has one of them. Exclude both from the step. On small graphs a cold round
  rarely exceeds the round threshold, so it shows as `suspect` (gpt-oss: a 2.84 ms launch
  barrier, 75× its class median, in a 23.2 ms round against 20.23 ms).
- **Fewer than 2 accepted**: not usable for timing. Report it and re-capture (larger
  `delay_iterations`, a longer window, more prompts for a prefill role, a larger
  INSTRUCTION buffer). Never fall back to "drop the first N". A single warm execution
  supports only a deterministic check (device time = system time of one batch-1
  prefill), not a timing claim.

| Capture | Rounds (device ms) | Verdict |
|---|---|---|
| 2-node decode, `delay=0` | 180 / ~67 / ~67 (72 ms launch barrier in round 0) | round 0 cold |
| 2-node decode, 1M ctx, `delay=5 max=4`, server round 99 ms | 130.3 / 158.1 / 84.5 / 87.0 (w=2 AllGather of 46.9 / 74.8 ms in rounds 0/1) | suspect, cold, accept, accept |
| gemma4 TP16 single-node DI decode, async | 1152.7 / 1209.4 / 1209.5 / 474.4 | truncated, accept, accept, truncated |
| gemma4 TP16 DI prefill, default buffers | 694.7 (8,388,571 instructions, runtime 735.0) | truncated |
| gemma4 TP16 DI prefill, `INSTRUCTION=512` | 735.1 / 737.0 / 733.5 / 573.5 | accept, accept, accept, truncated |
| gemma4 TP16 DI prefill, `max=1` | 359.9 (2.5 M instructions, `ExecutionInfo` NaN, `nc_exec_running` 751.9) | suspect; truncated with the system span or TTFT |

Rejected rounds are evidence, not noise: a cold round shows the launch barrier, and a
skewed round shows which peer was late (§3).

---

## 3. Cross-rank / cross-node skew report

Multi-node only. Compute in a gigakernel round is the same on every rank (55.8-56.0 ms in
every round of the 1M capture); **collective wait** moves, differently per rank:

```python
def cross_node(key):              # classes whose replica group spans nodes; set from the model
    return key in CROSS_NODE_KEYS   # e.g. {"AllGather/w2", "ReduceScatter/w2"} for [r, r+64]

rows = []
for node, ex_list in execs_by_node.items():          # one entry per profiled node/rank
    for e in ex_list:
        x = [(k, ms) for k, ms in e["ops"] if cross_node(k)]
        rows.append({"node": node, "exec": e["execution_index"], "device_ms": e["device_ms"],
                     "cc_wall_ms": e["cc_wall_ms"],
                     "first_xnode_op_ms": x[0][1] if x else None,
                     "max_xnode_op_ms": max((ms for _, ms in x), default=None),
                     "sum_xnode_ms": sum(ms for _, ms in x)})
skew = pd.DataFrame(rows)
print(skew.pivot_table(index="exec", columns="node",
                       values=["first_xnode_op_ms", "sum_xnode_ms", "device_ms"]).round(2))
```

- **The late rank waits least.** The node whose `first_xnode_op_ms` is small while its
  peer's is large is the late one, by about the difference.
- **With one profiled node** you can bound the skew ("rank 0 of node 0 waited 47 ms at the
  first cross-node AllGather") but cannot name the late node. Say so.
- **Timestamps across nodes need a clock offset.** Estimate it from matched cross-node
  collectives, which complete together: `offset = median(end_ts_node1 - end_ts_node0)`
  over the same op sequence number in the same round. Only then compare `nc_exec_running`
  starts for launch skew.
- Skew is a **host / launch** property (scheduler, NIXL completion polling, the rounds after
  a KV handoff), not a kernel property. Report it apart from the steady step, with its cost
  per affected round. Within one node's TP group rank 0 is a proxy for compute, not for
  collective wait.

---

## 4. Steady-state step for a single multi-layer gigakernel NEFF

- **Step = median over accepted executions** of the device round (first to last
  instruction of the `execution_index`, interval-merged over both pcores), with min, max
  and `n`. With n = 2 report both values.
- **Decode: server round ≈ device round + host gap.** Host gap from the system trace
  (`next nc_exec_running start - this end`, same node), excluding the gap after
  `/start_profile` (60.9 ms in the 1M capture, against 10.7 / 12.2 ms steady). Cross-check
  against `capture_context.server_round_ms`; agreement within a few ms (gemma4: 1209.5 vs
  1209.50; gpt-oss: 20.26 + 0.008 vs 20.23) means the capture represents the served round.
- **Prefill: compare with a direct `max_tokens=1` TTFT**, unprofiled, on the prefill
  server (gemma4 TP16: 791 ms against a 735 ms device round). Host gaps between prefills
  are µs when requests queue and seconds while they wait on KV, so they are not a round
  overhead.
- Derive the `nc_exec_running` duration band from the accepted executions, not from the
  example bounds in system-trace-queries.md §1f.
- Name the operating point: context length, active vs compiled slots (a gigakernel computes
  every slot each round), whether a KV transfer was in flight. Device rounds of a capture
  that filled a profiler buffer are the first after arming, often the ramp-up; say
  whether their occupancy differs from the served one.

---

## 5. Per-layer attribution inside a fused graph

Collective partitioning ([collective-partitioning.md](collective-partitioning.md)) labels
every segment between collectives, which does not scale to hundreds of collectives per
round. Attribute per layer instead, in this order:

1. **`Instruction.layer`, when it labels ≥ 90% of instructions and the per-layer spans
   do not overlap** (after `fill_layer`, SKILL.md Step 2, on a parallel-path ingest). It names the framework module, e.g.
   `Gemma4DecoderLayer[N]`: group by the index. Both gemma4 TP16 graphs fail the overlap
   test, so the snippet takes step 2: decode labels 97.5% but the labelled spans sum to
   17.3× the round (each layer's instructions spread across it); prefill labels 64%
   (14.4×, 302 of 735 ms unattributed). Where it fails the overlap test but labels ≥ 90%,
   the column still gives per-layer busy time (`groupby(layer)` of `busy_us`), not spans
   (decode: full 60.5 / sliding 3.9 ms against 59.0 / 4.2 from the boundary split). At
   lower coverage it undercounts: prefill full-attention busy 7.5 ms against 23.5 ms.
2. **Otherwise split on a boundary collective.** Count ops per class per accepted
   execution and find a class whose count is `k·L + c` for `L` layers (plus MTP layers):
   `AllToAll/w16` = 85 = 1·85 in the GLM 1M capture, `ALLREDUCE/w16` = 121 = 2·60 + 1 on
   gemma4 TP16 decode, `REDUCE_SCATTER/w16` = 121 = 2·60 + 1 on gemma4 TP16 prefill. Do
   not assume where the `c` extra ops sit: the snippet tries every head offset `0..c` and
   keeps the one with the smallest residual (step 4). Measured on gemma4 TP16, both
   graphs chose `head=1`: decode 3.2% against 73.7% at head 0, prefill 2.7% against
   17.5%. Spans run boundary to boundary; layer 0's span
   holds embed, the tail span lm_head and sampling.
3. **Label layer types from the model config** (`layer_types`, the indexer / MTP layer
   indices), by layer index. Kernel file names are a cross-check only: sliding and full
   attention can share one kernel file (`attention_tkg.py` on gemma4).
4. **Aggregate with medians** per layer type over layers and accepted executions; report
   `n` per type and the chosen head offset. **Residual check:** `Σ_type count × median
   span` (tail included) must land within a few percent of §4's step. A large residual
   means the boundary is off by one or the labels are wrong (the head-0 residuals
   above).

```python
CFG_TYPES = model_config["layer_types"]              # e.g. ["sliding_attention", ..., "full_attention"]
L = len(CFG_TYPES)
B, K = "ALLREDUCE/w16", 2                            # boundary class and ops per layer, from the counts above
step_us = float(np.median([e["device_ms"] for e in accepted])) * 1e3

def layer_rows(e, g, span, edges):
    out = []
    for s, w in g.assign(span=span).groupby("span"):
        s = int(s)
        layer = s if 0 <= s < L else None            # boundary path: span L is the tail
        out.append({"exec": e["execution_index"], "layer": layer,
                    "type": CFG_TYPES[layer] if layer is not None else "head/tail",
                    "span_us": ((edges[s + 1] - edges[s]) if edges is not None
                                else (w.end_ts.max() - w.start_ts.min())) / 1e3,
                    "wall_us": (w.end_ts.max() - w.start_ts.min()) / 1e3,
                    "busy_us": union_ns(w.start_ts, w.end_ts) / 1e3})
    return out

def residual(rows):
    df = pd.DataFrame(rows)
    est = (df.type.value_counts() / df.exec.nunique() * df.groupby("type").span_us.median()).sum()
    return abs(step_us - est) / step_us

rows = []
for e in accepted:
    g = inst[inst.execution_index == e["execution_index"]]
    idx = pd.to_numeric(g.layer.astype(str).str.extract(r"DecoderLayer\[(\d+)\]", expand=False))
    lab = g.assign(i=idx).dropna(subset=["i"]).groupby("i").agg(lo=("start_ts", "min"), hi=("end_ts", "max"))
    if idx.notna().mean() >= 0.9 and (lab.hi - lab.lo).sum() <= 1.05 * (e["hi"] - e["lo"]):
        rows += layer_rows(e, g, idx.fillna(L), None)   # 1. layer column; unlabelled -> head/tail
        e["per_layer_method"] = "layer column"
        continue
    ops = np.sort(cc[(cc.key == B) & (cc.start_ts >= e["lo"]) & (cc.start_ts < e["hi"])].start_ts.to_numpy())
    if len(ops) < K * L:
        raise ValueError(f"{B}: {len(ops)} ops < K*L = {K * L}; choose another boundary class")
    fits = {}
    for head in range(len(ops) - K * L + 1):         # 2. boundary: extra ops before layer 0
        marks = ops[head + K - 1::K][:L]
        edges = np.r_[e["lo"], marks, e["hi"]]
        cand = layer_rows(e, g, np.searchsorted(marks, g.start_ts.to_numpy(), side="right"), edges)
        fits[head] = (residual(cand), cand)
    head = min(fits, key=lambda h: fits[h][0])
    rows += fits[head][1]
    e.update(per_layer_method=f"boundary {B} k={K} head={head}",
             boundary_residuals={h: round(r, 4) for h, (r, _) in fits.items()})
per_layer = pd.DataFrame(rows)
print(per_layer.groupby("type")[["span_us", "busy_us"]].agg(["count", "median", "min", "max"]).round(1))
print("residual vs step:", round(residual(rows), 4), {e["execution_index"]: e["per_layer_method"] for e in accepted})
```

Use medians, not means: one layer whose span holds a cross-node wait (§3) can be 10× the
others.

---

## Report template (serve-capture addendum)

```markdown
## Capture validity
| Node / rank | Target NEFF matched | Executions | Accepted | Rejected (verdict, why) | server_round_ms |
|---|---|---|---|---|---|

## Steady step (accepted executions only)
| Quantity | median | min | max | n |
|---|---|---|---|---|
| Device round (ms) | | | | |
| Collective wall (ms) | | | | |
| Host gap (ms) | | | | |
| Device + host vs server round | | | | |

## Cross-node skew (multi-node only)
| Round | node0 first x-node op (ms) | node1 first x-node op (ms) | Late node | Cost (ms) |
|---|---|---|---|---|

## Per-layer (median per type; method: layer column / boundary class + k + head offset)
| Layer type | n | span (us) | busy (us) | top kernels (file) |
|---|---|---|---|---|
| Σ count × median + head/tail vs step | | | | |

Operating point: context, active/compiled slots, KV transfer in flight, role (DI prefill / DI decode / colocated), debug info present (yes/no).
```
