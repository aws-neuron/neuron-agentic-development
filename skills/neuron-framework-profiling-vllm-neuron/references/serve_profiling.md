# Serve-Based Profiling (Method 1) — Worked Reference

Runtime NRT profiling toggled on a live `vllm serve` instance through vLLM's
`/start_profile` and `/stop_profile` endpoints. This is the primary profiling
method — it works for MoE, expert-parallel, and large-TP models where the offline
`neuron-explorer capture` flow fails.

Implemented by `NeuronProfiler` (`vllm_neuron/vllm/worker/neuron_profiler.py`),
which subclasses vLLM's `WorkerProfiler` and drives the NRT inspect bindings on
`torch.classes.neuron.Runtime`.

---

## `neuron_profiler` field reference

Configured inside `--additional-config` as `{"neuron_profiler": {...}}`. Parsed by
`NeuronProfilerConfig`; defaults below are the code defaults.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `activities` | list[str] | `["device_profile", "system_profile"]` | Activity types to capture. Valid: `device_profile`, `system_profile`, `host_memory`, `cpu_util`, `all`. |
| `neuron_cores` | list[int] \| null | `null` | Which **worker ranks** (`local_rank`) participate in profiling. `null` → only rank 0 profiles (minimizes overhead). Each rank owns exactly one NeuronCore. This is rank selection, **not** physical-device pinning (that is `NEURON_VISIBLE_DEVICES`). |
| `output_dir` | str | `./neuron_profiles` | Output directory for traces + NEFFs. |
| `sys_trace_max_events_per_nc` | int \| null | `null` (NRT default) | Max system-trace events stored across ring buffers per NeuronCore. Raise for long sessions to avoid event loss. |

The `--profiler-config` object (separate from the block above) carries:

| Field | Purpose |
|-------|---------|
| `profiler` | `"cuda"` → `NeuronProfiler` (device/system NRT profiling). `"torch"` → CPU-side torch profiler. Anything else → `ValueError`. `"cuda"` is a misnomer reused because vLLM's `ProfilerKind` is `Literal["torch","cuda"]` and a plugin cannot add a new kind — on Neuron it does NOT invoke CUDA. |
| `delay_iterations` | Skip N `execute_model` calls before `nrt_inspect_begin`. Used to arm mid-decode. |
| `max_iterations` | Auto-stop after N iterations. Keep small (~5) to bound NTFF size. |

`warmup_iterations` / `wait_iterations` / `active_iterations` are PyTorch-profiler
schedule fields and do not apply to the Neuron path.

One iteration = one `execute_model` call = one batched forward pass. The
`WorkerProfiler.step()` state machine (driven from `NeuronWorker.execute_model`)
implements the delay/max counting.

---

## Full worked example

### 1. Launch the server

```bash
source "$VLLM_NEURON_VENV_PATH/bin/activate"
cd "$VLLM_NEURON_DIR"

RUN=decode_profile
PROFILE_DIR="$NEURON_PROJECT_ROOT/agent_artifacts/profiles/$RUN"

vllm serve "$HF_HOME/<model>" --host 127.0.0.1 \
  --tensor-parallel-size 16 \
  --max-model-len 1024 --max-num-seqs 4 \
  --gpu-memory-utilization 0.6 \
  --additional-config '{
    "neuron_config": {
      "on_device_sampling_config": {"all_greedy": "true"},
      "num_batched_tokens_buckets": [1024],
      "num_seqs_buckets": [4]
    },
    "neuron_profiler": {
      "activities": ["device_profile", "system_profile"],
      "neuron_cores": [0],
      "output_dir": "'"$PROFILE_DIR"'"
    }
  }' \
  --profiler-config '{"profiler": "cuda", "delay_iterations": 3, "max_iterations": 5}' \
  > /tmp/$RUN.log 2>&1 &
```

- `--gpu-memory-utilization 0.6` in this example is the **planned** serving config that
  leaves HBM for the profiler buffers. When profiling an existing service, keep its
  value; never change it to make room for the profiler
  (see [Making room for the profiler](#making-room-for-the-profiler-on-large-models)).
- `neuron_cores: [0]` profiles only rank 0. Add more ranks to compare across TP
  ranks (e.g. to check collective imbalance).
- `delay_iterations: 3` / `max_iterations: 5` capture a short decode window for a
  quick interactive look at small batch. Do not rely on a count-based delay for a
  phase-pure or timing capture. Choose the arming from the table in
  [Capturing steady-state decode](#capturing-steady-state-decode).

### 2. Wait for warmup

```bash
tail -f /tmp/$RUN.log      # wait until the server is actually serving
```

Long "No available shared memory broadcast block" stretches during this phase are
benign compilation — see
[traps.md → shm broadcast is (usually) not a hang](traps.md#no-available-shared-memory-broadcast-block-is-usually-not-a-hang).
Do not kill it.

### 3. Bracket the profiled requests

```bash
curl -X POST http://localhost:8000/start_profile

# Instruction-tuned model — use the chat endpoint so the template applies:
curl -s http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "<model>", "messages": [{"role":"user","content":"Write a short story."}], "max_tokens": 256}'

curl -X POST http://localhost:8000/stop_profile
```

With `delay_iterations`/`max_iterations` set, the profiler arms/disarms itself
around the configured iteration counts; `start_profile` gates when counting
begins.

### Alternative: `vllm bench serve --profile`

For batch / per-request TTFT profiling with automatic start/stop bracketing:

```bash
vllm bench serve --backend vllm --model "$HF_HOME/<model>" \
  --dataset-name random --random-input-len 512 --random-output-len 512 \
  --num-prompts 8 --max-concurrency 4 \
  --profile --percentile-metrics ttft,e2el
```

### 4. Analyze

```bash
# --data-path sends the ingested parquet into this run's evidence trail under the project
# root, not the neuron-explorer default (~/.local/share/neuron-profile). Same location the
# analysis skill then reads from.
neuron-explorer view -d "$PROFILE_DIR" --ingest-only --display-name "$RUN" \
    --data-path "$NEURON_PROJECT_ROOT/agent_artifacts/data/$RUN"
```

Then use the `neuron-framework-profile-analysis-vllm-neuron` skill.
Keep `max_iterations` small — a multi-GB NTFF can take 1–2 h / ~40 GB RAM to
ingest and may silently emit 0-byte parquet.

---

## Capturing steady-state decode

**This is the single most important technique.** A naive
`start_profile → send requests → stop_profile` records the heavy **prefill
first**, which overflows the device inspect ring buffer so it stops **before**
decode — leaving the decode NEFF with **zero** engine/DMA/FLOP data (only `CcOp`
collective ops survive). To capture decode:

- Use **`delay_iterations`** to skip past prefill/warmup so `nrt_inspect_begin`
  fires **mid-decode** with an empty buffer, and **`max_iterations`** to auto-stop.
- **A count-based `delay_iterations` is a heuristic, not a rule.** Observed: `3` worked
  at batch 4, and at batch 8 `delay=3` overflowed the buffer, so `10` was used. The count to
  steady state is not stable at production batch sizes
  ([profiling_attempts.md #14](profiling_attempts.md#14-delay_iterations-vs-log-poll-for-decode-steady-state)).

Both counters count `execute_model` calls after `/start_profile`, whatever they run:
`delay_iterations=D` starts recording on the (D+1)-th call (`0`: the next one), and
`max_iterations=M` auto-stops after M recorded calls. **`max_iterations=0` means no
auto-stop**: the window lasts until `/stop_profile` and is bounded only by the profiler
buffers, so keep such windows short. Calls that run no target NEFF also count: KV-wait
barrier steps on a DI decode role, and zero-token KV-drain steps on a DI prefill role.

Choose the arming from this table:

| Goal | Arming | Window |
|---|---|---|
| Colocated server, phase purity (decode only) | Log-poll trigger with `delay_iterations=0` ([next section](#isolating-decode-via-log-triggered-start_profile)). Arming waits until steady state is observed. | `max_iterations=2` |
| Timing a round (any topology) | `delay_iterations >= 1`, or `delay=0` and reject the cold first execution after ingest | `max_iterations >= 3`, so 2 complete warm executions remain (`>= 4` multi-node) |
| Decode role of a DI deployment (`kv_consumer`) | From the observed count `N` of target-NEFF executions in the window: `1 <= delay < N` and `delay + max <= N`. The log-poll trigger does not apply ([DI role](#profiling-a-di-deployment)). | `max_iterations >= 4` |
| Prefill role of a DI deployment (`kv_producer`) | `delay=0, max=0`: `/start_profile` while idle, send the prompts, `/stop_profile` after they return (`profile_run.py --arm-prefill`). With `max >= 2` the zero-token KV-drain steps between prefills use up the count (measured: `max=2` recorded 1 of 4 queued prefills; [why](#profiling-a-di-deployment)). Do not use `max=1` either: vllm-neuron's `test/profiles/test_device_vs_system_prefill.py` does, but on gemma-4-31B TP16 the count was reached at dispatch and the stop cut the execution (2.5 M and 3.7 M of 8.86 M instructions in two runs, `ExecutionInfo` start/end NaN). | 4+ prompts for timing, so that 2 complete executions remain; 1 prompt for a one-off device-vs-system check. [Enough INSTRUCTION buffer](#making-room-for-the-profiler-on-large-models) |
| The worker logs `Failed to start profiler: status=1005 Execution Locked` (or the same on stop) | A delayed start or stop landed while an execution was in flight (async scheduling). Relaunch with `delay_iterations=0`, `max_iterations=0`. Send `/start_profile` and `/stop_profile` both while the server is idle, and run the workload between them. | The profiler buffers end the device trace ([traps](traps.md#truncated-executions-and-the-instruction-buffer)). Bound the workload (short OSL), and reject the cold first and the cut last execution. |

Rules for every row:

- **The first recorded execution can be cold.** It can carry the launch barrier and cold
  collectives (measured: a 180 ms round against ~67 ms steady). The trace is correct, but
  the round is not representative. Use `delay >= 1` for timing, or reject the round with
  `capture_checks.cold_capture_verdict`.
- **Under async scheduling the first and last recorded executions can be partial.** The
  profiler starts and stops while an execution is in flight. Count only complete
  executions (`cold_capture_verdict` marks partial ones `truncated`).
- **The profiler config is fixed at launch.** A per-session override in the
  `/start_profile` body returns HTTP 500. Each change of `delay_iterations`,
  `max_iterations`, `activities` or a `NEURON_RT_PROFILE_BUF_*` value needs a relaunch.
  The profiler config is not in the compile key, so the relaunch is warm (about 3.5 min
  for gemma4 TP16).
- **`/start_profile` returns 200 even when the profiler did not start.** The API logs
  "Profiler started." and the worker logs `Failed to start profiler`. Confirm that new
  files appear in `output_dir`.
- **Keep `max_iterations` small (≈5, not 25/50).** A large window produces a
  multi-GB NTFF that can take 1–2 h and ~40 GB RAM to ingest — and can silently
  emit 0-byte parquet. See
  [traps.md → session NTFF too large to ingest](traps.md#session-ntff-too-large-to-ingest).
- **Do not set `max_iterations=1` for analysis.** The NTFF is emitted, but the analysis
  skill's `CcOp.parquet` (aggregated collective-op table) is empty — pairing
  CcInstruction BEGIN/END events across an all-reduce/all-gather requires ≥2
  recorded iterations. `max_iterations=2` is the smallest value that preserves
  collective-op analysis. Verified on Gemma4-31B TP=16 (max=1 → no `CcOp.parquet`;
  max=2 → aggregation works). Timing claims need 2 accepted executions; a single warm
  execution is enough only for a deterministic check such as device time = system time
  of one batch-1 prefill.
- **The profiler's "Starting profiler after delay", "Max profiling iterations reached"
  and "Profiler stopped successfully" lines are logged once per server process.** A
  driver that waits for them misses every later window. Wait for the per-window
  `neuron_profiler.py … Neuron profiling stopped` line instead.

## Isolating decode via log-triggered `/start_profile`

The `delay_iterations` counter above is a static heuristic — it assumes prefill's
iteration cost is predictable, but under `vllm bench serve` the scheduler mixes
prefill chunks and decode iterations opportunistically, so the count-to-steady-state
varies by batch size, arrival pattern, and warmup requests. When you need the
device NTFF to contain **only** decode iterations at a specific batch size (e.g.
for kernel-level analysis of the decode NEFF), drive `/start_profile` off the
server log instead:

1. Launch the server with `--profiler-config '{"profiler": "cuda",
   "delay_iterations": 0, "max_iterations": 2}'` — no delay; the profiler arms on
   the very next `execute_model` call after `/start_profile`, and auto-stops after
   two iterations (the CcOp lower bound from above).
2. Kick off `vllm bench serve --max-concurrency N ...` in the background at the
   target batch size `N`.
3. Poll `serve.log` for the regex
   `Avg prompt throughput: 0\.0.*Running: N reqs, Waiting: 0 reqs`. vLLM emits
   both fields on the same scheduler-summary line every ~10 s; when it matches,
   all N requests are past prefill and the last window contained no prefill
   dispatch — the scheduler is guaranteed to run BS=N decode on the next
   iteration. Use a 300 s poll timeout.
4. `curl -X POST http://localhost:8000/start_profile`. The very next
   `execute_model` is BS=N decode; `max_iterations=2` stops the profiler two
   iterations later.
5. Wait for the bench workload to finish; `curl -X POST .../stop_profile` (the
   auto-stop already fired — this call is idempotent).

Because the trigger comes from an event the scheduler emits, this is robust to
warmup variability and different prompt distributions — the profiler cannot arm
until steady state is *observed*, not counted-for.

Runnable script: [run_profile_decode.sh](run_profile_decode.sh) — a thin shim over
[`profile_run.py`](profile_run.py) `--phase decode`. Server launch / wait-ready /
teardown is delegated to [`safe_serve.py`](safe_serve.py) (isolated `setsid` group,
recorded-PGID kill-after-capture, self-guard — no bare `vllm serve &`, no box-wide
`pkill`); the `curl` / steady-state-poll methodology above is unchanged.

## Isolating prefill via idle serve + explicit `/stop_profile`

Prefill is one iteration long, so `delay_iterations` cannot help — arming after
the prefill dispatch means you've missed it. Isolate prefill by triggering the
profiler while the server is **idle**, then firing a one-shot workload:

1. Launch the server as above (`delay_iterations: 0`; the driver's colocated launch
   uses `max_iterations: 2`, a DI prefill role needs `0`, see the
   [arming table](#capturing-steady-state-decode)). Wait for READY.
   Warm before arming: the server's startup warmup covers the bucket; optionally send
   1-2 unprofiled requests (through the proxy under DI, never multi-token straight to
   prefill) and wait until they finish. Requests sent before `/start_profile` do not
   advance the counter. The driver sends `workload.prefill_warmups` (env
   `PREFILL_WARMUPS`, default 1) OSL=1 requests with a different seed first; measured: in
   4 of 4 windows the warmup was not in the capture. `cold_capture_verdict` still rejects
   a cold first execution (measured with no extra warmup: first execution 735.1 ms
   against 737.0 / 733.5 ms).
2. `curl -X POST http://localhost:8000/start_profile`. The profiler is armed;
   the iteration counter stays at 0 because no `execute_model` is running.
3. Fire ONE synchronous request with `vllm bench serve --num-warmups 0
   --num-prompts 1 --max-concurrency 1 --random-output-len 1`. The next
   `execute_model` after the request lands is the prefill dispatch — the counter
   ticks to 1, the profiler records the iteration, and the request returns
   (measured device rounds at ISL=8192: ~250 ms for a reduced Gemma4, 735 ms for
   gemma-4-31B TP16).
4. `curl -X POST http://localhost:8000/stop_profile` **immediately** when the
   bench command returns, and also when anything between start and stop fails: with
   `max_iterations: 0` nothing else ends the window. The driver sends it in a `finally`.

Why OSL=1 and not OSL=0: OSL=0 is rejected by vLLM. OSL=1 is exactly one
iteration — the prefill pass emits the first output token itself via on-device
sampling; there is no separate decode step for the sampled token. On a colocated
server `trace_info.pb` will list both the prefill NEFF and the BS=1 decode NEFF hashes
(the BS=1 graph gets warmed by the request even if no decode iteration executes);
filter by the prefill NEFF hash when ingesting. A DI `kv_producer` compiles and runs
only the prefill NEFF.

One request gives one execution: enough for structure, not for a timing claim, which
needs 2 accepted executions. For timing, use the DI prefill row of the arming table
(several prompts, explicit stop). A prefill execution larger than the INSTRUCTION
buffer is never recorded whole ([making room](#making-room-for-the-profiler-on-large-models)).

Runnable script: [run_profile_prefill.sh](run_profile_prefill.sh) — a thin shim over
[`profile_run.py`](profile_run.py) `--phase prefill` (same `safe_serve.py`-managed
lifecycle as the decode recipe).

## System-only capture (device profile disabled)

Set `activities: ["system_profile"]` in the `neuron_profiler` block to emit only
the system-trace `.pb` files (`ntrace.pb`, `trace_info.pb`, plus
`cpu_util.pb` / `host_mem.pb` if listed) with **no NTFF and no profiler HBM
pool**. Use this when you want end-to-end dispatch, collective, and host-side
timing without the device profiler's buffer footprint —
e.g. on a full-HBM model where the profiler pool won't fit, or when you only
need cross-rank correlation across a longer session. `activities:
["device_profile"]` is the symmetric option (NTFF only, no system trace).
The two isolation recipes above always request both.

## Making room for the profiler on large models

The device profiler needs HBM for its buffers on each profiled core. On a near-full-HBM
model there may be no room, and **profiler start is best-effort**: generation succeeds,
`/start_profile` returns 200, and **no NTFF is written** (the output dir stays at a few
hundred KB). Watch for this signature in the worker log:

```
NRT:nrt_profile_notification_subscribe_nc failed to subscribe to notification type N
TDRV:log_dev_mem Failed to allocate 128.000MB (usage: profiler buffers)
Failed to start profiler ... status=4 message=Allocation Failure
```

**Never change the serving config to make room for the profiler.** The profiled system
must be the benchmarked system. `gpu_memory_utilization`, block counts
(`num_gpu_blocks_override`), `max_model_len`, `max_num_seqs`, the block size and the
bucket set each change `num_gpu_blocks` or the graph set → a new KV shape → a **new
decode-graph hash → a cold recompile**, and a different operating point.
The driver reports a profiler allocation failure as `failure.json` class `oom`, stage
`profiler_buffer` ([failure_handback.md](failure_handback.md)).

Make room on the profiler side only, in this order. Each step is a warm relaunch
(the profiler settings are read at launch and are not in the compile key):

1. **Resize the profiler buffers.** The runtime reads `NEURON_RT_PROFILE_BUF_<TYPE>_MB`
   at init, for each type: `EVENT`, `INSTRUCTION`, `DMA`, `H2D_DMA`, `THROTTLE`,
   `CC_CORE_INSTRUCTION`, `CC_CORE_EVENT`. The NTFF size follows them.
   - **Too small for the graph:** the default `INSTRUCTION` buffer holds 2^23
     instructions per profiled core. A gemma-4-31B TP16 prefill execution has 8.86 M, so
     no complete one is recorded. `INSTRUCTION=512` (2^25) recorded 3 complete
     executions (NTFF 6.1 GB; ingest needed ~200 GB RAM). Raising `EVENT` does not raise
     the instruction cap.
   - **Too big for the free HBM:** on gemma4 TP16 decode, trn2 at LNC=2, the defaults
     needed more than the ~4.6 GiB free per LNC (4.445 GB allocated, then a 128 MB
     allocation failed). `H2D_DMA=0` alone was not enough, and `DMA` at its default
     failed again. `H2D_DMA=0, DMA=32, THROTTLE=16` fit; 3 of its 5 decode NTFFs
     ingested, the other 2 hit the ingest panic below. A smaller `DMA` buffer leaves
     the DMA tables partial.
   - **Do not shrink `CC_CORE_INSTRUCTION` or `CC_CORE_EVENT`.** At 32 MB they fit, but
     neuron-explorer 2.33 cannot ingest the NTFF (`panic: Unknown Block ID`). The same
     panic also hits some captures with these at their defaults: take another window on
     the same server before changing buffers
     ([traps](traps.md#ntff-ingest-panics-with-unknown-block-id)).
2. **Fewer profiled ranks** (`neuron_cores`; all ranks still run) and the smallest
   `max_iterations` the capture needs.
3. **[System-only capture](#system-only-capture-device-profile-disabled)**, which needs
   no device buffers. It gives device rounds, collective timing and host gaps, not
   per-engine or per-layer attribution.

If none of these gives the data the task needs, **stop and hand back** (two attempts per
failure signature). Report the failure signature, the free HBM per core and what you
tried. Give the serving-config levers **as options for the caller**, each with its cost:

| Option | Effect on the measured system | Cost |
|---|---|---|
| Lower `gpu_memory_utilization` | fewer KV blocks, lower maximum concurrency. Frees no HBM when `num_gpu_blocks_override` is pinned, so do not offer it then. Ignored on vllm-neuron with the KV headroom budget: offer the next row instead. | new KV shape: cold recompile; on DI, check the KV layout against the other role |
| Raise `VLLM_NEURON_RESERVED_HEADROOM_GIB` (vllm-neuron with the KV headroom budget) | smaller KV pool, lower maximum concurrency | new KV shape: cold recompile; on DI, check the KV layout against the other role |
| Smaller `max_model_len` or fewer buckets | a different graph set; long contexts are not covered | recompile |
| Smaller `num_gpu_blocks_override` / `max_num_seqs` | lower capacity; occupancy effects are not representative | recompile |

**Newer vllm-neuron ignores `gpu_memory_utilization`.** If the server log says "Neuron uses a
KV cache headroom budget" (and reports "NEURON KV cache size"), gmu is forced to 1.0 and the
KV pool is `HBM − weights − VLLM_NEURON_RESERVED_HEADROOM_GIB` (default 4 GiB; the native
route also reads `VLLM_NEURON_RESERVED_HEADROOM_GIB_NATIVE` when set). Raising the headroom is
then the KV lever to offer: 12 GiB left room for a live device-profile capture of a 120B MoE
prefill on 36 GiB trn3 ranks, where 8 GiB was enough for plain serving.

Under a campaign controller these are granted config axes, decided in the plan before the
first compile, not mid-run. If the caller approves a change, set
`capture_context.serving_config_changed_for_profiling: true`, state the changed values in
the report, and do not compare the profile with benchmarks of the unchanged config
without saying so.

**Estimate the need when the caller plans the config.** Budget more than 4.6 GB per
profiled LNC on trn2 at LNC=2 with default buffers (measured: 4.445 GB, then a failed
128 MB allocation), and about 3.4 GB + 128 MB per core elsewhere:

```
available_per_core = (HBM_per_device / cores_per_device) × util − weights_per_core − KV_per_core
```

**Check that the profiler started on the first armed request**, not after the whole
benchmark: grep the worker log for the allocation-failure lines above, and confirm the
output dir is growing. The sysfs `memory_usage` counters do not include the profiler
buffers (they did not move when the profiler started), so they cannot show whether the
buffers fit.

**Let the capture's purpose set the occupancy.** For **structure** (which kernels run,
in what order, on which engines, whether the expected fast path engaged), a
low-occupancy capture is valid. For **magnitudes** that will rank levers or support a
per-item cost, occupancy must match the served point. A capture taken at reduced
occupancy must say so in its hand-off (see SKILL.md → *Verify the capture before
handing it off*), and must not back a per-item or lever-ranking claim.

## Output layout (Method 1)

```
$NEURON_PROJECT_ROOT/agent_artifacts/profiles/<run_name>/
├── manifest.json                        ← resolved paths + NEFF hashes (isolation recipes)
├── output/                              (= neuron_profiler.output_dir)
│   ├── i-<instance>_pid_<pid>/<timestamp>/  ← ONE profiling window (one per start/stop)
│   │   ├── profile_nc_0_session_0.ntff  ← device trace; N in _session_<N> counts this
│   │   │                                   server's windows (next window: a new <timestamp>/)
│   │   ├── ntrace.pb                    ← system trace
│   │   ├── trace_info.pb                ← trace metadata
│   │   ├── cpu_util.pb                  ← only if "cpu_util" in activities
│   │   └── host_mem.pb                  ← only if "host_memory" in activities
│   └── neffs/
│       └── <xx>/<yy>/<hash>.neff        ← NEFFs auto-copied from compile cache (cache-key name)
└── bench_c<N>.json (or bench_prefill.json)  ← workload metrics from vllm bench serve
```

### run_spec.json (input) + manifest.json (output) — the two handoff artifacts

Input and output are **two separate files** on purpose — they have different lifecycles and
owners:

- **`run_spec.json` — the handoff-IN artifact, written at LAUNCH** (before the server
  starts). It is the caller's contract: the resolved serve configuration plus the
  compile-affecting model flags. Because it is written up front, it **survives a
  compile/launch failure** — the case where you most need to see which flags were used (a
  wrong compile flag usually kills the server before any output could be written). It is
  also the diffable, reproducible record of a run. Full example:
  [`run_spec.example.json`](run_spec.example.json).

  ```json
  {
    "schema_version": "1.0",
    "run_name": "<passed to the script>", "phase": "decode" | "prefill",
    "recipe": "decode_isolation" | "prefill_isolation",
    "workload": {"isl": ..., "osl": ..., "conc": ..., "nprompts": ...,
                 "steady_state_bs": ...},   // ONLY non-serve driving knobs (bench + arming)
    "serve_config": {                        // structured launch spec = the compile-key source of truth
      "model": "<path>", "tensor_parallel_size": 16, "dtype": "bfloat16",
      "kv_cache_dtype": "fp8_e4m3", "max_model_len": ..., "max_num_batched_tokens": ...,
      "max_num_seqs": ..., "num_gpu_blocks_override": ... | null, "block_size": 16,
      "optimization_level": 2, "port": 8041,
      "additional_config": { /* neuron_config (buckets, num_seqs_buckets, max_top_k) + neuron_profiler */ },
      "profiler_config": { "profiler": "cuda", "delay_iterations": 0, "max_iterations": 2 }
    },
    "model_env": {"GEMMA4_DECODE_BACKEND": "tkg", "VLLM_NEURON_BACKEND_TKG_CAST_WIDEN": "0", ...}
  }
  ```

  `serve_config` is the **structured, single source of truth** for the launch — the form a
  master agent authors and hands over (not a fragile argv string). The exact `vllm serve`
  argv is **derived from it** by the driver (`build_serve_argv(serve_config)` — the same call
  `launch_server` uses), so the launch matches the record and there is no second restatement
  to drift; the argv is regenerable from `serve_config` and therefore not stored redundantly.

  **`workload` and `serve_config` are deduplicated by the compile-key rule:** anything that
  becomes a `vllm serve` flag / `--additional-config` value — `tensor_parallel_size`,
  `max_model_len`, `max_num_batched_tokens`, `max_num_seqs`, `num_seqs_buckets` — defines the
  **compiled graph** and lives in `serve_config` only (change it → recompile). `workload`
  holds ONLY what `vllm bench serve` sends (`isl`/`osl`/`conc`/`nprompts`) plus the
  profiler-arming trigger (`steady_state_bs`) — vary these and you drive different traffic at
  the *same* compiled server. So no value is duplicated across the two blocks.
  (`--dry-run` prints both `serve_config` and the derived argv.)

  `model_env` is the crux of the handoff: the **compile-affecting, model-specific env that
  lives OUTSIDE `resolve_config`** (kernel routing, backend toggles, dedup, device pinning)
  and reaches `vllm serve` only by process inheritance. The driver snapshots it — from an
  explicit `PROFILE_MODEL_ENV="NAME1 NAME2 ..."` list unioned with a `GEMMA4_` /
  `VLLM_NEURON_BACKEND_` prefix allowlist — **before** applying its own defaults, so the
  compile key is self-documenting. Two runs' `model_env` can be diffed to explain a
  warm-cache miss or a behavioural delta. (`--dry-run` echoes `model_env` too, so a master
  can verify the flags it intends to hand off before spending a device.)

  Optional **`capture`** block: `{"target_neff_hash": "<hex or NEFF path>", "context":
  {...}}` (or env `PROFILE_TARGET_NEFF_HASH`). When the target is set, `validate_capture`
  fails a capture whose new `trace_info.pb` does not name that NEFF, and the manifest prefers
  the session directory that holds it. `trace_info.pb` names a NEFF by md5 of its bytes after
  the 1024-byte header, not by its cache key. A cache-key target works when its NEFF is under
  `neffs/`; see SKILL.md → *Verify the capture before handing it off*. `context` adds
  caller-known fields to `manifest.json` `capture_context`. The block is capture apparatus,
  not a serving axis, so it lives outside `serve_config`.

- **`manifest.json` — the handoff-OUT artifact, written at TEARDOWN.** It **resolves the two
  nested-glob paths** every downstream consumer would otherwise expand:
  `i-<instance>_pid_<pid>/<timestamp>/` on the raw side (the `<timestamp>` is a unix-ns int
  the harness cannot know in advance) and the per-run NEFF hashes from `trace_info.pb`. It
  carries a `run_spec` back-reference to the input file. Full example:
  [`manifest.example.json`](manifest.example.json).

  ```json
  {
    "schema_version": "1.1",
    "recipe": "decode_isolation" | "prefill_isolation",
    "run_name": "<passed to the script>",
    "workload": { ... },                       // kept for schema-1.0 consumers
    "run_spec": "/absolute/.../run_spec.json",  // back-reference to the input artifact
    "profile": {
      "session_dir": "/absolute/path/output/i-.../<ts>/",
      "device_ntff": "/absolute/.../profile_nc_0_session_0.ntff",
      "system_trace_pb": "/absolute/.../ntrace.pb",
      "trace_info_pb": "/absolute/.../trace_info.pb",
      "cpu_util_pb": "...",       // known 0-byte caveat, path present regardless
      "host_mem_pb": "...",       // same
      "neff_dir": "/absolute/.../output/neffs"
    },
    "neff_hashes": ["<hex>", ...],
    "target_neff_hash": "<hex>" | null,
    "capture_context": { ... },               // what was running; see below
    "bench_result_json": "/absolute/.../bench_c<N>.json"
  }
  ```

  `capture_context` records what was running during the capture. Without it, nobody can
  tell a warmup trace from a served round. The driver fills `profiler_config`
  (delay/max), `activities`, `neuron_cores`, `profiler_buffer_env`
  (`NEURON_RT_PROFILE_BUF_*`), `kv_connector`, `kv_role` and
  `serving_config_changed_for_profiling: false`. Add the rest in `capture.context` or with
  `--validate --context`: `role`, `profiled_node`, `nodes`, `workload_kind` (real request,
  warmup or synthetic), `context_tokens`, `active_slots`, `max_slots`,
  `kv_transfer_in_flight`, `observed_target_execs_in_window`, `server_round_ms` and
  `server_round_source` (client ITL p50 or the engine step log, from the same run; for a
  prefill role, the direct `max_tokens=1` TTFT), `complete_round_instructions` (from a
  capture with complete rounds), `complete_executions` and `attempts`.
  `cold_capture_verdict` compares device rounds with `server_round_ms` and instruction
  counts with `complete_round_instructions`. `--validate` records the driver's fields as
  `"unknown"` unless `--context` gives them.

Downstream consumers (the analysis skill, human operators, the eval harness) should **read
`manifest.json` first** for the profile artifacts, and follow its `run_spec` back-reference
when they need the config/flags. Missing files come out as `null` rather than crashing the
emission, so a partially-completed run still tells you what did land; and a run that died at
compile still leaves a `run_spec.json` even when there is no manifest. Legacy captures
without either file still work — consumers can compute the same paths by globbing.

### Invoking / handing off to this skill

There are **two input modes**. Consuming a master-authored `run_spec.json` is the **default**
whenever one is available; env-var resolution is the **fallback**.

**INPUT mode (default) — a master hands over a `run_spec.json`.** The master authors the
structured `serve_config` + `workload` + `model_env` (see
[`run_spec.example.json`](run_spec.example.json)) and points the driver at it. Only host infra
stays in the environment; the model path + all compile knobs come from the spec, and
`model_env` is replayed into the child's environment. The driver locates the spec via
`--run-spec PATH` > `$PROFILE_RUN_SPEC` > `<profiles>/<run_name>/run_spec.json` (if present).

```bash
# host-specific infra only (NOT part of the portable spec):
export VLLM_NEURON_VENV_PATH=/path/to/venv VLLM_NEURON_DIR=/path/to/private-vllm-neuron
export NEURON_PROJECT_ROOT=/path/to/campaign
export VLLM_CACHE_ROOT=/path/to/warm/cache        # optional: warm-cache reuse (a host path)

# master writes spec.json (serve_config + workload + model_env), then:
./run_profile_decode.sh --run-spec /path/to/spec.json decode_c16
# or drop it at profiles/decode_c16/run_spec.json and just: ./run_profile_decode.sh decode_c16
python3 references/profile_run.py --run-spec /path/to/spec.json --dry-run decode_c16   # verify first
```

**ENV-fallback mode — no spec.** The config is built from environment variables, unchanged
from the original recipes. Export the shared context + the model-specific compile flags,
declare those flags via `PROFILE_MODEL_ENV` so they land in `model_env`, then invoke:

```bash
export VLLM_NEURON_VENV_PATH=/path/to/venv VLLM_NEURON_DIR=/path/to/private-vllm-neuron
export TARGET_MODEL=/path/to/model NEURON_PROJECT_ROOT=/path/to/campaign
# model-specific compile flags (the caller OWNS these; declare names so they are recorded):
export GEMMA4_DECODE_BACKEND=tkg GEMMA4_SWA_DECODE_BACKEND=tkg
export GEMMA4_TKG_FUSE_OPROJ=1 GEMMA4_TKG_DIRECT=0 GEMMA4_TKG_FUSE_OPROJ_KERNEL=partitioned
export VLLM_NEURON_BACKEND_TKG_CAST_WIDEN=0 VLLM_NEURON_DISABLE_INPUT_DEDUP=1
export NEURON_VISIBLE_DEVICES=0-15 NEURON_PLATFORM_TARGET_OVERRIDE=trn2
export PROFILE_MODEL_ENV="VLLM_NEURON_DISABLE_INPUT_DEDUP NEURON_VISIBLE_DEVICES NEURON_PLATFORM_TARGET_OVERRIDE"
# (GEMMA4_* and VLLM_NEURON_BACKEND_* are auto-captured by prefix; list the rest above.)
export TP=16 ISL=8192 OSL=1024 MAXLEN=10240 SEG=8192 NUM_SEQS_MAX=48 NUM_GPU_BLOCKS=79872 CONC=16
./run_profile_decode.sh decode_c16    # builds run_spec.json from env, then runs
```

`PROFILE_IGNORE_RUN_SPEC=1` forces the env path even if a spec exists (use it to re-run with
changed env vars, so a stale in-dir `run_spec.json` is not silently reused). Either way,
`run_spec.json` lands the instant the server is launched (see
[`run_spec.example.json`](run_spec.example.json)) and `manifest.json` lands after a clean
capture+teardown (see [`manifest.example.json`](manifest.example.json)) and points back at
it — together they give the analysis skill (or a re-run) everything without re-reading the
caller's launch script.

NEFFs are auto-copied from the local compile cache
(`get_neuron_compile_cache_dir()`, default `~/.cache/vllm/neuron/compile_cache`,
or `/tmp/vllm_neuron_wdir_$USER/neuron/compile_cache` when `$HOME` is on NFS) so
Neuron Explorer can correlate device profiles with NEFF instruction data. The
Method-1 layout is nested, `neffs/<xx>/<yy>/<hash>.neff`, named by the cache key (plus
small `barrier_*.neff` files). The `neff_<id>_vnc_0.neff` naming and the capture `sed`
regex in Method 2 do **not** apply here. A system-only capture copies no NEFFs.

> Note: only the NTFF + `ntrace.pb` reliably carry the real data;
> `cpu_util.pb` / `host_mem.pb` sometimes come back 0 bytes in serve captures.

---

## Offline `LLM` API variant

The design doc shows `vllm serve`, but the same profiler works through the offline
`LLM` API — useful for scripted, reproducible captures without a server:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="<model>",
    tensor_parallel_size=16,
    max_model_len=1024,
    gpu_memory_utilization=0.6,
    additional_config={
        "neuron_config": {"on_device_sampling_config": {"all_greedy": "true"}},
        "neuron_profiler": {
            "activities": ["device_profile", "system_profile"],
            "output_dir": "/path/to/profile",
        },
    },
    profiler_config={"profiler": "cuda", "delay_iterations": 3, "max_iterations": 5},
)

llm.start_profile()
llm.generate(["prompt"] * 4, SamplingParams(max_tokens=256))
llm.stop_profile()
```

Same `delay/max_iterations` decode-capture semantics apply. Profiler-buffer room must come
from the planned serving config or from the profiler-side levers above; the profiling
agent does not lower `gpu_memory_utilization` itself.

---

## Profiling a DI deployment

Profile a disaggregated (DI) deployment only when it already exists and the user directs
you to; never plan, size or recommend one. In DI, the prefill and decode roles are
separate `vllm serve` instances, and a KV connector (NIXL, which the platform rewrites to
`NeuronNixlConnector`) moves the KV between them. This applies to single-node 1P1D (each
role pinned to its own devices) and to multi-node roles. Measured on gemma-4-31B TP16
1P1D: each role alone, and both in one run.

- **Profile the role's own server.** Put `--profiler-config` and `neuron_profiler` on the
  role you profile. Launch a role you do not profile without them.
- **Nothing to isolate.** A `kv_consumer` server runs only decode, and a `kv_producer`
  server compiles and runs only the prefill NEFF. A `kv_both` server runs both phases,
  so treat it as a colocated server.
- **Keep the connector.** The server's `kv_transfer_config` must be the deployment's
  own. Do not use the decode-isolation fallback: it replaces the connector, and
  [decode_isolation.py](decode_isolation.py) refuses to do so.
- **Arm each role on its own port**, with that role's row of the
  [arming table](#capturing-steady-state-decode):
  - **Decode:** a window from the observed count `N` of target-NEFF executions (from a
    system-only capture; for live decode traffic `N` is about the OSL per wave). While
    KV arrives the decode role runs barrier NEFFs, and those steps count.
  - **Prefill:** `delay=0, max=0`; start while idle, send the prompts, stop after they
    return. While finished requests wait for decode to read their KV, the producer runs
    zero-token steps that advance the counters, so any count can end the window early.
    Why it steps (vLLM v0.29.0 and vllm-neuron): on the P node the NIXL scheduler
    connector's `request_finished` (`nixl/pull_scheduler.py`) returns
    `delay_free_blocks=True`; the scheduler's `has_finished_requests`
    (`v1/core/sched/scheduler.py`) stays True while such requests hold blocks (always
    False without a connector, so a colocated server sleeps); `has_work`
    (`v1/engine/core.py`) keeps stepping; vllm-neuron's `NeuronWorker.execute_model`
    calls `_profiler.step()` before the runner, and `neuron_model_runner_v2.py` answers a
    zero-token step with `kv_connector.no_forward()`, which polls NIXL for decode's
    read-done notifications (`base_worker.get_finished`). Decode mirrors this while a
    request is `WAITING_FOR_REMOTE_KVS`. A prefill larger than the INSTRUCTION buffer is
    never recorded whole ([making room](#making-room-for-the-profiler-on-large-models)).
  - **Both roles at once** works from the same traffic: start prefill while idle, start
    decode at steady state, stop both after the traffic returns.
- **Do not arm through the proxy.** `toy_proxy_server.py` forwards `/start_profile` and
  `/stop_profile` to every backend, but it answers HTTP 500 even when all of them started
  (vLLM returns an empty 200 body and the proxy parses it as JSON). If one backend has no
  profiler routes, it answers 500 while the other backend's profiler runs. It also arms
  both roles at the same moment, so decode's `delay` counts from the start of traffic.
- **Pin roles with `NEURON_VISIBLE_DEVICES`** (for example, `0-15` and `16-31` for two
  TP16 roles). vllm-neuron rejects `NEURON_RT_VISIBLE_CORES` with multiprocess workers.
- **Launch both roles with the same debug env as the deployment compiled with.** The
  native backend needs none. On the torch-xla route, `XLA_IR_DEBUG`, `XLA_HLO_DEBUG`
  and `NEURON_FRAMEWORK_DEBUG` are compile-key inputs, not profiler settings, so match
  them.
- **Check the target hash per role and per capture**, and pair each NTFF with the
  `neffs/` of its own server: each holds only its role's NEFF plus `barrier_*.neff`. The
  trace (module) hash changes between compiles of the same cache key (measured: prefill
  `05d9c023…` traced as `4bae75c1…`, then `9b112b38…`), so pass the cache key or the NEFF
  path and let `--validate` convert it through this server's `neffs/`; never reuse a
  module hash from another run.
- **Profiling costs the served system.** A prefill window does not change the prefill
  device round. Proxied TTFT p50 rose from 11.4 s to 16.3 s in one run (default
  buffers); a rerun at `INSTRUCTION=512` measured 11.36 s, without a same-run baseline.
  `/stop_profile` blocks the worker for 5-8 s while the NTFF flushes, even mid-traffic.
  Do not take TTFT or ITL from a profiled run.
- **KV transfer is a decode-side READ.** It does no NeuronCore work on prefill and shows
  in neither prefill trace. Prefill shows the KV-cache write inside its graph and gaps of
  seconds between prefills that wait on KV; the transfer time is in the decode log's
  `KV Transfer metrics`.
- **Check correctness separately.** The connector line and the `KV Transfer metrics`
  counts do not prove correct output. Compare a greedy (temperature 0) answer from the
  DI pair with a colocated control. The control is cheap: launched on spare devices with
  the prefill role's block count, it reuses the prefill NEFF (the KV role is not in the
  compile key) and compiles only a decode NEFF (measured: ready 8 min after launch;
  control "Paris" and coherent text, DI pair `'< the the the …'`). A DI pair that produces wrong tokens can still give a
  valid timing profile of a slot-invariant graph, but not of a routing-dependent kernel
  (for example, selective MoE). Record the result in `capture_context`.
- **Restart prefill and decode together.** After a prefill restart, the old decode
  server's NIXL handshake is stale: requests hang or fail with `NIXL_ERR_BACKEND`. A
  decode-only restart is safe.
- **Never send a normal multi-token request straight to the prefill server.** It kills
  its engine (`sample_tokens called without a pending execute_model step`, or a
  `fail_on_recompile` error). Send requests through the proxy; a direct reference request
  to prefill must use `max_tokens=1`, and its TTFT is the server number to compare with a
  prefill device round.

The bundled driver launches its own server, so for a DI role launch with your own
launcher (or `safe_serve.py`). Arm a prefill role with
`profile_run.py --arm-prefill <run_dir> --port <p> --model <path> [--prompts 4] [--warmups 1] [--profile-out <server output_dir>]`
(warm, start, OSL=1 bench, stop even on failure; with `--profile-out` it prints the
window it wrote and the `--validate --session` command), and a decode role by hand. Then
validate per role with
`profile_run.py --validate <run_dir> --profile-out <output_dir> --target-neff <cache key or NEFF path> --context ctx.json`.
`ctx.json` must carry the launch fields the driver cannot see (profiler config,
activities, `neuron_cores`, connector and role, the server's `NEURON_RT_PROFILE_BUF_*`,
`serving_config_changed_for_profiling`); without them they are recorded as `"unknown"`.
A prefill role (`role: prefill` or `kv_role: kv_producer`) armed with
`max_iterations > 0` FAILS validation (`arming_invalid` in `capture_context`): the
profiler stops at dispatch, mid-execution, so the window holds no whole execution and may
not ingest. Pass the same `--context ctx.json` to `--arm-prefill` and it refuses such a
server before arming. Neither changes the server: relaunch the role with
`delay_iterations=0, max_iterations=0`.
Each window is its own `<timestamp>/` directory; when there are several, `--validate`
warns and takes the newest window whose `trace_info.pb` names the target, else the newest
non-empty one (an aborted start/stop leaves a window with a ~617-byte NTFF and no
`ntrace.pb`; it is skipped and named in the warning). Pass `--session <N>` (time order, 0 = oldest) or the window
directory to choose another; `capture.json` and `manifest.json` then cover only that
window.

## Multi-rank / multi-node capture

- **Profile one core; keep all ranks running.** Use `"neuron_cores": [0]` on one node.
  The profiler does not pause peers, and a graph with collectives cannot run without
  them. Add rank 0 of each other node only for a cross-node skew report. Each profiled
  core needs its own profiler buffers.
- **`max_iterations >= 4` on multi-node.** Even after the delay, the first rounds can
  absorb cross-node launch skew (measured at 1M context: 130 / 158 ms rounds, then
  84.5 / 87.0 ms). The analysis rejects skewed rounds, so 2 warm rounds must remain.
- **In-server only.** A standalone replay (Method 2) cannot rebuild the replica groups of
  a graph whose collectives span nodes
  ([traps.md](traps.md#method-2-fails-on-moe--large-tp-models)).
- **Pair each NTFF with its own node's NEFF.** Copy, per profiled node, the session
  directory, `neffs/`, `capture.json`, `manifest.json` and the serve log. Ingest each node
  separately with its own `--display-name` (for example `<run>_decode_n0`), then follow
  the analysis skill's
  [analysis_multinode.md](../../neuron-framework-profile-analysis-vllm-neuron/references/analysis_multinode.md).

---

## Profiler call chain (for debugging)

If the endpoints don't mount or profiling does nothing, trace the path:

```
POST /start_profile
  → AsyncLLM.start_profile()
  → EngineCore.profile(is_start=True)
  → ModelExecutor.profile(is_start=True)
  → collective_rpc("profile", args=(True, prefix))
  → NeuronWorker.profile(is_start=True)        # gated by _should_profile()
  → NeuronProfiler.start() → _start()
  → torch.classes.neuron.Runtime().start_profiling(
        output_dir, activities, None, sys_trace_max_events, neff_cache_dir)
```

- The routes mount **only** when `--profiler-config.profiler` is set at startup.
- `NeuronWorker._should_profile()` returns True on rank 0 by default, or on ranks
  in `neuron_cores`. Ranks that shouldn't profile no-op.
- The NRT binding takes **no DGE parameter** — the serve path does not enable DGE
  notifications (avoids the MoE notification-queue overflow seen with DGE-on
  session capture).

## Open questions to verify against your installed version

- Exact behavior of `sys_trace_max_events_per_nc` tuning for very long
  system-profile sessions.
