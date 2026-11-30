---
name: neuron-framework-optimization
description: |
  End-to-end workflow for optimizing a model on AWS Neuron (Trainium/vLLM-Neuron) to meet
  a joint latency + throughput SLA. Orchestrates the specialized Neuron perf agents in a
  fixed order (parallelism planning, hardware entitlement, profiling, profile analysis,
  kernel/framework implementation, compiler debugging) behind two decision gates:
  Gate A (classify the ask — latency-optimized prefill, throughput-optimized decode, or a
  joint SLA — and reconcile it into a concrete serving config before profiling) and Gate B
  (delegate to the right agent and verify every delegated claim against primary evidence).
  Use when the user says "optimize this model", "hit this latency/throughput SLA",
  "make this model faster on trn2", "AutoBridge", "integrate and optimize", or gives a
  target like "~25ms E2E and 20-40K tok/s".
argument-hint: "<model / bundle path> <SLA: latency + throughput target>"
---

# AutoBridge: Model Optimization Workflow

A step-by-step approach to optimizing a model using the specialized Neuron optimization
skills/agents, in a fixed ordering, bracketed by two decision gates. The most expensive
failures in this workflow are NOT wrong measurements — they are (A) declaring a target
infeasible without reconciling it into the two serving objectives, and (B) hand-rolling
tooling a specialized agent already provides, or accepting a delegated conclusion without
primary evidence. Do not skip the gates.

**Load each skill's `references/` before acting, not after.** The skills used here
(`neuron-parallelism-planner`, `neuron-hardware-entitlement`,
`neuron-framework-profiling-vllm-neuron`,
`neuron-framework-profile-analysis-vllm-neuron`) carry worked examples, confirmed
dead-ends, runtime feasibility gates, and fabrication-detection case studies from real
prior runs directly in their `references/` (e.g. `generic-encoder-only-model_report.md`,
`tp-feasibility-and-kv-replication.md`, `system-trace-queries.md`,
`fabricated-analysis-case-study.md`). A matching worked example for the model / family /
hardware at hand is the *starting point* for that step, not optional background. There is
no separate "search for prior work" step — the prior work lives inside the skills; using a
skill without reading its references is the failure mode.

**This skill's own `references/` — load at task start.** Every parenthesised lesson code in
this document resolves to an entry there, so a rule you are tempted to skip can be read in
full rather than taken on faith:

| Reference | What it is | How this document cites it |
|---|---|---|
| `references/INVESTIGATION_OPTIMIZATION_PLAYBOOK.md` | How to record the work as you do it: operating principles, deep-dive / tracker / lessons artifacts, cadence, verdict vocabulary | "the playbook"; see *Evidence trail* below |
| `references/FRAMEWORK_MODEL_OPTIMIZATION_LESSONS.md` | Framework/model anti-pattern → principle lessons, `Part A`–`Part N` | **bare** codes — `D1`, `D4`, `E5`, `G4`, `H7`, `J14`, `K1`, … (each a `### <code>` entry) |
| `references/KERNEL_OPTIMIZATION_LESSONS.md` | Kernel/profiling anti-pattern → principle lessons | **`KERNEL`-prefixed** codes — `KERNEL A1`, `KERNEL A10`, `KERNEL B13`, … |
| `references/OPTIMIZATION_BOOK.md` | NKI performance-engineering primer for trn2/trn3: cost model, SBUF/PSUM allocation, instruction set, profiling loop, worked case studies, pre-flight checklist | read before proposing or reviewing kernel work (step 6) |
| `references/SWEEP_ACCELERATION.md` | Why step 5's wall-time is compile + bring-up, and how to collapse it | step 5 acceleration |
| `references/ORCHESTRATOR_TASK_PROMPT.md` | Fill-in-the-blank orchestrator task-prompt template: parameters block, delegation contract, the burned-in delegation failure and its fix, `leg` vs `joint` SLA strategy, and the objective/measurement rules | the task-prompt template; use to kick off a run |

---

## SCOPE (read before Gate A)

**One serving mode per plan, and it is the one the parallelism-planner recommends.** The
planner emits two, and both are in scope:

| `serving` | What it is | Core budget per server role |
|---|---|---|
| `colocated` (default) | ONE replica set serving BOTH prefill and decode | `TP × DP ≤ cores_per_node` (trn2.48xlarge = 64 logical cores at LNC2) |
| `disaggregated` | a prefill server (`kv_role: kv_producer`) and a decode server (`kv_role: kv_consumer`), recommended independently | `di_placement: single_node` → each role gets `cores_per_node / 2`; `separate_nodes` → each role gets a whole node |

`framework_loop.py complete plan` takes the mode and checks each role against its own budget,
so a plan the planner recommends is a plan this gate accepts:

```bash
# colocated (unchanged)
complete plan --ask-type joint --dp 2 --tp 16 --cores-per-node 64

# disaggregated: --dp/--tp is the DECODE server, --prefill-dp/--prefill-tp the PREFILL server
complete plan --ask-type joint --serving disaggregated --di-placement single_node \
    --dp 2 --tp 16 --prefill-dp 1 --prefill-tp 32 --cores-per-node 64
```

Neither mode allows a single server instance wider than one node, which is what the per-role
core budget enforces. Under `separate_nodes` the planner sizes each role against its own node
independently; it does not plan the coordination between them.

**Do not change the serving mode to escape a missed SLA.** The mode is an input to the plan,
read from the run-spec and recommended by the planner against the deployment you are
optimizing — not a lever to reach for when a colocated config misses. Switching modes
mid-campaign invalidates every profile, floor, and sweep result taken under the old one: re-run
`plan` and `entitlement` for the new mode rather than carrying the old evidence forward.

**What the planner does NOT plan, this workflow does not invent.** For a DI plan the planner
recommends the two roles and their placement; it does not plan the KV connector or the transfer
between them. Take those from the deployment's own configuration, and profile each role
separately (`complete profile --phase prefill` on the producer, `--phase decode` on the
consumer). The profiling skill captures one or both roles of an existing DI deployment in
`references/serve_profiling.md`.

**If no config in the planned serving mode meets the applicable target(s)** — the latency point
(Type 1), the throughput point (Type 2), or both (Type 3), see Gate A — **the correct output is
a documented miss**: best achievable numbers, the binding operator, the remaining headroom, and
what would be required.

## Gate A — Target reconciliation (BEFORE profiling; before ever saying "infeasible")

**Step A0 — Classify the ask.** Before reconciling anything, decide which of THREE ask types
the user gave you. The ask type determines what "met" means and which operating point(s) you
must reconcile. Restate it back explicitly (e.g. "this is a latency-only ask on prefill").

| # | Ask type | What the user gave | What "met" means | What you reconcile |
|---|---|---|---|---|
| 1 | **Latency-optimized (prefill)** | a TTFT / single-request latency target only (e.g. "TTFT < 400 ms"), or "make prefill as fast as possible" | the latency operating point holds | the **latency operating point** only |
| 2 | **Throughput-optimized (decode)** | an aggregate decode throughput target only (e.g. "> 5000 tok/s"), or "maximize decode tok/s" | the throughput operating point holds | the **throughput operating point** only |
| 3 | **Joint SLA** | BOTH a latency target AND a throughput target, required together / in the same run | both operating points hold on ONE config | **both** operating points as a pair |

The two operating points, in all three cases, are:

- **Latency operating point** = min-latency single request → the **TP with the lowest
  predicted TTFT over the valid TP set** (via the parallelism-planner's TP sweep — never
  default to max-TP without the sweep).
- **Throughput operating point** = aggregate at concurrency → **DP = (available logical
  cores / TP)** independent replicas, plus a `max_num_seqs` packing sweep.

**Step A1 — Reconcile according to the ask type:**

- **Type 1 (latency-optimized, prefill).** Find the config that minimizes / meets the
  latency operating point: sweep the valid TP axis for the lowest-TTFT TP, then choose the
  smallest TP (leaving the most cores for other work / DP headroom) that still meets the
  latency target. DP is free to fill the remaining cores but is not what the verdict rests
  on. Report the achieved TTFT and its binding operator. Do NOT spend TP the sweep shows
  buys no further latency.
- **Type 2 (throughput-optimized, decode).** Find the config that maximizes / meets the
  aggregate decode throughput: pick the TP that maximizes per-node aggregate
  `DP=(cores/TP) × per-replica tok/s` (smaller TP usually wins until per-replica decode
  becomes weight-HBM/KV-HBM bound), then run the `max_num_seqs` packing sweep. The verdict
  rests on a **measured concurrent N-replica** aggregate, never a per-replica `× N`
  projection (E5). Report achieved aggregate tok/s and its binding operator.
- **Type 3 (joint SLA).** Restate the target as `(latency_point, throughput_point)` and
  identify the config that satisfies **both**. **Do
  not declare a joint SLA infeasible until you have checked it against this pair.** Worked
  example this gate catches: "22 ms latency AND 45k tok/s" on a 32-logical-core trn2 is met
  by DP=2 × TP=16 — NOT infeasible, even though no single instant shows both numbers.

**In every case the config is ONE recipe in the planned serving mode** — a `DP × TP` pair for
`colocated`, or a prefill and a decode recipe for `disaggregated`. For the joint ask, the "pair"
is two operating points of that one config, not a licence to re-plan each point in a different
mode. If the latency point wants one TP and the throughput point another, that is a genuine
conflict to resolve on the in-scope axes below (see SCOPE above). Resolve it with:
precision (FP8 weights/compute where the checkpoint supports it), batch and `max_num_seqs`
packing, KV-cache dtype, block/`num_gpu_blocks_override` sizing, context bucketing, or kernel
work on the binding operator. The same in-scope axes apply when a Type 1 or Type 2 target is
missed at the floor.

## Gate B — Delegation + verification (BEFORE writing any code, and BEFORE trusting any result)

If a specialized agent exists for the sub-task, delegate to it:

| Sub-task | Agent |
|---|---|
| parallelism / DP×TP planning | `neuron-parallelism-planner-agent` |
| hardware entitlement / binding-operator localization | `neuron-hardware-entitlement-agent` |
| kernels | `neuron-nki-agent` |
| model porting / framework code | `neuron-framework-autoport-vllm-agent` |
| profiling (capture NEFF/NTFF/system trace) | `neuron-framework-profiling-vllm-neuron-agent` |
| profile analysis (bottleneck localization) | `neuron-framework-profile-analysis-vllm-neuron-agent` |
| compile-error debugging | `neuron-nki-debugger-agent` |

If you are about to hand-write a **load balancer, timing/benchmark harness, data-parallel
serving strategy, or parallelism scheme** — STOP. It is almost certainly an existing
capability or a supported recipe (see the parallelism-planner's DP-replica serving
recipe). Hand-rolling these is the single biggest time sink and the most common source of
off-agent thrash.

**Every prohibition must name its sanctioned replacement (B12).** When the requester
forbids a specific tool/harness/agent ("do not use X"), that is an *incomplete* instruction
until a named substitute is confirmed to exist and be reachable ("use Y, not X"). A
prohibition with no located replacement is a **procedural gap to resolve with the requester
before any device time** — never a licence to improvise one (an improvised harness silently
owns the definition of whatever quantity the verdict rests on). Map each capability the task
needs — launch, capture, ingest, analysis, and the measurement the verdict rests on — to a
named owner before writing code against it.

**Delegation does NOT mean unverified acceptance.** Run this checklist against every
delegated claim before building on it — not just the ones that "feel" suspicious. A
plausible, well-formatted, specific answer is not evidence (see the profile-analysis
skill's `fabricated-analysis-case-study.md`: a detailed table and confident verdict were
entirely fabricated with no artifact behind them). Also treat pre-existing report files in
the workspace with the same suspicion as live subagent output — a confident report dated
"today" is exactly what gets taken as ground truth and skipped.

1. **Does the claimed artifact exist on disk?** `find`/`ls` for the exact path. Missing
   file = disqualifying.
2. **Does the artifact contain what's claimed?** Grep/query the raw artifact yourself; do
   not trust a subagent's summary of its own evidence.
3. **Does the code path support the claim?** For a "missing handler for Y" style claim,
   read the real source; the true mechanism is often more specific (or the claim is false).
4. **Is the claim scoped correctly?** "Bug X blocks all paths" needs each path actually
   tried, not inferred from one failure.
5. **Distrust *computed/aggregated* numbers hardest.** Raw-field reads (a `duration_ns`, a
   byte `size`, an event count) are usually right. Anything requiring interval-overlap-
   merge, cross-stream/cross-rank aggregation, or warmup filtering must be independently
   recomputed — that's a distinct failure mode from fabrication (the number is real, the
   computation is wrong). Real incident: a subagent reported a collective fraction of
   21%/65-ops; the correct single-rank overlap-merge gave 43.5%/130-ops.

A delegated conclusion that says "unfixable except by X" where X is a much larger effort
(new kernels, SDK upgrade, compiler ticket) is exactly the high-cost claim to re-verify
against artifacts before acting — not the kind to accept and build on. A clear "I tried X,
got error Y, could not determine Z" from a subagent is correct and should be trusted as-is.

---

## Known dead-ends (do NOT re-test on collective-bound vllm-neuron models)

Prune at decision time; do not spend compile cycles rediscovering these:
- **Replicated-TP / RS+AG→AllReduce fusion** — cuts collective count, not bytes/time on
  the SP data dependency; easily breaks correctness. Not a latency win.
- **Windowed-einsum / `AwsNeuronCollectiveMatmul` overlap** — enabling flags are
  XLA-GPU-backend-only, not wired to the trn2 vllm-neuron path. No effect.
- **`-O3` / `--model-type=transformer` at TP>1** — noise on collective-heavy graphs.
- **vLLM async scheduling** — a generative-decode feature; N/A to prefill-only pooling.
- **Two TP replicas on non-zero-based / non-contiguous device windows** — the device
  backend requires device index == local rank, so each replica's `NEURON_VISIBLE_DEVICES`
  window must be zero-based in its own process. A second replica on a contiguous `16-31`
  block works; `0-3` + `12-15` in one launch fails. See the parallelism-planner's
  `tp-feasibility-and-kv-replication.md` §6.
- **Switching serving mode to escape a missed SLA** — not a dead-end to re-test but the wrong
  move. Colocated and disaggregated are both in scope, but the mode comes from the run-spec and
  the planner's recommendation for the deployment you are optimizing, and changing it
  invalidates every profile and floor taken under the old one. See SCOPE at the top of this
  skill.

## Confirmed levers (apply directly, then verify — do not re-derive or escalate past)

- **`[NCC_IXRO002] Undefined SB Memloc dot.*_deconcat_*` at LNC=2** on an all-PyTorch
  graph (`kernel_call_count: 0`) is a known one-flag fix: sweep
  `--internal-hlo2tensorizer-options=--modular-flow-mac-threshold=<N>` above the graph's
  MAC count. Do NOT reach for `--logical-nc-config 1` (TP=1-only; blocks TP>1 collectives).
- **README/design-note claims that a fused op "heap-corrupts"/"SIGSEGVs" on an older
  compiler** — re-test on the *current* compiler before building a fallback workaround on
  the claim. These go stale; a direct on-device test takes minutes and has reversed such
  claims before.

---

## The numbered steps

### Step 0 — classify the job: full AutoBridge campaign vs standalone kernel loop

**Before any stage, decide which of two things you were asked to do.** The signal is the job's
`integration.mode` — a `kernel_loop_job.json` handed to you as a PATH or as INLINE JSON (see
`scripts/example_kernel_loop_job.json`) — or, absent a job, the shape of the ask.

- **Standalone kernel loop** — `integration.mode == "standalone"`, set EXPLICITLY. You are optimizing
  ONE kernel, with NO model and NO model-level integration. **Skip this 7-stage gate entirely** (do NOT
  run `framework_loop.py`). Go straight to the step-6 inner kernel loop
  (`scripts/STEP6_kernel_loop_integration.md`): stage the tree → synthesize the stub → baseline →
  iterate → **finalize**. The loop's `finalize` is the LAST gate — there is no vendor/integrate/validate
  and no `framework_loop.py complete kernel_optimize`. Deliverable: the winner sha + the finalized
  `loop_state.json` + the kernel diff. If handed INLINE JSON, first write it to
  `agent_artifacts/kernel_loop/<run-id>/job.json` so the run cites an on-disk artifact.
- **Full AutoBridge campaign (the DEFAULT)** — a model + SLA ask, `integration.mode == "autobridge"`, or
  no mode given. Run the enforced 7-stage flow below; inside `kernel_optimize` the SAME inner loop runs
  and is then followed by vendor → integrate → validate against the model (the gate closes only on a win).

**The kernel loop is identical in both modes** — only what happens AFTER `finalize` differs (standalone
stops; autobridge integrates). Everything below is the full-campaign path.

**The order is ENFORCED, not advisory.** `scripts/framework_loop.py` holds the run state and refuses to
open a stage until its predecessors are complete with artifacts that exist on disk. Run
`check` before doing any work in a stage and `complete` after:

```bash
S=skills/neuron-framework-optimization/scripts/framework_loop.py
RUN_ID=<model>-<context>                             # e.g. mymodel-2k (a shell local, not an
                                                     # env var: pass it as framework_loop.py --run-id)

python3.12 $S check plan                            # non-zero exit = DO NOT PROCEED
# ... do the stage ...
python3.12 $S complete plan --artifacts <paths> --findings "<one line>" \
    --ask-type <latency|throughput|joint> --dp <N> --tp <N> --cores-per-node <C>   # Gate A
python3.12 $S status                                # the stage table for this run
```

Stage order: `plan → entitlement → smoke → profile → analyze → model_optimize → kernel_optimize → report`.
A stage that cites an artifact which later disappears re-closes the gate. Do not edit
`state.json` by hand to get past a gate — that is falsifying the evidence trail.

### 1. Determine the parallelism of the model  → `framework_loop.py check plan`
Read the `neuron-parallelism-planner` skill's `references/` **and look for an
existing run-spec for this model in your project's `agent_artifacts/` and in the skill's
`samples/`** — prior work lives there as well as in `references/`, and re-deriving a run-spec that
already exists is pure waste. (The planner ships no `configs/` directory: a run-spec names your
model, so it is yours to keep, and the planner requires it explicitly.)
Delegate to `neuron-parallelism-planner-agent`. **Sweep the valid TP axis and report the
whole curve**; make sure the TP grid contains real divisors of the
query-head count, not just powers of two. Emit the recipe for the classified ask type
(latency point, throughput point, or both — Gate A) as
`DP=N × TP=(latency-optimal TP)` in the run-spec's serving mode, with every role inside its core
budget (Gate A + SCOPE).

**Author the run-spec's SERVING-PRECISION block from the DEPLOYMENT, not from the default (a
real incident — this is now a gate discipline).** The run-spec's `hf_config` carries only the
model dtype; the *serving* precision is a separate, author-supplied block that silently defaults
to the model dtype when omitted. KV precision is the decode BINDING term, so an unstated fp8 KV
gets modeled ~2× too high and can flip a feasible SLA to "infeasible" (this happened on
gemma-4-31B: the run-spec omitted `kv_dtype_bytes`, so the plan/entitlement modeled BF16 KV and
wrongly reported the throughput SLA unreachable). Before delegating, read the target serving
config (the vLLM launch flags / `target_config.json`) and set the run-spec's precision block to
match it:
- `kv_dtype_bytes` — 1 if the deployment serves fp8 KV (`--kv-cache-dtype fp8`), else 2. This is
  a KV-cache quantization choice, INDEPENDENT of weight precision.
- `weight_dtype_bytes` — 1 only if the served checkpoint is fp8-quantized (`quantization` set),
  else absent (BF16). Do not conflate with fp8 KV.
- `compute_precision` — `"fp8"` only with an fp8 compute path; else `"bf16"`.
The planner now prints a loud `WARNING: run-spec did not set 'kv_dtype_bytes'...` when it falls
back to the model dtype — treat that warning as a STOP: confirm the KV precision against the
deployment before recording feasibility, never plan/entitle/certify on a KV precision you did not
reconcile with the serving config.
`complete plan --artifacts <planner output / target_config.json> --ask-type <type> --dp <N> --tp <N>
--cores-per-node <C>`. The gate refuses `plan` without the Gate A reconciliation, or when
`DP × TP` exceeds the node's logical cores.

### 2. Determine hardware entitlement  → `framework_loop.py check entitlement`
Delegate to `neuron-hardware-entitlement-agent`. Localize which operator binds
(compute vs weight-HBM vs KV-HBM vs communication) so profiling confirms a hypothesis
rather than fishing.

**Then record the feasibility verdict — this is a gate, not a note:**

```bash
python3.12 $S feasibility --metric ttft_ms --floor <entitlement floor> --sla 400 --direction max
python3.12 $S feasibility --metric out_tok_s --floor <floor> --sla 5000 --direction min
```

The floor is a **lower bound**: if it already violates the SLA, no kernel or compiler work can
recover it, and `framework_loop.py` will BLOCK step 3. Change the config or precision first (in-scope
axes: FP8 weights/compute where the checkpoint supports it, TP/DP within the role's core
budget, batch and `max_num_seqs`, KV dtype, blocks, bucketing), then re-record with
`--resolved`. Re-planning in a different serving mode means re-running `plan` and
`entitlement` for that mode, not resolving the record (SCOPE).

#### Step 2a — Greedy ladder smoke test (compile + launch), AFTER entitlement, BEFORE profiling  → `framework_loop.py check smoke`
The planner and the entitlement model are both analytic: neither compiles anything. A config
they approve can still fail to compile, fail to load, or run out of device memory, and the first
full-depth compile (Step 3b) or the sweep (Step 5) is an expensive place to find that out. Run
the smoke test here, after the feasibility verdict and before any profiling. Step 2 can still
change the config or precision to clear its gate (TP/DP, batch, FP8, KV dtype, bucketing), and
each of those compiles a different graph, so a smoke test run before Step 2 can pass a graph
that is never served. The test is greedy: start at the top of the config's batch ladder and
stop at the first rung that passes. Steps 2a-2d are scripts; run them, do not re-implement them.

1. **Write the server command once.** Build one replica's `vllm serve` command from the
   planner's launch block as Step 5 describes (TP/DP/EP flags, `--additional-config` with the
   block's `neuron_config`, `--max-model-len` = the context, the run-spec's
   `max_num_batched_tokens` and `block_size`, the load-bearing env), the full model (a
   reduced-layer build compiles a different graph, Step 3a). Put `__MAX_NUM_SEQS__` where the
   max_num_seqs goes, `__NUM_SEQS_BUCKETS__` where the decode buckets go (a JSON list), and
   `__PORT__` for the port. One replica is enough: every replica runs the same graph.
2. **Run the ladder.**
   ```bash
   L=skills/neuron-framework-optimization/scripts/ladder_smoke.py
   python3.12 $L ladder --result <result.json> --context <ctx> \
       --serve-cmd '<command with the three tokens>' --out agent_artifacts/ladder_smoke.json
   ```
   It launches the top rung with the launch block as the planner emitted it
   (`server_max_num_seqs` = T, `num_seqs_buckets`), with
   `VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION` = `--cap` (0.30), bound to 127.0.0.1. `vllm serve`
   compiles at startup; `--ready-timeout` (5400 s) covers it. A rung passes when the server is
   ready, greedy completions at concurrency 1 and at the rung's `client_concurrency_per_replica`
   return text, the log shows no runtime error, and the engine admits that concurrency (vLLM's
   `Maximum concurrency for <ctx> tokens per request`). A failure after the server is ready
   steps down on the same server; a launch failure relaunches with `max_num_seqs` = the next
   rung. Batch only: TP/DP/EP and the component routes never change. Each failure is classed
   `compile`, `load_oom`, `runtime` or `kv_capped`. Exit 1 = no rung passed: the config is
   infeasible as planned; return to Step 1 with the failure logs.
3. **A step-down re-opens feasibility.** If the operating rung is below the planned `T`, the
   Step 2 floors were computed for a batch you will not serve. Re-run entitlement at the
   operating rung and re-record feasibility; the gate reads only the most recent record per
   metric. A smaller batch lowers the aggregate-throughput ceiling, so a throughput SLA that
   cleared at `T` can miss at the rung below. If it does, `framework_loop.py` blocks Step 3:
   return to Step 1, not to the sweep.

#### Step 2b — KV-cap search, only when the top rung failed `kv_capped` under a binding cap
vLLM Neuron caps the KV cache at `HBM × gpu_memory_utilization × cap` (default cap 0.30). When
that cap, not the HBM left after parameters, sets the planner's batch
(`memory.kv_budget_binding` = `kv_gmu_budget_cap`) and the top rung failed `kv_capped`, more of
the HBM can go to KV. The rest must still hold the compile-time activations and scratch, so the
cap is found on the device:
```bash
KV=skills/neuron-framework-optimization/scripts/kv_headroom_search.py
python3.12 $KV search --ladder agent_artifacts/ladder_smoke.json --out agent_artifacts/kv_headroom.json
```
It reuses the ladder's command, port and timeouts, and probes the cap at the top rung, at most 3
probes on {0.4, …, 0.8}: 0.6 first; on a pass 0.7, then 0.8; on a memory failure 0.4, then
0.5; on another `kv_capped`, 0.7, then 0.8. c* is the largest cap that passed. Without the
precondition it records `skipped`; when no cap passes it records `none` and the Step 2a
operating rung stands.

#### Step 2c — Re-plan at c*
```bash
python3.12 $KV runspec --run-spec <run-spec> --kv agent_artifacts/kv_headroom.json --out <run-spec at c*>
```
It writes `kv_gmu_budget_cap_fraction` = c* and the measured `model_buffer_gib_per_rank` (vLLM
Neuron's logged model memory minus the planner's `memory.model_weight_gib_per_rank`). Re-run the
planner on it: more KV changes the per-config batch, and the selection can move to a different
TP/DP/EP. Re-run entitlement on the new plan and re-record feasibility (a larger batch raises
ITL).

#### Step 2d — Smoke the new plan at c*, then record
```bash
python3.12 $L ladder --result <new result.json> --context <ctx> --cap <c*> --replan 1 \
    --serve-cmd '<command for the new plan>' --out agent_artifacts/ladder_smoke_replan1.json
python3.12 $S complete smoke --artifacts agent_artifacts/ladder_smoke.json \
    agent_artifacts/kv_headroom.json agent_artifacts/ladder_smoke_replan1.json --findings "<rung, cap>"
```
At most 2 re-plans (`--replan 2`). Every later launch (profile, sweep, final benchmark) sets
`VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION` to the smoke's cap and serves the operating rung. The
gate refuses `smoke` without a passing final ladder, without the search when the first ladder
needed it, or without the re-plan when the search found c*; `check profile` re-reads it. Cite
the ladder files in the profile and model_optimize stage artifacts. Keep the smoke runs' compile
cache, so that profiling and the sweep reuse their compiled graphs.

### 3. Profile with the configuration scenarios from step 2  → `framework_loop.py check profile`
Delegate to `neuron-framework-profiling-vllm-neuron-agent`. **Read device time
from the live `nc_exec_running` system trace, never from an isolated NEFF replay** (the
replay undercounts multi-rank collective traffic ~40%/4x). Treat any isolated-replay number
as a lower bound.

Profile in TWO passes: a cheap **reduced-model** pass that shakes out config-agnostic
problems first (Step 3a), then the **full-depth** capture the verdict rests on (Step 3b).

#### Step 3a — Reduced-model structural pre-profile (recommended; cheap)
Before paying the full-depth compile+capture cost, have the profiling agent deploy a
**reduced-layer build of the same architecture and config** (same TP/DP, precision, KV
dtype, bucketing) with the layer count cut to a small `k` — e.g.
`--hf-overrides '{"num_hidden_layers": <k>}'` (the layer key may sit at top level or under
`text_config`/`llm_config` depending on the model). Capture prefill and decode traces for
each planned config and run a fast Step-4 analysis on them.

**Why:** a pathology that lives inside a single layer / kernel / op repeats identically at
any depth, so the reduced model surfaces it for a fraction of the cost — and it de-risks the
profiler tooling itself (does capture arm, do the system-trace `.pb` files flush) before the
full compile. Confirm/refute the Step-2 binding-operator hypotheses' *per-layer signature*
here rather than fishing at full depth.

**Portable reduced→full (what 3a is FOR):** per-kernel correctness & efficiency (tile size,
initiation interval, transpose fraction, DMA transfer-size efficiency); a custom/NKI kernel
not firing or falling back to a slow default; attention issues (causal/mask, positional/RoPE,
GQA/KV sharding pattern); the per-layer collective pattern and TE/collective overlap;
architectural compile errors independent of depth (`_deconcat_` SB Memloc,
`NCC_INLA001` activation-table-limit).

**NOT portable — never conclude these from 3a (they need 3b's full config):** absolute TTFT /
ITL / aggregate tok/s; weight-HBM / KV-HBM totals, HBM-capacity and `num_gpu_blocks` /
`max_num_seqs` packing effects; collective TOTAL wall-time and its fraction of E2E at full
depth; the latency-optimal TP verdict; anything the SLA verdict rests on (E5).

**Project reduced→full with a two-point linear per-layer model:** capture at TWO reduced
depths (e.g. `k=2` and `k=4`) and solve `step_time(L) = fixed_overhead + per_layer_cost × L`;
the two points separate the depth-invariant intercept (embeddings, lm_head, dispatch/launch,
one-time collectives) from the per-layer slope, then extrapolate to the real `L`. One depth
alone conflates fixed overhead into the slope. Fit prefill and decode separately.

**Guardrails (do not corrupt the verdict trail):**
- Record 3a under a SEPARATE `--run-id` (e.g. `<run>-reduced`). The
  `framework_loop.py complete profile` content-gate cannot tell a reduced capture from a full one, so
  keep them in different runs and open `analyze`/`report` for the SLA verdict only from the
  full-depth (3b) capture.
- A reduced-model number may NEVER satisfy Step-2 `feasibility --resolved`, Step-7
  `calibrate`, or the E5 concurrent-aggregate requirement — it localizes *mechanism*, not the SLA.
- The reduced build has different `num_dynamic_blocks` / bucket geometry (a different compiled
  graph): treat a reduced-model COMPILE SUCCESS as necessary-not-sufficient for the full
  graph, and re-confirm any reduced-model finding at full depth before it steers the verdict.

#### Step 3b — Full-model capture (the gated deliverable)
**A device capture is the one hard input of this whole workflow, and it is now content-gated
(FRAMEWORK D1, KERNEL A1/A6/F1).** `framework_loop.py complete profile` is REFUSED unless a cited
artifact actually looks like a capture (NTFF / NEFF / system-trace / ingested parquet, or a
non-empty capture directory) AND you pass `--phase {prefill|decode}` verified from primary
fields (decode-kernel vs prefill-kernel instruction counts — not the capture's label). **Bench
stdout and serve logs are NOT a profile**: a run that produced benchmark numbers but no trace
did not profile, and "no kernel headroom / at the ceiling" concluded from serve logs is
unfounded. If capture genuinely fails, that is a high-severity claim ("the profiler doesn't
work on this graph" — KERNEL A10): first raise the per-execution watchdog, shrink the window,
and free profiler HBM; only then record it with `framework_loop.py blocker --stage profile --command
<cmd> --error <on-device error> --log <path>`. A blocker is an audit record — it does NOT open
`analyze`; you may not proceed to mechanism analysis on serve logs.

**Launch and teardown discipline (delegated to the profiling agent, verified by you):** every
`vllm serve` for a capture MUST be started through `scripts/safe_serve.py` (or the profiling
skill's `references/safe_serve.py` — identical file) so the server runs in its own
`setsid`-isolated process group, and torn down with `safe_serve.py teardown` (a self-guarded
SIGKILL of the recorded group). That teardown IS the kill-after-capture lever for the
`cleanup_dist_env_and_memory()` teardown-hang blocker. NEVER accept a delegated run that used
`pkill -f` or a bare `kill -9 -<PGID>`: those killed the agent's own session and unrelated runs
in a real incident, because a `nohup cmd &` child shares the launcher's process group.

### 4. Analyze the profile  → `framework_loop.py check analyze`
Delegate to `neuron-framework-profile-analysis-vllm-neuron-agent`. **Query the
ingested parquet — do not hand-roll timers or subtract across captures.** Confirm the
*binding* op before proposing a fix (a correct kernel for a secondary op is wasted effort).
Follow that skill's query-hygiene rules (exclude warmup, pin to one rank for TP>1) and its
`nrt_tensor_read` check when an E2E SLA is missed but device time is under budget.

**Every "X binds because Y" / "bound by Z" sentence cites the profile artifact path in the
same breath (G4).** A mechanism you cannot back with the capture (e.g. "decode is
padded-context-over-read bound", "collective-dominated") is a *hypothesis*, not a finding, and
may not steer the sweep, the kernel work, or the verdict. Free engine/serving-log metrics
*observe* which phase occupies the device; they never license a *because*. If the only
evidence is a serve log, the analysis is not done — go back to step 3.

### 5. Sweep the configuration axes — BEFORE any kernel work  → `framework_loop.py check model_optimize`
Every config the sweep adds that Step 2a did not cover (a new `DP × TP`, batch ladder or
bucketing) gets the same greedy ladder smoke test (`ladder_smoke.py`, at the smoke's cap) before
you measure it.

**The sweep is ANCHORED to the planner's target operating point — it is not a free grid search
(a real incident: a sweep drifted into testing its own cap/bucket grid instead of realizing the
plan).** The planner + entitlement already chose the parallelism recipe and the target operating
point: `TP × CP × DP` at a specific max-feasible `bs`, at a stated precision (`target_config.json`),
with a per-operator floor to beat (`hardware_entitlement_floors.json`). The sweep does NOT
re-choose TP/CP/DP or invent a batch — that is the planner's job. What the sweep owns is the
**deployment/serving knobs the planner does not emit** — the KV-budget cap
(`VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION`), `gpu-memory-utilization`, `num_gpu_blocks_override`,
`block-size`, `max-num-seqs`, the decode-bucket geometry, `--optimization-level`, and the
quantization family — and it sets each one for exactly TWO reasons, both measured against the plan:

1. **Realize the planned operating point.** Turn the knobs so the *realized* batch reaches the
   planner's `bs` (e.g. lift the KV cap + `max-num-seqs` + bucket so a plan of `bs=112` actually
   runs 112 concurrent, not a cap-limited 12). This is the batch-fill gap and is usually the
   largest single win. Report, per point, the planned `bs`, the realized `bs`, and the distance.
2. **Reduce the per-step floor at that operating point.** The genuinely free levers the planner
   didn't decide — `--optimization-level` (O1→O2), weight quantization, block/bucket packing —
   tested against the entitlement floor for the binding operator.

**LOOP-BACK, do not improvise.** If the planner's target operating point is UNREALIZABLE with the
in-scope serving knobs — the KV cache will not admit the planned `bs` even at max cap +
`gpu-memory-utilization`, the bucket will not compile, or it OOMs / spills — the sweep does NOT
crown a winner from some smaller arbitrary config. It records that point **BLOCKED** and **returns
to `plan` / `entitlement`** to re-derive a deployable operating point (a smaller max-feasible `bs`,
a different TP–DP split, or a corrected precision/HBM assumption). A sweep that reports a
best-of-its-own-grid number the planner never asked for is the failure this rule exists to stop:
the sweep validates and realizes the plan, or it kicks the plan back — it does not silently become
its own planner. Cite `target_config.json` as the sweep's input and frame every point as "distance
to the planned operating point / floor."

Cheapest interventions first. `framework_loop.py` will not open `kernel_optimize` until this stage is
complete and names the axes swept, because config sweeps have repeatedly produced the largest
single wins on this stack — the in-tree gemma4 guide records `num_gpu_blocks_override`
8192→16384 giving **~1.7x** throughput (1112 → 1886 tok/s) by lifting a KV concurrency cap to
`max-num-seqs`, which no kernel change would have found.

Sweep, at minimum: `num_gpu_blocks_override`, `block-size`, `max-num-seqs`,
`max-num-batched-tokens`, `--optimization-level` (Neuron defaults to O1, not upstream's O2),
`kv-cache-dtype`, and the quantization family (e.g. per-family FP8 bring-up: qkv → o_proj →
mlp). Record each measured point with its bench-output path.

```bash
python3.12 $S complete model_optimize --swept num_gpu_blocks_override max_num_seqs quantization \
    --artifacts agent_artifacts/autobridge/$RUN_ID/sweep_blocks.txt --findings "blocks 16384 = +1.7x"
```

> **`model_optimize` closes only on a WIN (device metric).** `complete model_optimize` now requires,
> besides `--swept` (the config axes named), a measured model-level **device-time** improvement recorded
> via the win flags: `--sub {config|framework_model_code} --baseline <ns> --post <ns>
> --changed-path-executed` (add `--same-config --equivalence-passed` for a framework/model **code**
> change — made directly in the model repo via the autoport + equivalence agents), citing the pre/post
> device profiles in `--artifacts`. The verdict is computed by the gate, not asserted. A no-win does not
> close the stage — report it as a documented miss.

#### Step 5 acceleration — the sweep's wall-time is compile + bring-up, not the measurement loop
On this stack the sweep is dominated by graph compilation and multi-rank weight load; the
capture/bench itself is minutes. Attack the bring-up, not the loop. Full playbook in
`references/SWEEP_ACCELERATION.md`; the load-bearing rules:

> **REQUIRED serving-launch env on trn2 — the fix is `NEURON_SKIP_EFA_AFFINITY=1`, NOT core pinning (D17).**
> Two bring-ups were lost to hand-invented device/affinity env vars. Do NOT reference cores in env
> vars for these sweeps at all:
> - **A single TP=N replica needs NO device env var.** `--tensor-parallel-size N` allocates the
>   cores; when `NEURON_VISIBLE_DEVICES` is unset and this is the sole replica on the node,
>   `neuron_worker._get_visible_devices()` auto-defaults it to `range(local_world_size)`
>   (cores `0..N-1`). Setting it by hand buys nothing.
> - **Several replicas: the planner's launch block has `instance_count` > 1.** For a MoE model,
>   launch that many servers, each with the block's `tensor_parallel_size` and `data_parallel_size`
>   (1), `--enable-expert-parallel` (`cli_flags`), `--additional-config` with the block's
>   `neuron_config` plus `ep_degree` = `expert_parallel_size`, the rung's `server_max_num_seqs` as
>   `--max-num-seqs`, the context as `--max-model-len`, and the run-spec's `max_num_batched_tokens`
>   and `block_size` (the planner's defaults, 2048 and 32, when the run-spec omits them). Give each
>   server its own window of
>   TP x DP cores from the grant, aligned to its size (`NEURON_VISIBLE_DEVICES`), its own port on
>   127.0.0.1, and `VLLM_HOST_IP=127.0.0.1`, `GLOO_SOCKET_IFNAME=lo` and
>   `NEURON_LOGICAL_NC_CONFIG` = `result.json`'s `hardware.lnc`. One `--data-parallel-size`
>   server is wrong for MoE: it widens EP across the engines, which the V2 runner refuses for most
>   MoE models and which aborts at warmup on trn2's stride-8 groups. A dense model may run either
>   way: `--data-parallel-size instance_count` places the same replicas. Add only port-required
>   flags, and record them. Node throughput = sum of per-server output tok/s, compared with the
>   rung's `expected_server_throughput_tps`; if an engine admits fewer sequences than
>   `server_max_num_seqs`, measure at its admitted cap and record it.
> - **NEVER set `NEURON_RT_VISIBLE_CORES`** — it aborts multi-process vLLM with
>   "NEURON_RT_VISIBLE_CORES cannot be used with multi-processing execution on vLLM". Setting a core
>   var at all is what caused the first failed bring-up.
>
> The env that IS load-bearing (reuse the `profile` stage's preamble, commonly
> `agent_artifacts/*_launch_*.sh`):
> ```bash
> # REQUIRED on any box without EFA (trn2.48xlarge here has none). Omitting this aborts
> # init_device with "No EFA device found at /sys/.../infiniband ... set NEURON_SKIP_EFA_AFFINITY=1".
> # EFA affinity is a CPU perf hint, not a correctness requirement.
> export NEURON_SKIP_EFA_AFFINITY=1
> # Single-process engine + capture/timeout hygiene (K1/K2)
> export VLLM_ENABLE_V1_MULTIPROCESSING=0
> export NEURON_RT_EXEC_TIMEOUT=600
> export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600
> export NEURON_RT_ENABLE_DGE_NOTIFICATIONS=0
> export NEURON_PLATFORM_TARGET_OVERRIDE=trn2
> # Warm-cache reuse: pin ONE cache root so cache-key-preserving relaunches HIT (D7)
> export VLLM_CACHE_ROOT=/tmp/<run-id>_cache
> ```
> `VLLM_NEURON_WORKER_TERMINATION_TIMEOUT` is a vLLM-Neuron var (raises "Unknown vLLM environment
> variable" only as a benign warning). Verify a clean launch by `curl :$PORT/health`, not by
> assuming; a bring-up that dies on an env-var error leaves NO capture and is NOT a profile.

1. **Group by compiled-graph cache key — one bring-up per key (D4).** Only these axes change
   the NEFF cache key and force a recompile: TP degree, `num_gpu_blocks_override`, block-size,
   sequence buckets, `max-num-batched-tokens` bucket, `kv-cache-dtype`, quantization family,
   `--optimization-level`, layer count. These are **free inside one already-warm server** (no
   recompile): actual in-flight concurrency/batch, arrival rate, and profile-capture on/off.
   Bring each distinct compiled artifact up ONCE and run every batch/concurrency/arrival
   variation *and* the capture inside it. Report the bring-up:measurement ratio; if bring-up
   dominates, the sweep was mis-ordered, not the hardware slow.
2. **AOT-precompile every cache-key variant off-device, in parallel (D4/D7).** The Neuron
   compile is host/CPU-bound; the device is only needed for load+measure. Pre-warm the compile
   cache for all distinct keys concurrently before touching the device, so device time is spent
   measuring, not compiling.
3. **Pin and persist the compile cache; stage weights node-local (D7/D2/D9).** Pin ONE explicit
   cache root, enumerate all roots (system compiler cache + framework cache), never clear the
   one you read from, and verify a cache HIT by compile time. Stage the checkpoint to node-local
   disk so many-rank load does not stall on a shared filesystem.
4. **Budget the profiler's HBM into the FIRST compile (F4).** Lowering the memory-util knob to
   fit the profiler changes the cache key → forces a recompile mid-sweep. Set it once up front.
5. **Sweep only the axes that move the binding op, highest-leverage first (D1/H7).** Rank axes
   by expected effect on the *confirmed* binding operator; e.g. on a weight-HBM-bound decode,
   FP8 (halves weight bytes) is the first axis to try, others only if it does not clear the bar.
   Do not grid axes that cannot move the binding term.
6. **Apportion an axis from two points instead of sweeping it (KERNEL B13).** From one capture
   at two batch sizes, fit `step_time = intercept + slope × batch` to characterize the whole
   batch axis with no extra device time.
7. **One clean device job at a time; full teardown after any abnormal exit (D15/D16).** Stacking
   a relaunch on stale/contending server state makes every request time out and produces garbage
   that gets re-run — the single biggest silent time sink. Launch servers through
   `scripts/safe_serve.py` (setsid-isolated session) and tear them down by the recorded process
   group (`safe_serve.py teardown` — a self-guarded SIGKILL, which is also the kill-after-capture
   lever for the teardown-hang blocker). NEVER use `pkill -f` or a bare `kill -9 -<PGID>`: a
   `nohup cmd &` child shares the launcher's group, so those can kill THE AGENT'S OWN SESSION and
   other users' runs (a real incident). Verify the device drains (`neuron-ls`, `fuser
   /dev/neuron*`) before relaunching.
8. **Deadline + pollable progress, never a big sleep; detect a wedge by absent log progress, not
   an expiring timeout (D10/D11/D3).** Size readiness timeouts to measured load × replicas;
   redirect to files and poll a growing artifact.
9. **Ingest cheap: one rank, small decode-only window, parquet, bounded (KERNEL A5/F5).** Skip
   warm-up with an iteration delay; never serialize a whole multi-rank trace, or the analyze
   step becomes its own multi-hour gate.

### 6. Implement improvements and repeat  → `framework_loop.py check kernel_optimize`
Use `neuron-nki-agent` and `neuron-framework-autoport-vllm-agent` to implement. Debug compile
errors with `neuron-nki-debugger-agent`. Recompile and rerun from
step 3. **Validate any new kernel at the production shape/batch (not a minimal case)** and
re-profile to confirm the change moved the *binding* bottleneck.

Before proposing or reviewing kernel work, read `references/OPTIMIZATION_BOOK.md` — its cost model,
SBUF/PSUM allocation rules, instruction-set-by-optimization-value tables, and pre-flight checklist
are what tell you whether a proposed kernel can move the binding term at all. **Back up every source
edit to a sibling file before changing it**, and apply the playbook's two-part validation: the fix is
real only if the mechanism moved AND the E2E metric moved (mechanism moved + metric flat = wrong
attribution, which becomes the new top task).

#### 6a. The kernel inner loop — drive it with the INNER GATE (`kernel_loop.py`), not by hand

When the binding operator is a **kernel** (not a config/framework fix), run the answer-blind
k=1 beam loop, and enforce its workflow with the **inner gate** exactly as this skill's outer
`framework_loop.py` enforces the 7 stages. This is the pi `optimize.mjs` contract, on the Kiro/AutoBridge
host, with no pi.dev dependency (`orchestrator/pi/` is intentionally KEPT IN PLACE —
PIDEV_REMOVAL_DISCREPANCIES Item 6 — but unused on this path). The inner gate is
PASSIVE: **you** (the top-level orchestrator) do the work and call it at each transition; it owns
the loop state (`loop_state.json`), the accept-margin + confirm rule, the stall taxonomy, and the
`max_stall`/`n_iters` termination — so those never live only in your context.

```bash
# Kernel-loop toolkit is CO-PACKAGED in this skill's scripts/ (deployed to ~/.kiro). It runs against a
# RUN-OWNED, DYNAMICALLY-STAGED checkout under $NEURON_PROJECT_ROOT — NOT a pre-existing source
# checkout. NO dependency on knkl_disposable / KaenaNeuronKernelLibrary / test/integration / test/utils.
K=~/.kiro/skills/neuron-framework-optimization/scripts   # measure.py, analyze_local.py,
                                                              # propose_node_bracket.py, kernel_loop_scaffold.py,
                                                              # kernel_loop.py, stage_kernel_tree.py, kernel_stub_synthesis.md (LLM procedure)
IG="python3.12 $K/kernel_loop.py --run-id <model>-<ctx>-kern"

# 0a. STAGE the decoupled tree from the SERVING interpreter's installed nkilib (idempotent; rebuilds
#     after `rm -rf agent_artifacts`). Resolves the venv (rejects an editable/checkout nkilib), copies
#     nkilib into <tree>/src mirroring the package namespace, ships pytest.ini, git-commits BASE, and
#     SELF-VERIFIES edit-precedence + that nkilib_testing stays installed. See KERNEL_LOOP_DECOUPLED_STAGING.
python3.12 $K/stage_kernel_tree.py --run-id <model>-<ctx> [--serving-venv <venv>]   # -> {ok, tree, base_sha, ...}
REPO=<tree from the manifest>            # $NEURON_PROJECT_ROOT/agent_artifacts/kernel_loop/<run-id>/knkl_tree
# 0b. SYNTHESIZE the per-shape stub for the TARGET KERNEL (the analyze-stage `kernel_target` is the
#     INPUT to the loop's first gate). This is an LLM PROCEDURE, not a script — kernels differ in
#     which build_*/_run_*_test/torch-ref they use, so the LLM READS the family's installed
#     nkilib_testing.tests.<family>.test_<family>_common helpers + torch ref + an example, derives the
#     compilable shape, and writes a self-contained stub into $REPO/test/generated. Kernel-under-edit
#     imported from the staged repo (edits win); helpers/ref from INSTALLED nkilib_testing;
#     tpbSgCyclesSum=None. Correctness is gated by measure.py (green) + numeric check, not the LLM.
#     Procedure (with a worked mlp_cte example): $K/kernel_stub_synthesis.md
# 0c. node bracket + baseline (the SOLE oracle, D19). measure.py uses --shadow "" so the INSTALLED
#     nkilib_testing wins (no repo-local test/utils):
python3.12 $K/propose_node_bracket.py --repo $REPO --testfile <generated stub> --node-prefix <Cls::meth> \
    --require <shape tokens>                                  # -> a UNIQUE runnable node id
python3.12 $K/measure.py --repo $REPO --node "<NODE>" --target trn2 --shadow "" --log /tmp/m_base.log
#   ONE bring-up profiles ALL execs (-p multiexec_profile_plugin) and reduces every show_session_*.json
#   via cycle_stats (IQR-filtered average, max across cores). Reports cycles + n_samples + qcd_max +
#   cycles_spread; a run-to-run outlier is dropped, not banked. Use `cycles` as --base-cycles; if
#   qcd_max/cycles_spread exceed the accept margin the shape is too noisy to resolve a win.
$IG baseline --base-cycles <c> --base-sha <sha> --node "<NODE>" --target trn2 \
    --n-iters <N> --accept-margin 0.02   # or: --config <kernel_loop_job.json>
    # --max-stall defaults to --n-iters (iterations drive the stall cap; the loop runs its full
    # budget). Pass --max-stall <S> only to cap stalls BELOW the iteration count.
    # (a kernel_loop_job's folded `optimize` block sets these knobs — Item 3, route (b))

# each iteration:
$IG check iterate            # exit 3 = STOP (max_stall or n_iters) -> go to finalize; exit 0 = proceed
#   analyze: analyze_local.py --repo $REPO --node "<NODE>" --measured-cycles <c>
#              # profiler_db INPUT: from the job's collect.profiler_db (a path, e.g. an autobridge
#              Stage-3 capture) or, when null, AUTO-INGESTED from the measure.py capture just left
#              (out-*/file.neff + out-*/infer_result/*.ntff, has nki_source_location). The qor data
#              (qor_separated + stalls) is ALWAYS generated internally by collect_perf_data_local.py
#              (brazil-free compiler passes), so separation/roofline/sharding + dma-order apply too.
#              NO brazil, NO source-only: if no profiler_db resolves, analyze_local FAILS (non-zero)
#              and the loop STOPS and tells the user.
#            --kernel-under-test <kernel_target.source_file>  # scope to the kernel (not a utils import)
#            [--perf-data-path <db>]  # profiler_db INPUT override (else set via job collect.profiler_db)
#            [--regime/--context answer-blind]
#   analyze_local.py returns dispatch_specialists = the analyses that apply to the artifacts present:
#     always: cost, compute; profiler_db: bottleneck, gap, offload, efficiency;
#     qor_separated: separation, roofline, sharding; stalls: dma-order.
#   Run each one with dispatch_context (answer-blind) and save its findings (summary, then findings
#   with where / what / why / fix) to one file per analysis:
#     cost        cost each region in ns with the vendored cost model (cost_query_cmd:
#                 scripts/nki_cost_query.py -> scripts/vendor/neuron_kernel_neff_sim/, offline; see
#                 vendor/README.md). Name the bottleneck engine and the instructions to remove,
#                 fuse or replace.
#     compute     the one engine that bounds the kernel; tag its work per phase as intrinsic,
#                 artifact or movable.
#     bottleneck  why the slowest profile window is slow: what co-occurs (collectives, barriers,
#                 DMA waits, scheduling bubbles) and which ops cause it.
#     gap         significant idle gaps on the bottleneck engine, classified by cause.
#     offload     work on the bottleneck engine that can move to an idle engine and shorten the
#                 critical path.
#     efficiency  instructions that keep an engine busy for little work: under-partitioned ops,
#                 small free dimensions, weight-load imbalance, spill/reload.
#     separation  boundedness, scheduling and dependency issues per region from
#                 qor_separated_analysis.csv.
#     roofline    each region's arithmetic intensity against the trn2 ridge point (te_peak_flops /
#                 hbm_bw_bytes_per_s in neuron-parallelism-planner references/trn2_constants.json);
#                 flag under-utilized engines.
#     sharding    collectives, copies and reduces that exist only because of the shard axis or
#                 partition layout.
#     dma-order   anti-dependency stalls, ring depth and prefetch timing from stalls.json.
#   The bottleneck, gap, offload and efficiency analyses query profiler_db with the
#   neuron-nki-profile-querying skill, or go to neuron-nki-profile-analysis-agent.
# record-analyze is ENFORCED (mirrors framework_loop.py's on-disk artifact rule): a non-stall analyze must cite
# an EXISTING findings file per analysis, and (via --applicable-from) COVER analyze_local's
# dispatch_specialists. Use --recs 0 for an explicit no-recommendations stall.
$IG record-analyze --recs <n> --applicable-from <analyze_local.json> \
    --specialist-findings '[{"specialist":"<analysis>","findings_path":"<file that exists>"}, ...]'
#     (each findings_path MUST exist; uncovered applicable set is refused unless --accept-partial "<reason>")
$IG check implement
python3.12 $K/kernel_loop_scaffold.py worktrees --repo $REPO --base <sha> --ids <fixes>
#   subagent neuron-nki-writer-agent per fix (edit only its worktree src/, compile-gate, commit)
$IG record-candidates --candidates '[{"id":..,"sha":..,"worktree":..}]'
#   authoritative re-measure each committed candidate:
python3.12 $K/kernel_loop_scaffold.py remeasure --repo $REPO --base <sha> --worktree <wt> --node "<NODE>" ...
$IG record-remeasure --candidates '[{"id":..,"cycles":..,"passed":..,"noop":..}]'
$IG verdict                  # exit 0 = ACCEPT_PENDING_CONFIRM (names the candidate); exit 3 = STALL
#   if ACCEPT_PENDING_CONFIRM: re-measure that candidate ONCE MORE, then:
$IG confirm --candidate <id> --cycles <c2> --passed <bool>   # accept only if it ALSO clears the bar

# terminal (check iterate returned STOP):
$IG finalize                 # emits winner sha + result; then:
python3.12 $K/kernel_loop_scaffold.py finalize --repo $REPO --base <sha> --winner-sha <winner|"">
$IG audit                    # coverage of the loop
```

Then **vendor the loop winner** into `<model_dir>/kernels/`, integrate it behind a default-off
`VLLM_NEURON_BACKEND_…` flag, pass **numeric equivalence** (equivalence agent), and **reprofile the
full model at the same served config** to confirm a device-time win. `framework_loop.py complete
kernel_optimize` now requires ALL of: the finalized `loop_state.json`, a `vendor_manifest.json` whose
`copied[]` kernels exist under `<model_dir>/kernels/`, the pre/post model-level device profiles, and the
win flags — e.g. `complete kernel_optimize --artifacts <…/kernel_loop/<run-id>/loop_state.json>
<vendor_manifest.json> <post_profile.parquet> --sub kernel --baseline <ns> --post <ns> --same-config
--changed-path-executed --equivalence-passed`. Invariants held
by the inner gate (do not re-implement in your head): accept iff `cycles < best*(1-margin)` AND the
confirm re-measure also clears; no-op-diff candidates are excluded; terminate ONLY on `max_stall`
or `n_iters`; `best_sha` chains across accepted iterations. `measure.py` remains the sole pass/fail +
cycles oracle. A stall is a valid, honest outcome. (Legacy pi `optimize.mjs`/`optimize_workflow.js`
remain in `orchestrator/pi/`+`orchestrator/` — intentionally KEPT IN PLACE (Item 6) for
reference, NOT used on this path.)

### 7. Calibrate and report  → `framework_loop.py check report`
Record floor-vs-actual for the binding metric — the analytic floors from steps 1-2 are
theoretical, and a report that never compares them to a measured run cannot honestly state
whether the SLA is met. `framework_loop.py` blocks `report` until at least one calibration exists:

```bash
python3.12 $S calibrate --metric ttft_ms --floor 323.1 --actual <measured> \
    --direction max --evidence measured --verdict <met|not_yet|ceiling|infeasible> \
    --artifacts <bench stdout path>
```

**A large measured/floor gap is an implementation finding, not a hardware ceiling (G1/G3/K1).**
`framework_loop.py` refuses a `ceiling`/`infeasible` verdict at `report` when the gap is ≥2×: the words
"ceiling / unreachable / infeasible / documented miss" are unavailable while the machine runs
several-fold under its own floor and in-scope layers (config sweep, precision, kernel on the
binding op) remain untried. The admissible verdict there is `not_yet`, with the untried layers
named. Hold **achieved / entitled / required** apart — a large achieved-vs-entitled gap is a
mandate to continue, whatever entitled-vs-required says.

**Tag every aggregate MEASURED or PROJECTED (E5).** A node aggregate is *measured* by running
N replicas concurrently and summing — never by per-replica `× N`. `framework_loop.py` refuses a `met`
verdict recorded with `--evidence projected`; a `× N` figure may motivate a run, never certify
one. Record the calibration with `--evidence projected` until you have the concurrent
N-replica bench.

**Before any met/miss/infeasible verdict, run `framework_loop.py audit`** (coverage check, runnable on
partial state, J5/J14): a stage whose artifact is the wrong class — e.g. a serve log recorded
under `profile` — is reported NOT RUN, and you may not issue a verdict over missing evidence.

Deliverable: `docs/performance/<model>_optimization_tracker.md`, following the in-tree
`docs/performance/gemma4_optimization_tracker.md` format — a timeline table with one row per
landed change and its measured delta, a per-section/per-kernel breakdown, copy-pasteable
reproduction commands, and a ranked outstanding-bottleneck table with headroom and difficulty.
Assemble it from the `## STATUS` blocks and `STEP_NN` deep dives written *during* the run
(`references/INVESTIGATION_OPTIMIZATION_PLAYBOOK.md` §2/§3) — reconstructing the timeline from
memory at report time is how measured deltas lose their artifact paths.

### 8. Stop condition  → `framework_loop.py stopcheck`
Stop when the applicable Gate-A operating point(s) are met (single-request latency and/or
aggregate throughput at concurrency). Do not chase a single simultaneous instant the latency/
throughput coupling makes impossible.

**"All 7 stages ran" is NOT the stop condition, and you may not declare the campaign done by
completing `report` (K6).** The ONLY gate that may declare a campaign finished is
`framework_loop.py stopcheck`, and your `goal complete` summary MUST cite a `stopcheck` run that exited 0:

```bash
python3.12 $S stopcheck --run-id $RUN_ID --legs latency throughput   # non-zero = NOT done
```

`stopcheck` refuses unless, for EACH declared leg: a calibration exists **tagged with that
`--leg`**, is `--evidence measured`, and carries verdict `met` — or `exhausted_miss` with an
EMPTY `--untried` list AND a gap `< 2×`. `not_yet` is non-terminal and always fails (keep
working); a projected number may motivate work but may never stop it (E5); a leg with no
tagged calibration is UNCERTIFIED and cannot be silently skipped (K6). It also refuses while any
**binding blocker is open**: a blocker on a binding metric is closed only by
`framework_loop.py blocker --resolve <id> --artifact <retry-evidence>` (the named workaround was actually
attempted) or `--escalate <id> --reason <hand-off>` — recording a workaround is not attempting
it (K7). Never assert a budget/quota/"out of device time" to justify stopping unless a tool
result establishes it; a per-stage idle watchdog is not a global budget (K6).

---

## Two cross-cutting rules learned from real runs (do not skip)

**Integration adaptations are a first-class source of the binding bottleneck.** When a
model is ported/adapted into a diverged tree, the locally-correct fit choice (Step 0/5) can
become the Step-4 binding cost. Real incident (`generic-encoder-only-model`): the port was
adapted to return full `[T,H]` hidden states and pool on the host `DispatchPooler` (the
tree already had one). That was invisible in CPU equivalence and in the device
`nc_exec_running` window, but forced a 4MB device→host `nrt_tensor_read` per request (~2ms)
that pushed E2E over SLA; the fix was on-device pooling. So in Step 4, explicitly ask "what
did integration change vs the original port?" and check anything that alters output shape
or moves an op host-side FIRST.

**"Device time meets the SLA" ≠ "the request meets the SLA".** The live `nc_exec_running`
trace is authoritative for **device execution only**. An E2E-latency SLA also includes host
overhead (tokenization, dispatch, device↔host transfers, framework/Python) the trace does
not span. State which quantity the SLA is defined on. If it's E2E, report device time as
the trustworthy lower bound and name the host portion as real-but-not-captured — do not
declare the SLA met on device time alone, and do not quote wall-clock as if it were the
trustworthy device measurement.

## Evidence trail & investigation cadence (`references/INVESTIGATION_OPTIMIZATION_PLAYBOOK.md`)

**First, bind the project root — it is an INPUT, and every delegated agent must get the same one.**
**CONVENTION (mechanically enforced): `NEURON_PROJECT_ROOT` MUST be the current working directory
of the harness you run in — never a hand-picked subdirectory (e.g. a repo checkout beneath the
cwd).** Leave it unset and it defaults to the cwd, which is the only correct value; if you export
it, export it equal to the cwd (`export NEURON_PROJECT_ROOT="$(pwd)"`). `scripts/framework_loop.py`,
`scripts/kernel_loop.py`, and `scripts/stage_kernel_tree.py` all **refuse to run** (exit 2, hard
config error) when `NEURON_PROJECT_ROOT` — or a `--project-root` — resolves to anything other than
the cwd, because pinning the root to a subdirectory scatters `agent_artifacts/` off the one campaign
trail the orchestrator must audit (a real incident this rule exists to stop). So: `cd` to the
project root, then pass that same cwd-root down on every delegation and skill invocation — the
parallelism-planner and hardware-entitlement skills take it as `--project-root`, the vllm-neuron
profiling skill writes under it, and the analysis / querying skills write their parquet and reports
under it. Every `agent_artifacts/...` path in this skill and in the playbook is relative to that
root.

This matters more for the orchestrator than for any single agent, because Gate B says a claim
counts only when it is *an artifact a delegated agent produced and you verified on disk*. Sub-agents
that each default to their own cwd scatter those artifacts across unrelated directories, and the
campaign's plan, per-operator floor, profile, ingested parquet and deep dives stop being one
auditable trail — which is the same failure as having no trail. One export; verify the paths you
audit are under it.

The gate enforces *order*; the playbook enforces *evidence*. Load
`references/INVESTIGATION_OPTIMIZATION_PLAYBOOK.md` at task start and write its artifacts **as you
work, not in a batch at the end** — a campaign that produced the right number but no trail cannot be
audited, reproduced, or handed off, and `framework_loop.py audit` will report it as NOT RUN.

Its seven operating principles are the ones this workflow leans on hardest:

1. **Evidence over narrative** — every cost/bottleneck claim cites a tool result from this session.
   For the orchestrator that means *an artifact a delegated agent produced and you verified on disk*,
   never a scraped serve/bench stdout line (playbook §7 delegation caveat; Gate B; G4).
2. **Re-derive inherited conclusions** — recompute the top term yourself; a mislabeled
   "residual/other/irreducible" bucket is where the large wins hide (Gate B point 5).
3. **Two-part validation** — a fix is real only if the mechanism moved **and** the E2E metric moved.
   Mechanism moved + metric flat = wrong attribution, and it becomes the new top task; metric moved +
   mechanism unmoved = you do not yet understand the lever. This is the step-6 exit condition.
4. **Own your own regressions explicitly** — when an earlier change of yours caused the problem, say
   so and fix it.
5. **Drive each lever to a definite verdict** before moving on — config → compiler/flags → kernel,
   recording negatives. A documented negative is progress (and is what *Known dead-ends* above is
   made of).
6. **Preserve a known-good state** — keep the best verified config live after every experiment; back
   up every source edit to a sibling file.
7. **State what you did NOT verify** — hold the confirmed/assumed boundary explicitly.

**Artifacts and where they land** (playbook §1/§7, bound to the `--run-id` you pass framework_loop.py):

- **Deep dive** `agent_artifacts/data/<run-id>/deep_dives/STEP_NN_<topic>.md` — one per major
  investigation step: premise → hypothesis/lever → numbered evidence (tables for sweeps) → verdict →
  what it localizes next. This is the natural argument to
  `framework_loop.py complete <stage> --artifacts`. Template in playbook §2.
- **Tracker** `docs/performance/<model>_optimization_tracker.md` — append-only `## STATUS <ts>`
  blocks at every measured result, landed fix, or direction change, each naming the verified-best
  config and how to reproduce it. The step-7 deliverable is assembled from these, so do not defer it
  (playbook §3).
- **Lessons** — a mistake or find that generalizes beyond this task appends a row to
  `references/FRAMEWORK_MODEL_OPTIMIZATION_LESSONS.md` or
  `references/KERNEL_OPTIMIZATION_LESSONS.md`, keeping the `### <code>` numbering stable so existing
  citations do not rot (playbook §4).
- **Scratch/launchers/logs** → `agent_artifacts/tmp/`; traces → `agent_artifacts/data/<run-id>/profiles/`;
  never the project root. Playbook §5 has the per-stage table of which deep dive to write when.

**Verdict vocabulary — use these four words and no others** (playbook §6): **WIN** (mechanism and
metric both moved, with numbers), **REGRESSION** (worse, with the number and suspected cause),
**RULED OUT** (tested, didn't help, with the reason and what would have changed it), **BLOCKED**
(can't test; the blocker and what would unblock it). No lever is "done" without one of these and its
supporting number.

The mapping to the gate is deliberately lossy in one direction: **a lever's RULED OUT is not a
campaign-level `ceiling`/`infeasible`.** `framework_loop.py calibrate` takes `met | not_yet | ceiling |
infeasible` and refuses the last two at a ≥2× measured/floor gap (G1/G3/K1) — a run full of honest
RULED OUT levers still reports `not_yet` with the untried layers named. BLOCKED on a capture is
`framework_loop.py blocker`, an audit record that does **not** open `analyze`.

## Optimization decision discipline (checklist to load at task start)

0. **Scope check first**: confirm the serving mode from the run-spec and the planner
   (`colocated` or `disaggregated`), and plan every role inside the budget its placement gives
   it (see SCOPE). Do not switch modes to escape a miss. And **run
   `framework_loop.py check <stage>` before every stage** — the step order is enforced, not
   advisory.
1. Read each skill's `references/` before using it — including **this** skill's
   (`references/INVESTIGATION_OPTIMIZATION_PLAYBOOK.md` for the evidence trail,
   `references/FRAMEWORK_MODEL_OPTIMIZATION_LESSONS.md` /
   `references/KERNEL_OPTIMIZATION_LESSONS.md` for every lesson code cited here,
   `references/OPTIMIZATION_BOOK.md` before kernel work) — AND look for an existing run-spec for
   this model in `agent_artifacts/` and each skill's `samples/`; re-test stale
   "SIGSEGV/heap-corrupt" claims against the current compiler.
2. Classify the ask (latency-optimized prefill / throughput-optimized decode / joint SLA),
   then reconcile the applicable operating point(s) — `(latency point)`, `(throughput point)`,
   or `(latency point, throughput point)` — and find the
   `DP=N × TP=(latency-optimal TP)` config BEFORE profiling or declaring infeasible (Gate A).
3. Delegate, don't hand-roll; but verify delegated root-causes against primary evidence
   (Gate B 5-point checklist), especially "unfixable except by big-effort-X" claims.
4. Profile from the live device trace; never subtract across separate captures; expect the
   isolated replay to undercount by a large margin.
5. Prune known dead-ends; apply confirmed levers directly rather than escalating past them.
6. Sweep the valid TP axis and report the whole curve — never assume max-TP without the
   sweep.
7. Confirm the binding op before optimizing it; **exhaust the configuration sweep (blocks,
   max_num_seqs, batched tokens, optimization-level, KV dtype, quantization) BEFORE writing a
   kernel**; validate new kernels at production batch; calibrate floor-vs-actual; stop when
   the two SLA points are met.
8. Do not stop at "found a smaller/different number, flagged uncertainty" — resolve the
   question with the correct tool or explicitly exhaust the tooling and say so.
9. **Write the trail as you go, not at the end**: a `STEP_NN` deep dive per major investigation
   step, a tracker `## STATUS` block at every measured result / landed fix / direction change, a
   lessons row for anything that generalizes, a backup sibling for every source edit, and
   known-good restored after every experiment. Report every lever as exactly one of
   **WIN / REGRESSION / RULED OUT / BLOCKED** with its number, and state what you did NOT verify
   (`references/INVESTIGATION_OPTIMIZATION_PLAYBOOK.md`).
