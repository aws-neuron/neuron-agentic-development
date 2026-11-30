---
name: neuron-parallelism-planner
description: >-
  Plans TP/CP/DP/EP and component-wise sharding for transformer inference on
  AWS Neuron using an analytic hardware-entitlement model. The required
  run-spec selects the serving planner automatically: colocated uses global
  sharding; disaggregated recommends both DI servers (the kv_producer prefill
  server and the component-aware kv_consumer decode server). Use
  when choosing parallelism, batch size, attention/FFN routes, estimating ITL,
  TTFT, throughput, or HBM, and producing a hardware-sweep target.
---

# Neuron Parallelism Planner

## Overview

Turns a model (HuggingFace `config.json`) + hardware spec into a parallelism and
context-bucket recommendation, using an **analytic hardware-entitlement model** — a
theoretical lower bound that picks where to point the first on-hardware sweep. The engine
(`scripts/planner/`, see [references/design.md](references/design.md)) is a three-layer
pipeline: **aggregate** the model into per-(class, layer-type) segments →  **shard** each by
its TP/CP/DP/EP divisor → attach the ordered component-body activation graph cut → **cost** it
as a per-component roofline step time, then **sweep** the config × context-bucket grid and
**select** under a serving objective.

There is one public planner command. It reads `serving` from the run-spec and dispatches
automatically: `"colocated"` selects the global sharding planner, while
`"disaggregated"` plans both DI roles: the prefill server and the component-aware decode
server.

The aggregation is validated against a meta-device FLOP-counter **oracle** (a shape-exact
`torch` module run on the `meta` device — no accelerator). Projection/FFN/router/lm-head
FLOP and weight counts are ground-truthed, while raw prefill SDPA is compared separately
with the analytic causal active-pair count (`validate_oracle.py`).

## When to use

Use this skill to answer, *before touching hardware*:
- What TP/CP/DP (and EP, for MoE) should I serve this model with, and at what batch size?
- What decode ITL, prefill TTFT, throughput, and per-device HBM should I expect?
- Will TP=N replicate the KV cache? How much prefix-cache headroom is left?
- Which single-node colocated config meets my prefill-TTFT and decode-ITL SLAs at once?
- What speedup can speculative decoding give, given a specific draft model?

## Quick start

Run it from your PROJECT directory (where the harness already is) with the skill's `scripts/`
on `PYTHONPATH` — do NOT `cd` into the skill: generated artifacts are written under the project
root, and the scripts refuse to write inside the skill package rather than pollute it.

```bash
SKILL=$NEURON_AGENTIC_DEVELOPMENT_ROOT/skills/neuron-parallelism-planner/scripts
PYTHONPATH=$SKILL python3.12 -m planner ./my-model-run.json
```

**The project root defaults to the cwd; name it only if the cwd is not your project.** Artifacts
land in `<project root>/agent_artifacts/tmp/`. Pass `--project-root <dir>` (or set
`$NEURON_PROJECT_ROOT`, honored by every skill in this family so one analysis keeps one evidence
trail) when the run-spec lives somewhere other than the project you want the artifacts in — a
test harness driving a shared, maintained run-spec is the case this exists for. The named root
must already exist. There is no separate "write them exactly here" variable: the project root is
the only knob, so to send a run somewhere specific, point the root there.

**The run-spec is required — the skill ships no model.** There is no `configs/` directory and no
default: a planner that silently analyzes some other model when the argument is missing is worse
than one that stops. To get started from something known-good, copy the complete worked example
written out in [samples/granite4-8b-walkthrough.md](samples/granite4-8b-walkthrough.md) (run-spec +
pristine HF config + trn2 constants) into a directory and point at it.

Point it at the run-spec path directly. No environment variable names a run-spec: one that
did would let a run silently analyze whatever model was last exported, which looks exactly
like a real result. The run-spec's `serving` field is authoritative; the caller does not
choose a planner mode on the CLI. Override SLAs with `--prefill-itps-floor`,
`--decode-itl-ceiling-ms` and `--server-throughput-tps-floor`. Override the KV memory budget with
`--kv-cap-fraction` (vLLM Neuron's `VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION`, default 0.30), or
switch to the older fixed-headroom contract with `--reserved-headroom-gib`. `--usable-fraction`
is a legacy sensitivity mode.

**Interpreter:** the planner CLI needs only the standard library. `entitlement_counter.py` /
`oracle_model.py` / `validate_oracle.py` and the tests need `torch` (meta device, CPU) +
`pytest`. Use an interpreter that has the relevant deps (developed with `python3.12`).

## Prerequisites

Settle these before planning a new model.

### Objectives & SLAs

The planner returns the complete runnable latency/throughput Pareto set. It then applies
**gate-then-rank** selection: SLA constraints decide which candidates are valid and a
throughput metric ranks the survivors. If no candidate satisfies every constraint, the
planner leaves selection to the orchestrator instead of silently choosing an SLA to violate.

**Serving mode comes from the run-spec.**

- `"colocated"` uses the global sharding planner. One replica serves both phases, so a
  candidate must meet both prefill-TTFT and decode-ITL ceilings and fit within one node
  (`TP * DP <= cores_per_node`).
- `"disaggregated"` recommends the two DI servers separately, on the cores run-spec
  `"di_placement"` gives each:
  - `"single_node"` (default): ONE prefill server and ONE decode server share one node,
    each spanning exactly half its logical cores (TP × DP = 32 on trn2.48xlarge). Replicas
    come only from that server's `--data-parallel-size`: a dense TP8 mesh is one TP8×DP4
    server. A MoE mesh narrower than the half is not offered, because widening its DP would
    put the experts across DP engines.
  - `"separate_nodes"`: each server role gets a whole node's cores, filled with as many vLLM
    servers as fit (`instance_count = node cores / (TP × DP)`). A MoE mesh keeps its own
    expert group per server, so one wide-EP server (TP8×DP8 EP64) and several smaller ones
    (TP8×DP2 EP16 ×4) are separate candidates.

  Node throughput covers the role's cores (half the node under `"single_node"`).
  `result.json` `placement` records the layout.
  - **Decode server** (`kv_role: kv_consumer`) uses the component-aware planner. It sweeps
    per-component routes and gates on decode HBM and ITL; its result is the top-level
    `contexts` block.
  - **Prefill server** (`kv_role: kv_producer`, `planner.prefill_plan`) sweeps TP × DCP ×
    DP (× EP) at one prompt per engine. A candidate must meet the TTFT ceiling and admit
    the prompt's KV. Candidates are ranked by node input throughput (prompt tokens/s from
    every replica that fits on one node). Its result is the `prefill` block.
  - Out of scope:
    - the P:D replica ratio, and any single-node split other than half and half;
    - multi-node DI;
    - the KV connector, the prefill-to-decode KV layout compatibility and the KV transfer.

Both modes remain single-node and reject any physical instance wider than the node.

**Prefill-server search space.** TP × DCP × DP replicas, with expert parallelism inside one
engine. Expert parallelism across the DP engines is priced but blocked (run-spec
`"allow_prefill_wide_ep": true` lifts the blocker); component DP is not offered. The vLLM
Neuron support behind these rules is in [references/design.md](references/design.md) §4.3.

That leaves one decision:

1. **Optimization objective** — which metric the planner selects a config for. Three options,
   described below.

#### The three objectives

**1. Maximize OTPS under SLA ceilings (default).** Select the config with the highest decode
throughput per node among those that meet the latency SLAs. This objective requires the SLA
ceilings as input:
- **Decode ITL ceiling** (`decode_itl_ceiling_ms`) — the maximum acceptable inter-token
  latency, in ms.
- **Prefill TTFT ceiling** — the maximum acceptable time-to-first-token, set via
  `prefill_itps_floor` (an input-tokens/s floor) or `prefill_ttft_ceiling_ms` (a flat ms
  ceiling).

Gate on BOTH ceilings (colocated serves both phases from one replica). Keep
only the configs that stay under the applicable ceiling(s), then pick the one with the highest
OTPS. Both ceilings are required inputs for this objective.

**2. Minimize prefill TTFT.** For a user who cares only about first-token latency. Select the
config with the lowest prefill TTFT; do not consider decode throughput or footprint. Because
prefill is compute-bound and parallelizes efficiently, this favors configs with more cores.

**3. Maximize decode OTPS.** For a user who cares only about decode throughput. Select the
config with the highest per-node OTPS, without applying the ITL ceiling. This favors
large-batch configs, which achieve high throughput but higher inter-token latency.

#### Why the objective matters

Latency and throughput are controlled by the same two settings — batch size and core count —
and they pull those settings in opposite directions:
- **Batch size.** OTPS is highest when the batch fills the available memory, but a larger batch
  raises ITL, because each decode step processes more sequences. Low ITL therefore requires a
  smaller batch than maximum OTPS.
- **Core count / TP.** Low TTFT and low ITL improve with more cores and higher TP. Per-node
  throughput improves with the opposite: smaller footprint per replica, scaled out with data
  parallelism.

Because of this, no single config is best on all three metrics. The default objective maximizes
throughput within the latency limits you specify; the other two optimize a single metric with
no latency constraint. Choosing an objective determines which point in the latency-throughput
tradeoff the planner selects.

### Model & hardware (the run-spec)

Everything is driven by a **run-spec JSON** (a complete one is written out in
[samples/granite4-8b-walkthrough.md](samples/granite4-8b-walkthrough.md)).
To plan a different model/hardware, write a new run-spec and point the CLI at it:

```bash
python3.12 -m planner /path/to/my-model-run.json
```

A run-spec needs:
- `"model"` — display name.
- `"hardware_name"` — short label (e.g. `"trn2"`).
- `"hf_config"` — path (relative to the run-spec) to the model's **pristine** HF
  `config.json`. Drop it in unmodified; `arch_from_hf` parses it (tolerates flat or
  `text_config`-nested, dense or MoE — both the `enable_moe_block` and the
  `n_routed_experts` conventions, with optional always-on shared experts and a
  dense-then-MoE layer split via `first_k_dense_replace` — standard GQA/MHA or
  Multi-head Latent Attention via `kv_lora_rank`, mixed sliding/global attention via
  `layer_types`, tied or untied embeddings, `max_position_embeddings`).
- `"hardware"` — path to a hardware-constants JSON, resolved relative to the run-spec. Point it
  at the skill's file **in place** (a path into this skill's `references/`); do not copy it.
  - [references/trn2_constants_empirical_collectives.json](references/trn2_constants_empirical_collectives.json)
    — **use this by default.** Collectives are priced from measured trn2 data
    (`trn2_collectives_lnc2.json`, see [references/collectives-data.md](references/collectives-data.md)).
    The analytical ring prices only a collective whose group (operation, group size, stride) has
    no record, or whose message is outside the measured sizes; measured sizes are not
    extrapolated. For trn3 use `trn3_constants_empirical_collectives.json` (LNC1) or
    `trn3_constants_lnc2_empirical_collectives.json` (LNC2).
  - [references/trn2_constants.json](references/trn2_constants.json) — the same hardware
    ceilings, but every collective is priced by the analytical ring formula (1.5 µs per hop,
    100 GB/s achieved bandwidth). Use it only to compare against the measured run.

  A copied empirical file fails to load (`FileNotFoundError`): it names its collectives file
  relative to itself. To confirm which pricing ran, check `"cost_model"` (`empirical` or
  `analytical`) on the collectives in `execution_breakdown.json`.
  Every number the planner prints divides by these constants, so a stale constant is a
  silently wrong plan; to calibrate one, see the hardware-entitlement skill's
  `references/microbench-calibration.md`.
- `"serving"` — `"colocated"` (default, global sharding) or `"disaggregated"` (DI: the
  prefill server plus the component-aware decode server). This field chooses the planner
  automatically.
- `"contexts"` — a non-empty, strictly increasing list of context lengths within the model's
  maximum context. Set it to the context lengths your workload serves.
  - `"disaggregated"`: required, no planner-side default. The decode server is planned at
    each context, and the prefill server is planned on a prompt of that length.
  - `"colocated"`: optional. Each context is planned and selected on its own: prefill TTFT
    on a prompt of that length, decode ITL and KV admission at that context. Absent, the
    planner picks six buckets from 8k to the model's maximum context itself. `result.json`
    `selection_criteria.contexts` and `context_source` (`runspec` or `select_buckets`)
    record which were used.
- `"di_placement"` — `"single_node"` (default: one prefill and one decode server on one node,
  half the logical cores each) or `"separate_nodes"` (each role on its own node). Only for
  `"disaggregated"`.
- `"allow_prefill_wide_ep"` — price EP across the prefill server's DP engines as
  launchable (false; vLLM Neuron does not implement it).
- `"decode_itl_ceiling_ms"` — decode inter-token-latency ceiling (50).
- `"server_throughput_tps_floor"` — optional minimum per-node server throughput. A candidate
  must satisfy this and the applicable latency constraints to be selected.
- `"prefill_itps_floor"` — prefill TTFT SLA as an input-tokens/s floor (30000). Higher floor
  ⇒ tighter TTFT ceiling (`ttft_ceiling(S) = S / floor`, scaled with context).
- `"prefill_ttft_ceiling_ms"` — alternative way to state the prefill SLA: a flat TTFT ceiling
  in ms applied at every context. Mutually exclusive with `prefill_itps_floor`.

Physical serving config (run-spec fields, all optional; defaults in parentheses). Unlike the
objective/SLA fields above, these change the *system being modeled*, not what selection
optimizes for:
- `"kv_dtype_bytes"` — KV-cache element bytes if different from the weight dtype (e.g. fp8 KV).
- `"weight_dtype_bytes"` — **served WEIGHT element bytes** when they differ from the model dtype
  (1 = FP8, 2 = BF16). Absent => the model dtype. This applies to every weight, including
  a tied embedding/lm_head table, unless an untied lm_head explicitly declares the exception
  below.
  Decode is weight-HBM-bound, so this is the single biggest decode lever for a model whose
  checkpoint is already quantized.
- `"lm_head_dtype_bytes"` — optional served element bytes for a separate, **untied** lm_head
  when it intentionally differs from the other weights. Absent => `"weight_dtype_bytes"`.
  A tied model rejects a conflicting value because embedding and lm_head are the same object.
- `"compute_precision"` — `"bf16"` (default) or `"fp8"`. `"fp8"` scales the tensor-engine peak by
  `"fp8_te_peak_multiplier"` (default 2.0), which is what moves **prefill** (compute-bound).
  Set these two together: halving the weight bytes without also modeling the FLOP speedup
  understates an FP8 prefill by ~2x. Both are modeled INSIDE the engine — never apply a
  precision factor to the engine's output by hand.
  Worked example: copy a run-spec and set `"weight_dtype_bytes": 1` together with
  `"compute_precision": "fp8"` to A/B an FP8 deployment against its BF16 baseline.
- `"mbu"` — achieved fraction of HBM bandwidth for weight and activation bytes, in (0, 1] (default 1.0 = the
  bound; below 1 the precision record carries `mbu`, `mbu_kv`, `mfu` and `estimate: true`).
- `"mbu_kv"` — achieved fraction of HBM bandwidth for KV-cache bytes, in (0, 1] (default 1.0 = the bound).
- `"mfu"` — achieved fraction of the tensor-engine peak, in (0, 1] (default 1.0); applied once to the peak, so
  step times, roofline figures and the entitlement table agree.
- `"dcp_choices"`, `"attention_dp_choices"`, and `"mlp_dp_choices"` — optional
  launch-capability restrictions for a model/framework port. Every list must
  include 1. `"dcp_choices_by_attention_variant"` may further restrict a mixed
  attention model. Component lists can be scoped to calibrated base meshes with
  `"attention_dp_common_tp_choices"` or `"mlp_dp_common_tp_choices"`.
- `"activation_io_policy"` — component activation-HBM contract. The default,
  `"component_boundary"`, reads one gathered attention/FFN body input and writes one
  pre-collective body output while allowing ideal internal fusion/residency. The
  sequence-parallel residual/norm bridge is outside the current floor. `"per_operator"`
  replaces the body graph cut with every operator input/output interface for a
  decomposed/eager experiment.
- `"component_collective_policy"` — component-boundary collective contract.
  `"vllm_neuron_layout_preserving"` (default) models the currently observed
  vLLM-Neuron MLP-DP narrowing route (`ReduceScatter` followed by the target
  TP `AllReduce`). `"ideal_single_all_reduce"` models a framework-level
  slotted super-group `AllReduce` across widening boundaries and one
  super-group `AllReduce` plus local slice across narrowing boundaries.
  Run otherwise identical specs under both values to separate current
  framework expectations from the framework-ideal ceiling.
- `"kv_head_sharding"`: `"even"` (default) or `"padded"`. TP must shard every attention group's
  KV heads evenly, as vLLM's `QKVParallelLinear` requires: `n_kv % TP == 0` when TP ≤ n_kv, and
  `TP % n_kv == 0` when TP > n_kv.
  - Example: 10 KV heads rule out TP4 and TP8.
  - A rejected TP is listed with its reason in `result.json["feasibility"]["excluded_tp_degrees"]`.
  - Use `"padded"` only for a stack that pads or replicates KV heads up to the TP degree. The
    padding cost is not modelled.
- **KV memory budget.** Admission mirrors vLLM Neuron's `determine_available_memory`
  (`neuron_worker._compute_kv_budget`) by default, per logical core:
  `total = HBM × gpu_memory_utilization` and
  `KV budget = min(total − parameters/buffers, total × kv_gmu_budget_cap_fraction)`, rejected
  below `minimum_kv_budget_gib` (1 GiB).
  - On trn2 the cap is 0.30 × 0.9 × 24 GiB = 6.48 GiB/rank. It binds for any config whose
    parameters are under ~15 GiB/rank, so it usually sets the max admitted batch.
  - `result.json` reports the budget per point: `memory.kv_budget_gb_per_rank`,
    `memory.kv_budget_binding` (`kv_gmu_budget_cap` or `hbm_after_parameters`), and the
    parameters per rank, `memory.model_weight_gib_per_rank`.
  - Run-spec fields:
    - `"gpu_memory_utilization"` (0.9) and `"kv_gmu_budget_cap_fraction"` (0.30): set them to the
      launch's `gpu_memory_utilization` and `VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION`. Raising the
      cap is the lever for more concurrency, but the remaining (1 − cap) share must still hold the
      compile-time activations and scratch.
    - `"model_buffer_gib_per_rank"`: measured non-parameter buffers.
    - `"reserved_hbm_gib"`: selects the older fixed-headroom contract (HBM − parameters − headroom)
      for stacks that still use it.
    - `"usable_hbm_fraction"`: legacy capacity × fraction sensitivity mode.
  - Precedence: CLI > run-spec > hardware JSON > defaults.
- `"runtime_constraints"` — path (relative to the run-spec) or object with the runtime's refused
  rank-group strides (trn2: [references/trn2_runtime_constraints.json](references/trn2_runtime_constraints.json));
  overrides the hardware JSON's. Absent ⇒ every group is routable. Refused: what vLLM Neuron's
  parallel state raises on (attention-DP groups at a refused stride) and, by default, MLP-DP groups at
  a refused stride (vLLM only warns, but they abort at the first decode warmup on trn2). Every other
  group is priced and carries vLLM's warning (`runtime_warning`).
- `"allow_refused_stride_mlp_dp"` — `true` restores pricing MLP-DP groups at a refused stride with
  vLLM's warning instead of refusing them (default `false`).
- `"ep_degree_choices"` — optional list restricting a MoE model's expert-parallel degrees (every valid
  degree is swept by default; 1 adds the EP-off mesh). A degree is valid when it divides the expert count and
  the world, `ep_tp` divides the expert intermediate, and each rank keeps at least 512 expert columns (four
  128-wide tensor-engine tiles): `ep_tp` <= 4 for GPT-OSS, <= 8 for Muse Spark.
- `"expert_weight_dtype_bytes"` — served bytes per routed-expert weight element (e.g. `0.5` for
  MXFP4 experts). Absent => `"weight_dtype_bytes"`.
- `"expert_dispatch_policy"` — `"ideal"` (default) prices every legal dispatch realization (a concrete sequence of
  collectives and local expert work that runs an expert route on the mesh); `"vllm_neuron"`
  drops the realizations the framework lacks (today the variable all-to-all on a single trn2 node). The key
  selects realizations only and never changes the price: under both, every expert rank is priced at its routed
  (token, expert) pairs and its active local experts' bytes. Under both, a variable all-to-all is offered only on a
  group with a measured all_to_all_v record for its exact shape (no runtime data: taken not to run); the fixed-size
  form always stays.
- `"expert_traffic"` — optional measured routing: a path (relative to the run-spec) to an expert-selection
  histogram (`per_layer_counts`, one row per MoE layer, or a flat `counts` row, with `top_k`) or
  `{"path" | "counts" | "per_layer_counts", "top_k"}` (inline counts take this form); or one of the stated cases: `"balanced"` (the default:
  every partition the even share), `"random"` (each expert equally likely; each step waits for the busiest
  partition of the draw), `"worst"` (the busiest partition at the cap, the hottest expert in every
  token's top-k) or `{"skew": x}` (the busiest partition carries x times the even share). With a histogram the
  busiest EP partition is the one holding the hot experts, in decode and prefill; every expert load reports its
  `skew_factor` (the charged partition's pairs over the even share), `expected_idle_partitions` (partitions no
  token routes to in a layer) and `partition_duty` (the mean partition's pairs over the charged partition's).
  `result.json` carries that record on every expert-parallel candidate's operating point (`expert_load`, with
  `routing` naming the case) and the routing assumption at the top level (`expert_routing`), so a profile is
  compared with the load the planner priced.

The grid choices (`TP_CHOICES`, `CP_CHOICES`, `DP_CHOICES`, `MAX_CORES`), bucket count
(`N_BUCKETS`), and batch granularity are constants in `scripts/planner/plan.py` — edit those
only to retune the search, not to change the model.

**Validate the engine against the oracle first.** Before trusting a plan for a new model,
confirm the analytic aggregation matches the meta-device oracle on that model's shapes:

```bash
python3.12 validate_oracle.py <model-name-or-run-spec-path>
```

Weight bytes should match `corrected_weight_bytes` to well under 1% and decode FLOPs within
a few %; a large gap localizes a missing term. For prefill, `validate_oracle.py` reports the
raw meta SDPA count separately from the analytic causal active-pair count.

**If the architecture differs from the worked example** (a new attention variant beyond
GQA/MHA/MLA, a routing scheme the parser does not recognize, an op that lives only in a kernel
language), **read [references/oracle-construction.md](references/oracle-construction.md)**.

### Parallelism axes

- **TP** shards each layer; capped at the query-head count. **CP** is carved from TP
  (`TP % CP == 0`, adds no cores) and shards the KV cache / prefill sequence. **DP** replicates
  (dense: free throughput scale-out; MoE: widens expert sharding, `world = TP·DP`); a plan's
  `instance_count` replicas run as independent servers, which the framework places
  (`neuron-framework-optimization` D17).
- **EP** shards routed experts across `world`; swept only for MoE models (a dense model has no
  routed experts, so EP is a no-op).
- **PP is out of scope** — not implemented by the Neuron inference stack; the grid pins PP=1.

## Reading the output

`python3.12 -m planner <run-spec>` first reads `serving`, then:

- for `"colocated"`, returns the runnable global Pareto set; or
- for `"disaggregated"`, returns two things: the decode server's runnable
  global/component-aware Pareto set (`contexts`), and the prefill server's Pareto
  candidates and selection (`prefill`).

The planner selects the highest-throughput candidate only when it satisfies every SLA
constraint. Otherwise `selected_candidate_id` is null and the orchestrator chooses among
the reported Pareto candidates. For an arbitrary non-Pareto cell, call
`planner.build.cell(...)` and read its `by_type` field, or use the `--cell` CLI mode (see
`samples/granite4-8b-walkthrough.md` for a worked write-up). Selected operating points
receive the component and collective latency view in `execution_breakdown.json`.
MoE rows read `TP16 DP4 EP32`: `bs` is one engine's batch, and a cell's `moe_dispatch` names
the realization kept.

### Disaggregated (DI) output

No second command is available or required. Put the contexts in the run-spec:

```json
{
  "serving": "disaggregated",
  "contexts": [8192, 32768, 131072]
}
```

`result.json` (schema 4.1) then carries both roles:

- `contexts` is the decode server, described below.
- `prefill.contexts[<ctx>]` is the prefill server. Each holds:
  - `selection_status`, `selected_candidate_id` and `ttft_ceiling_ms`.
  - `closest_candidate_id`: the lowest-TTFT runnable candidate, set when none meets the
    ceiling.
  - `blocked_meshes`: each mesh's launch blockers.
  - The Pareto `candidates` (node input throughput vs TTFT vs cores per replica). Each
    carries its `configuration.launch` (the `vllm serve` settings) plus `metrics` and
    `memory`.
    - Launch settings: `kv_transfer_config` with `kv_role: kv_producer` (the connector is
      chosen with the decode pool, not planned), TP/DP/DCP/EP, `max_num_seqs 1`, `max_num_batched_tokens` = the prompt
      bucket, `num_seqs_buckets [1]`, and at DCP > 1 `cp_kv_cache_interleave_size` =
      `block_size`.
    - `metrics`: TTFT, replica and node input throughput, and DCP / expert-dispatch
      communication.
    - `memory`: peak HBM and `kv_handoff_capacity_requests`, the prompts whose KV the pool
      holds while awaiting handoff.
`execution_breakdown.json` adds `prefill_execution_plans`, one per prefill candidate. Each
reconstructs that candidate's TTFT from its component times plus TP / DCP / expert-dispatch
communication.

The prefill TTFT is the prefill pass alone. It excludes the KV transfer, the decode
server's first step and queueing.

Then use the normal planner command:

```bash
python3.12 -m planner /path/to/my-model-run.json \
  --project-root /path/to/project
```

For each run-spec context, the batch sweep starts at the smallest system batch that gives
every node-level request replica at least one request, then sweeps powers of two through the
largest HBM-fitting batch and includes the exact lower and upper limits. A TP/DP base cell is
skipped when its replica count exceeds the requested system batch. Use `--system-batches`
only to request a specific diagnostic subset.

Both serving modes always write these files to
`<project-root>/agent_artifacts/tmp/`:

- `result.json` contains a deduplicated launch-configuration registry, every runnable
  Pareto candidate per context, explicit SLA verdicts, and a fixed-configuration batch
  ladder when a candidate is selected. Its `inputs` block holds the sha256 of the run-spec
  and of the HF config the run read.
- `execution_breakdown.json` reports the cost engine's component totals and every priced
  collective boundary for each Pareto operating point.

The public result does not repeat every transformer layer. Each component route appears
once per semantic attention/FFN/LM-head variant with a `layer_count`. In every execution
plan, component latency plus collective latency must reconstruct the candidate's decode
ITL; the emitted reconciliation fields record that check.

The recommendation uses only controls directly exposed by current vLLM Neuron. For DI it
may be global or component-aware; for colocated serving it is global. Selective
per-attention-variant DCP is excluded because vLLM Neuron currently exposes one graph-wide
`decode_context_parallel_size`. When present, the branch ladder keeps
TP/DP/EP/DCP and every component route fixed and reduces only batch. If the primary point
OOMs on hardware, the orchestrator advances down this ladder rather than switching
sharding implicitly.
- **The ladder's rungs are the decode buckets vLLM Neuron compiles.** That is the selected
  per-replica batch T plus every power of two below it (T = 41 → 41, 32, 16, 8, 4, 2, 1).
- **Each rung carries a `launch` block:** `server_max_num_seqs` = T, `num_seqs_buckets`, and
  `client_concurrency_per_replica`. One server launched with `max_num_seqs=T` has a compiled graph
  for every rung. Reach a rung with client concurrency alone: no recompile, no padding rows.
- **Fallback:** if T fails at runtime, step down on the same server. If T fails at launch or
  compile, relaunch with `max_num_seqs` = the next rung; every lower rung is a bucket of that
  server too.

For every fixed context and system batch, the search first sweeps TP/DP base
cells. For a dense model, equivalent instance groupings are collapsed to the base with the
largest common DP. On an exactly tiled node, this is one full-box DP mesh per TP. DP size 1
preserves independent request lanes, while larger component-DP divisors let a selected
component borrow those lanes.

Inside each base cell, the search evaluates:

- local and Q-gather/LSE DCP attention routes;
- `attention_dp_size` for Attention DP; and
- `mlp_dp_size` for dense MLP DP.

The ordered stitcher tracks the gathered-batch width at every component
boundary. Adjacent components with the same component-DP size reuse that
layout: they do not pay another batch AllGather, and the producer closes with
one AllReduce over `TP * component_dp_size`. When a dense MLP narrows
from component DP 2 back to local DP 1, the current framework route remains
ReduceScatter(2) plus AllReduce(TP). The empirical collective table is used only
for groups and message sizes it measures; everything else uses the analytical
fallback.

The public recommendation enforces the settings that vLLM Neuron actually exposes.
All attention variants use one `decode_context_parallel_size` and one
`attention_dp_size`, and all FFN variants use one `mlp_dp_size`. The internal engine can
retain selective-DCP experiments for later framework planning, but they are not eligible
for `result.json`.
For DCP, the emitted framework record also states that
`cp_kv_cache_interleave_size` must equal `block_size` and speculative decoding must
be disabled.

Each candidate reports common and effective TP/DP, component batch, component floor,
route communication, HBM, and binding. End-to-end selection walks the real layer order
with dynamic programming. It charges each semantic component body once, prices
producer-to-consumer layout transitions deterministically, and retains one best path for
each future-equivalent combination of framework settings and activation layouts.
Collective records include the logical operation, physical implementation, message bytes,
group size, call count, dtype, and total latency. On Trn2, vLLM Neuron implements
Attention-DP's logical AllToAll as an AllGather followed by a local slice; the planner prices
that physical path.

The selected component routes are then composed into the end-to-end cell. The exhaustive
diagnostic sweep keeps every eligible TP/DP base for every system batch; a base is omitted
when its total request-replica count exceeds that batch.

Setting `"serving": "disaggregated"` selects this component sweep for the decode server. A colocated run
uses only the global planner. `mlp_dp_size > 1` is not offered with the static EP dispatch.
Attention DP remains valid with EP.

## Key concepts (read the references as needed)

- **Two "best configs."** Max-batch cells answer the *throughput-capacity* question (low
  TP, small replica, scale via DP). *Interactivity* (low ITL) lives below max batch and
  wants high TP. Do not conflate them. The `--visualize` **`pareto_per_node` figure is the
  interactivity Pareto**: per-node throughput vs ITL swept *below* max batch (one gray curve
  per config over its batch ladder, the DP-normalized frontier bold and batch-labeled) — the
  concrete artifact for this distinction, since the max-batch landscape alone shows a flat,
  ~uninformative ITL.
- **KV does not shard past the KV-head count — it replicates.** The TP ceiling is the
  *query*-head count; per-device KV divides by `min(TP, n_kv_heads)`. This drives both
  long-context decode KV-binding and prefill prefix-cache waste. **If planning TP for any
  GQA/MQA model, read [references/tp-feasibility-and-kv-replication.md](references/tp-feasibility-and-kv-replication.md).**
- **Prefill is its own decision** — matmul-bound, ~100% parallel-efficient, PP=1, scale via
  TP. vLLM Neuron's DCP shards the prefill KV cache, not its compute.
  - Colocated: gated by a TTFT SLA on the same replica that serves decode.
  - Disaggregated: planned as its own `kv_producer` server.
- **Speculative decoding** is not a sharding axis — knobs are γ (draft length) and α
  (acceptance rate); the caller must supply the draft model's requirements explicitly.

Each collective is priced on the rank group that runs it (its record in the collectives file, else the
analytical ring); refused attention-DP degrees are listed with the reason in `result.json["feasibility"]`.
Mechanics: [references/design.md](references/design.md#placement-span-classes-and-the-single-pricing-entry).

### References

- **[references/methodology.md](references/methodology.md)** — the full sweep methodology:
  pipeline, sweep space, oracle validation, the four findings, the two serving objectives,
  prefill + prefix-cache, and caveats. Read when you need to understand or defend a
  recommendation.
- **[references/parallelism-cost-model.md](references/parallelism-cost-model.md)** — how
  TP/PP/CP/DP/EP each scale the four per-device cost terms as a function of degree `d`, in
  table form, plus the speculative-decoding cost model. Read when reasoning about a
  specific axis or tradeoff.
- **[references/tp-feasibility-and-kv-replication.md](references/tp-feasibility-and-kv-replication.md)**
  — why the TP ceiling is the query-head count, how KV replication works, and the
  per-group `kv_bytes_per_device` fix. Read before trusting any high-TP number.
- **[references/oracle-construction.md](references/oracle-construction.md)** — how the
  entitlement oracle is built and why it is a hand-written `torch` module rather than the
  production vLLM/Neuron model, what to do when an op lives only in a kernel language, and
  the step-by-step for building + validating an oracle for a NEW model. **Read before
  adding a model whose architecture differs from the gemma-4-31B example.**
- **[references/design.md](references/design.md)** — the design of the
  `scripts/planner/` engine: the three-layer split (aggregate → shard → cost), the segment
  model, per-layer-type / per-class divisors (TP/CP/DP/EP, decode vs DCP), and the
  per-component roofline-then-serialize cost model. Read before changing how weights / KV /
  FLOPs are counted or sharded, or when adding a new parallelism axis or layer/FFN type.

## Files

The **engine** (`scripts/planner/`) — the aggregate → shard → cost → sweep+select pipeline
(see [references/design.md](references/design.md)):

- `scripts/planner/segments.py` — §1 aggregation: `build_weight/kv/flop_segments(arch)` →
  per-`(class, layer_type)` `Segment` lists.
- `scripts/planner/shard.py` — §2 sharding: `weight_divisor` / `kv_cache_divisor` /
  `flop_divisor` — the single owner of every TP/CP/DP/EP divisor rule.
- `scripts/planner/cost.py` — §3: `per_type_totals` (segments × divisors × operating point →
  dynamic per-(component, variant) records), `apply_activation_records` (split and recompress
  only cost-equivalent component instances), `roll_up_components` for aggregate work
  reporting, and `step_time` (roofline every cost record, serialize, then report one summary
  per component variant without recomputing the roofline).
- `scripts/planner/activation.py` — ordered component DAG, graph-cut boundary tensors,
  component/per-operator activation policies, and operator-interface shape authority shared
  with Hardware Entitlement.
- `scripts/planner/plan.py` — §4 sweep + selection: `build_grid`, `max_feasible_bs`,
  `select_buckets`, `max_cores` (the single-node core cap), and the colocated
  gate-then-rank selection.
- `scripts/planner/build.py` — run-spec wiring: `build_bundle` → `(Arch, HW, segments, meta,
  serving, SLAs)`; `cell(...)` for a single (config, bucket, bs, regime) entitlement (its
  `by_type` field is the per-layer-type breakdown).
- `scripts/planner/__main__.py` — the single CLI dispatcher
  (`python3.12 -m planner <run-spec>`), selecting global or component-aware planning from
  run-spec `serving`.
- `scripts/planner/component_plan.py` — the DI decode component-route sweep and composition
  engine invoked by the dispatcher.
- `scripts/planner/prefill_plan.py` — the DI prefill-server sweep, selection and launch settings.
- `scripts/planner/test_planner.py` — regression + unit tests.
- `scripts/entitlement_formulas.py` — the model/hardware layer the engine is built on: the
  parsed model (`Arch`/`AttnGroup`/`MLAParams`, `arch_from_hf`, `load_runspec`), `HW`, the
  accounting primitives the segments consume, and the topology-aware `comm_total_ms`.

**Validation** — the meta-device oracle the engine's counts are ground-truthed against:

- `scripts/oracle_model.py` — the shape-exact `torch` oracle, built straight from the same
  `Arch` (so config facts can't drift between the two sides).
- `scripts/entitlement_counter.py` — the FLOP/weight/KV-byte counter (subclasses
  `torch.utils.flop_counter`) + the speculative-decoding cost model.
  `scripts/test_entitlement_counter.py` — its tests.
- `scripts/validate_oracle.py` — diffs the engine's analytic totals against the oracle; run
  it when adding a new model.

**Inputs & examples:**

- **No `configs/` directory.** The skill ships no run-specs: a run-spec names YOUR model and
  hardware, and the code never defaults to one. A complete worked example (granite-4.1-8B on trn2)
  is written out in `samples/granite4-8b-walkthrough.md`; the run-specs the package's tests drive
  live in the repo's `tests/runspecs/` (granite, gemma-4-31B, gemma-4-26B-A4B, Devstral-2-123B —
  dense/tied, mixed-attention, MoE, and untied+fp8 respectively).
- `samples/granite4-8b-walkthrough.md` — a full worked walkthrough (granite-4.1-8B on trn2):
  architecture derivation + enablement, oracle validation of the engine, and the sweep/select
  step. **If a user asks for a planning report on a model, follow this as the template.**
