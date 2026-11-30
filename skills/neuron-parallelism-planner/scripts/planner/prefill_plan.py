"""DI prefill-server planning: the ``kv_producer`` role of ``serving='disaggregated'``.

The prefill server runs prefill only. Its vLLM Neuron launch contract (private-vllm-neuron
neuron-staging 55744d99, the DI design doc and ``test_logits_di.py``) is:

* ``--kv-transfer-config`` with ``kv_role: "kv_producer"``. The one token it samples is
  discarded, and the decode server generates every output token.
* ``max_num_seqs 1`` and ``num_seqs_buckets [1]``: one prompt per engine per step. The
  scheduler keeps a finished prompt's KV blocks in a send lane until the NIXL handoff lands
  (``NeuronScheduler._pending_kv_send``), and that is what the KV pool has to hold.
* Data parallelism as independent replicas (dense and MoE alike; CI runs a TP8 x DP4
  prefill server). Expert parallelism across the DP engines is not implemented for a
  producer, so it carries a launch blocker (``planner.expert_dispatch.gates``). Expert
  parallelism inside one engine (DP 1) is launchable.
* Component DP is rejected on a producer (``platform.py _validate_component_dp_config``),
  so no component route is offered and every cell is a global mesh.
* DCP (``decode_context_parallel_size``, carved from TP) runs vLLM Neuron's DCP prefill:
  full-TP projections over all S tokens, KV cache sharded by token, a Q/LSE AllGather and
  an output ReduceScatter. It saves KV memory, not compute (``planner.shard.flop_divisor``).
  DCP needs ``cp_kv_cache_interleave_size == block_size``, and the prompt bucket must
  divide by ``DCP x block_size``. Upstream's
  rank-adding prefill context parallelism (``prefill_context_parallel_size``) is not
  implemented in vLLM Neuron, so it is never offered.

Selection is gate-then-rank: a launchable candidate whose memory admits one prompt and whose
TTFT is at most the ceiling is valid. Valid candidates are ranked by node input throughput
(prompt tokens/s from every replica that fits on one node), then fewer cores per replica,
lower TTFT and lower peak HBM. TTFT here is the prefill pass only. The KV transfer, the
decode server's first step and queueing are not included.
"""

from __future__ import annotations

import hashlib
import json
from typing import Iterable, List, Optional, Sequence

from planner.build import ModelBundle, cell, ep_default_enabled
from planner.plan import (
    _grid_candidates,
    one_server_meshes,
    cell_launch_blockers,
    dominates,
    kv_budget_meets_minimum,
    local_batch_admission,
    peak_hbm,
    server_cores,
    usable_hbm,
    whole_expert_rows,
)
from planner.shard import ShardConfig
from planner.vllm_memory import scheduler_settings


PREFILL_OPTIMIZE_METRIC = "node_input_throughput_tps"

# Model ports whose attention implements DCP at private-vllm-neuron neuron-staging 55744d99.
# Every other port launched with DCP > 1 has no DCP attention path. The planner does not
# know the port, so it states this rather than gating on it.
DCP_IMPLEMENTED_PORTS = ("llama3 (bf16, mx_fp8, static_fp8)",)


def _stable_id(prefix: str, value: dict) -> str:
    digest = hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()[:12]
    return f"{prefix}-{digest}"


def _fits_one_core(bundle: ModelBundle, cfg: ShardConfig) -> bool:
    weight_bytes = cell(bundle, cfg, 8192, 0, False)["per_device_weight_bytes"]
    return (
        peak_hbm(bundle, cfg, 8192, 0, False) <= usable_hbm(bundle.hw)
        and kv_budget_meets_minimum(bundle, weight_bytes)
    )


def prefill_grid(bundle: ModelBundle) -> List[ShardConfig]:
    """The prefill server's meshes: the planner grid plus, for a MoE model, the EP-off engine
    at DP 1 for every (TP, CP) the grid holds.

    The global grid keeps a MoE mesh's EP-off config only when no expert degree is valid
    (``plan._mesh_configs``). EP inside one engine is not required on a prefill server,
    though: the CI DI topology runs MoE prefill at TP8 x DP4 without EP, which is four
    independent EP-off replicas. Replica count comes from the instances that fit on the
    server's cores, so the DP 1 EP-off engine covers every EP-off DP. Under
    ``hw.one_server_per_role`` every mesh is widened to (or kept at) one server spanning the
    server's cores (``plan.one_server_meshes``)."""
    grid = list(_grid_candidates(bundle))
    if ep_default_enabled(bundle.arch):
        have = {(cfg.TP, cfg.CP, cfg.DP, cfg.ep_enabled) for cfg in grid}
        for TP, CP in sorted({(cfg.TP, cfg.CP) for cfg in grid}):
            if (TP, CP, 1, False) in have:
                continue
            off = ShardConfig(TP=TP, CP=CP, DP=1, ep_enabled=False)
            if _fits_one_core(bundle, off):
                grid.append(off)
    if getattr(bundle.hw, "one_server_per_role", False):
        grid = one_server_meshes(bundle, grid)
    return grid


def _dcp_bucket_blocker(bundle: ModelBundle, cfg: ShardConfig, seq_len: int) -> Optional[dict]:
    """vLLM Neuron's DCP ownership stride: the prompt bucket must divide by DCP x block_size
    (``bucket_utils`` / ``platform._validate_dcp_config``)."""
    if cfg.CP <= 1:
        return None
    block_size = scheduler_settings(bundle.raw, seq_len)["block_size"]
    stride = cfg.CP * block_size
    if seq_len % stride:
        return {"kind": "dcp_bucket", "value": seq_len,
                "required": f"a multiple of decode_context_parallel_size x block_size = {stride}"}
    return None


def prefill_rows(
    bundle: ModelBundle,
    grid: Iterable[ShardConfig],
    seq_len: int,
    ttft_ceiling_ms: float,
) -> list:
    """Every prefill mesh at bs=1 on a ``seq_len`` prompt, with its gates and node throughput."""
    cores_per_server = server_cores(bundle.hw)
    rows = []
    for cfg in grid:
        result = cell(bundle, cfg, seq_len, 1, True)
        admission = local_batch_admission(bundle, cfg, seq_len, 1, True)
        blockers = list(cell_launch_blockers(result))
        dcp_blocker = _dcp_bucket_blocker(bundle, cfg, seq_len)
        if dcp_blocker is not None:
            blockers.append(dcp_blocker)
        ttft = result["step_ms"]
        instances = cores_per_server // cfg.world if cfg.world else 0
        replicas = instances * cfg.DP
        replica_tps = seq_len * 1e3 / ttft if ttft > 0 else 0.0
        handoff = admission.get("max_admission_concurrency",
                                admission.get("max_kv_concurrency"))
        # an unbounded pool (no KV-cache groups) has no finite count; JSON cannot hold inf
        handoff = None if handoff is None or handoff == float("inf") else int(handoff)
        rows.append({
            "TP": cfg.TP, "CP": cfg.CP, "DP": cfg.DP, "cores": cfg.world,
            "expert_parallel_enabled": result["expert_parallel_enabled"],
            "expert_parallel_size": result["expert_parallel_size"],
            "expert_tensor_parallel_size": result["expert_tensor_parallel_size"],
            "ep_degree": result["ep_degree"],
            "ep_tp": result["ep_tp"],
            "bucket": seq_len,
            "regime": result["regime"],
            "instance_count": instances,
            "replica_count": replicas,
            "prefill_ttft_ms": ttft,
            "ttft_ceiling_ms": ttft_ceiling_ms,
            "ttft_ok": ttft <= ttft_ceiling_ms,
            "replica_input_tps": replica_tps,
            PREFILL_OPTIMIZE_METRIC: replica_tps * replicas,
            "comm_ms": result["comm_ms"],
            "comm_breakdown": result["comm_breakdown"],
            "binding": result["binding"],
            "peak_hbm_gb": peak_hbm(bundle, cfg, seq_len, 1, True) / 1e9,
            "hbm_budget_gb": usable_hbm(bundle.hw) / 1e9,
            "memory_admission": admission,
            "hbm_ok": bool(admission["admitted"] and admission["max_batch_size"] >= 1),
            "kv_handoff_capacity_requests": handoff,
            "launch_blockers": blockers,
            "launchable": not blockers,
            "framework_parallelism": result["framework_parallelism"],
            "by_type": result["by_type"],
        })
    return sorted(rows, key=lambda row: (row["cores"], row["TP"], row["CP"], row["DP"]))


def _rank_key(row: dict) -> tuple:
    return (
        row[PREFILL_OPTIMIZE_METRIC],
        -row["cores"],
        -row["prefill_ttft_ms"],
        -row["peak_hbm_gb"],
        bool(row.get("ep_degree")),
        row.get("ep_degree") or 0,
    )


def _frontier(rows: Sequence[dict]) -> list:
    """Node input throughput vs TTFT vs cores per replica, over the runnable rows. Per mesh only
    the whole-expert degree is surfaced (``plan.whole_expert_rows``); the EP-off engine stays."""
    rows = whole_expert_rows(list(rows))
    return [
        row for row in rows
        if not any(
            dominates(other, row, (PREFILL_OPTIMIZE_METRIC,), ("prefill_ttft_ms", "cores"))
            for other in rows if other is not row
        )
    ]


def select_prefill(rows: Sequence[dict]) -> dict:
    """Gate-then-rank selection for one context; never silently returns an SLA miss."""
    runnable = [row for row in rows if row["launchable"] and row["hbm_ok"]]
    if not runnable:
        return {"selection_status": "no_runnable_configuration", "selected": None,
                "closest": None, "frontier": []}
    valid = whole_expert_rows([row for row in runnable if row["ttft_ok"]])
    if valid:
        return {"selection_status": "meets_sla", "selected": max(valid, key=_rank_key),
                "closest": None, "frontier": _frontier(runnable)}
    closest = min(runnable, key=lambda row: (row["prefill_ttft_ms"], row["cores"]))
    return {"selection_status": "no_candidate_meets_sla", "selected": None,
            "closest": closest, "frontier": _frontier(runnable)}


def prefill_launch(bundle: ModelBundle, row: dict) -> dict:
    """The ``vllm serve`` settings of one prefill-server replica group."""
    settings = scheduler_settings(bundle.raw, row["bucket"])
    launch = {
        # the KV connector and its transfer settings are chosen with the decode pool (not planned)
        "kv_transfer_config": {"kv_role": "kv_producer"},
        "tensor_parallel_size": row["TP"],
        "data_parallel_size": row["DP"],
        "decode_context_parallel_size": row["CP"],
        "instance_count": row["instance_count"],
        "request_replicas_per_node": row["replica_count"],
        "expert_parallel_enabled": row["expert_parallel_enabled"],
        "expert_parallel_size": row["expert_parallel_size"],
        "expert_tensor_parallel_size": row["expert_tensor_parallel_size"],
        "max_model_len": row["bucket"],
        "max_num_seqs": 1,
        "max_num_batched_tokens": row["bucket"],
        "neuron_config": {
            "num_seqs_buckets": [1],
            "num_batched_tokens_buckets": [row["bucket"]],
        },
    }
    if row["CP"] > 1:
        launch["required_runtime_settings"] = {
            "block_size": settings["block_size"],
            "cp_kv_cache_interleave_size": settings["block_size"],
            "speculative_decoding": False,
        }
    if row["expert_parallel_enabled"]:
        launch["cli_flags"] = ["--enable-expert-parallel"]
    dispatch = (row.get("framework_parallelism") or {}).get("moe_dispatch")
    if dispatch:
        launch["moe_dispatch"] = {key: dispatch[key] for key in ("expert_route", "realization")
                                  if key in dispatch}
    if not row["launchable"]:
        launch["launchable"] = False
        launch["launch_blockers"] = list(row["launch_blockers"])
    return launch


def _metrics(row: dict) -> dict:
    return {
        "prefill_ttft_ms": row["prefill_ttft_ms"],
        "replica_input_throughput_tps": row["replica_input_tps"],
        PREFILL_OPTIMIZE_METRIC: row[PREFILL_OPTIMIZE_METRIC],
        "communication_ms": row["comm_ms"],
        "dcp_communication_ms": row["comm_breakdown"].get("cp_ms", 0.0),
        "expert_dispatch_ms": row["comm_breakdown"].get("ep_ms", 0.0),
        "binding": row["binding"],
    }


def _memory(row: dict) -> dict:
    admission = row["memory_admission"]
    return {
        "peak_hbm_gb_per_rank": row["peak_hbm_gb"],
        "hbm_budget_gb_per_rank": row["hbm_budget_gb"],
        "kv_budget_gb_per_rank": (
            admission["available_kv_bytes"] / 1e9
            if admission.get("available_kv_bytes") is not None else None),
        "kv_budget_binding": admission.get("kv_budget_binding"),
        "model_weight_gib_per_rank": (
            admission["model_weight_bytes_per_rank"] / 1024**3
            if admission.get("model_weight_bytes_per_rank") is not None else None),
        "capacity_source": admission.get("capacity_source"),
        # prompts whose KV the pool holds at once: the one in flight plus those awaiting handoff
        "kv_handoff_capacity_requests": row["kv_handoff_capacity_requests"],
    }


def _execution_plan(row: dict, candidate_id: str) -> dict:
    components = []
    for component_id, record in row["by_type"].items():
        count = max(int(record.get("layers", 1)), 1)
        components.append({
            "component_id": component_id,
            "count": count,
            "latency_ms_per_call": record["time_ms"] / count,
            "total_latency_ms": record["time_ms"],
            "hbm_ms": record["load_ms"],
            "te_ms": record["flop_ms"],
            "binding": record["bound"],
            "weight_bytes": record["weight_bytes"],
            "kv_bytes": record["kv_bytes"],
            "activation_bytes": record["component_activation_hbm_bytes"],
            "flops": record["flops"],
        })
    component_ms = sum(item["total_latency_ms"] for item in components)
    breakdown = row["comm_breakdown"]
    communication = {
        "tensor_parallel_ms": breakdown.get("tp_ms", 0.0),
        "dcp_ms": breakdown.get("cp_ms", 0.0),
        "expert_dispatch_ms": breakdown.get("ep_ms", 0.0),
        "total_ms": row["comm_ms"],
    }
    reconstructed = component_ms + row["comm_ms"]
    error = abs(reconstructed - row["prefill_ttft_ms"])
    tolerance = max(1e-6, row["prefill_ttft_ms"] * 1e-9)
    return {
        "candidate_id": candidate_id,
        "role": "prefill",
        "context_tokens": row["bucket"],
        "regime": row["regime"],
        "component_breakdown": components,
        "communication": communication,
        "totals": {
            "component_ms": component_ms,
            "communication_ms": row["comm_ms"],
            "reconstructed_prefill_ttft_ms": reconstructed,
            "result_prefill_ttft_ms": row["prefill_ttft_ms"],
        },
        "reconciliation": {
            "matches_result": error <= tolerance,
            "absolute_error_ms": error,
            "tolerance_ms": tolerance,
        },
    }


def _candidate(bundle: ModelBundle, row: dict, constraint: dict) -> dict:
    configuration = {"plan_type": "prefill_server", "launch": prefill_launch(bundle, row)}
    configuration["configuration_id"] = _stable_id("pcfg", configuration)
    candidate_id = _stable_id("prefill", {
        "configuration_id": configuration["configuration_id"], "context": row["bucket"]})
    metrics = _metrics(row)
    actual = metrics[constraint["metric"]]
    met = actual <= constraint["value"]
    return {
        "candidate_id": candidate_id,
        "configuration": configuration,
        "mesh": {"TP": row["TP"], "DP": row["DP"], "DCP": row["CP"],
                 "EP": row["expert_parallel_size"] if row["expert_parallel_enabled"] else 1},
        "metrics": metrics,
        "memory": _memory(row),
        "meets_sla": met,
        "constraint_results": [{**constraint, "actual": actual, "met": met}],
    }


def build_prefill_section(
    bundle: ModelBundle,
    contexts: Sequence[int],
    ttft_ceiling_for,
) -> tuple[dict, dict]:
    """The ``prefill`` block of a disaggregated ``result.json`` and its execution plans.

    ``ttft_ceiling_for(context) -> ms`` resolves the run's TTFT SLA per context."""
    grid = prefill_grid(bundle)
    plans = {}
    out_contexts = {}
    for context in contexts:
        ceiling = ttft_ceiling_for(context)
        constraint = {"metric": "prefill_ttft_ms", "operator": "lte", "value": ceiling}
        rows = prefill_rows(bundle, grid, context, ceiling)
        picked = select_prefill(rows)
        candidates = []
        by_row = {}
        for row in picked["frontier"]:
            candidate = _candidate(bundle, row, constraint)
            candidates.append(candidate)
            by_row[id(row)] = candidate
            plans[_stable_id("pexec", {"candidate_id": candidate["candidate_id"]})] = (
                _execution_plan(row, candidate["candidate_id"]))
        for chosen in (picked["selected"], picked["closest"]):
            if chosen is not None and id(chosen) not in by_row:
                candidate = _candidate(bundle, chosen, constraint)
                candidates.append(candidate)
                by_row[id(chosen)] = candidate
                plans[_stable_id("pexec", {"candidate_id": candidate["candidate_id"]})] = (
                    _execution_plan(chosen, candidate["candidate_id"]))
        candidates.sort(key=lambda item: (
            item["metrics"]["prefill_ttft_ms"], -item["metrics"][PREFILL_OPTIMIZE_METRIC]))
        selected = picked["selected"]
        closest = picked["closest"]
        out_contexts[str(context)] = {
            "selection_status": picked["selection_status"],
            "selected_candidate_id": by_row[id(selected)]["candidate_id"] if selected else None,
            # the lowest-TTFT runnable candidate when none meets the ceiling (not a pick)
            "closest_candidate_id": by_row[id(closest)]["candidate_id"] if closest else None,
            "ttft_ceiling_ms": ceiling,
            "evaluated_meshes": len(rows),
            "blocked_meshes": [
                {"TP": row["TP"], "DP": row["DP"], "DCP": row["CP"],
                 "EP": row["expert_parallel_size"] if row["expert_parallel_enabled"] else 1,
                 "launch_blockers": row["launch_blockers"]}
                for row in rows if not row["launchable"]
            ],
            "candidates": candidates,
        }
    section = {
        "role": "prefill_server",
        "kv_role": "kv_producer",
        "selection_criteria": {
            "optimize": {"metric": PREFILL_OPTIMIZE_METRIC, "direction": "maximize"},
            "constraints": [{"metric": "prefill_ttft_ms", "operator": "lte",
                             "value": "ttft_ceiling_ms (per context)"}],
            "tie_break": ["fewer cores per replica", "lower TTFT", "lower peak HBM"],
        },
        "contexts": out_contexts,
        "limitations": [
            "TTFT is the prefill pass alone: the KV transfer, the decode server's first "
            "step and queueing are not priced.",
            "One prompt per engine per step (max_num_seqs 1), unchunked: "
            "max_num_batched_tokens is set to the prompt bucket.",
            "The P:D replica ratio is not sized; the prefill and decode servers are "
            "recommended independently, each on one node.",
            "The KV connector, the prefill-to-decode KV layout compatibility and the KV "
            "transfer are not planned.",
            "Expert parallelism across the prefill server's DP engines carries a launch "
            "blocker (not implemented in vLLM Neuron); run-spec allow_prefill_wide_ep lifts it.",
            "DCP > 1 shards the prefill KV cache by token but not the compute, and adds a Q/LSE "
            "AllGather and an output ReduceScatter. Its attention path exists only in "
            + ", ".join(DCP_IMPLEMENTED_PORTS) + " at private-vllm-neuron neuron-staging 55744d99.",
            "Rank-adding prefill context parallelism (upstream prefill_context_parallel_size) "
            "is not implemented in vLLM Neuron and is not offered.",
        ],
    }
    return section, plans
