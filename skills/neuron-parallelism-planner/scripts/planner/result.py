"""Build compact planner artifacts from already-priced candidate rows.

The search and cost engines own feasibility, latency, memory, and collective
pricing. This module keeps the runnable Pareto frontier, applies the SLA,
deduplicates launch configurations, builds a fixed-configuration batch ladder,
and reshapes the engine's component and collective records for profiling.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
from typing import Optional, Sequence

from planner.component_plan import (
    compare_component_aware,
    evaluate_candidate_at_batch,
    max_fitting_system_batch,
    minimum_full_system_batch,
    runtime_warnings,
    system_batch_ladder,
    warning_free_alternative,
)
from planner.build import ep_default_enabled
from planner.expert_dispatch import routing_limitation
from planner.plan import dominates, usable_hbm
from planner.vllm_memory import sequence_buckets
from planner.routes import attention_group, ffn_groups


RESULT_SCHEMA_VERSION = "4.0"
EXECUTION_SCHEMA_VERSION = "4.0"
# serving 'disaggregated' adds the prefill-server block ``prefill`` and
# ``prefill_execution_plans`` to the decode-server result.
DISAGGREGATED_SCHEMA_VERSION = "4.1"


def _current_vllm_neuron_bundle(bundle):
    """Exclude selective DCP, which is not a current launch-time control."""
    return replace(
        bundle,
        arch=replace(bundle.arch, selective_attention_dcp=False),
        raw={**bundle.raw, "selective_attention_dcp": False},
    )


def _di_search(
    bundle,
    contexts: Sequence[int],
    requested_batches: Optional[Sequence[int]],
    prefill_itps_floor: Optional[float],
    decode_itl_ceiling_ms: Optional[float],
) -> dict:
    """Run every context on its HBM-derived system-batch ladder."""
    merged = None
    for context in contexts:
        batches = set(system_batch_ladder(
            max_fitting_system_batch(bundle, context),
            minimum_full_system_batch(bundle),
        ))
        batches.update(requested_batches or ())
        if not batches:
            batches.add(minimum_full_system_batch(bundle))
        comparison = compare_component_aware(
            bundle,
            contexts=(context,),
            system_batches=tuple(sorted(batches)),
            prefill_itps_floor=prefill_itps_floor,
            decode_itl_ceiling_ms=decode_itl_ceiling_ms,
        )
        if merged is None:
            merged = {
                **comparison,
                "contexts": {},
                "requested_system_batches": list(
                    requested_batches or ()),
            }
        merged["contexts"].update(comparison["contexts"])
    return merged or {"contexts": {}}


def _di_candidate_rows(context_payload: dict) -> list[dict]:
    rows = []
    for point in context_payload["system_batches"].values():
        rows.extend(point.get("candidate_rows") or ())
    return rows


def _component_layer_count(bundle, component: str, variant: str) -> int:
    if component == "attention":
        return attention_group(bundle.arch, variant).count
    if component == "ffn":
        return sum(group.count for group in ffn_groups(bundle.arch, variant))
    return 1


def _compact_route(bundle, route: dict) -> dict:
    component = route["component"]
    variant = route.get("component_variant") or ""
    out = {
        "component_id": route["component_id"],
        "layer_count": _component_layer_count(
            bundle, component, variant),
        "component_dp_size": route["component_dp_size"],
    }
    if component == "attention":
        out["dcp_size"] = route["context_degree"]
        out["attention_route"] = (
            "standard_tensor_parallel"
            if route["context_degree"] == 1
            else "q_gather_lse_merge"
        )
        algorithm = route.get("attention_dp_algorithm")
        if algorithm and algorithm != "none":
            out["attention_dp_route"] = {
                "attention_dp_q_only_a2a": "q_only_redistribution",
                "attention_dp_qkv_a2a": "qkv_redistribution",
            }.get(algorithm, algorithm)
    return out


def _compact_launch(row: dict) -> dict:
    framework = row.get("decode_framework_parallelism") or {}
    neuron = framework.get("neuron_config") or {}
    neuron_config = {
        name: value
        for name, value in (
            ("attention_dp_size", neuron.get("attention_dp_size", 1)),
            ("mlp_dp_size", neuron.get("mlp_dp_size", 1)),
        )
        if value > 1
    }
    dcp_size = framework.get(
        "decode_context_parallel_size",
        row.get("global_CP") or 1,
    )
    launch = {
        "tensor_parallel_size": framework.get(
            "tensor_parallel_size", row["TP"]),
        "data_parallel_size": framework.get(
            "data_parallel_size", row["DP"]),
        "instance_count": row["instance_count"],
        "request_replicas_per_instance": row[
            "request_replicas_per_instance"],
        "request_replicas_per_node": row["replica_count"],
        "expert_parallel_enabled": row.get(
            "expert_parallel_enabled", False),
        "expert_parallel_size": row.get(
            "expert_parallel_size", 1),
        "expert_tensor_parallel_size": row.get(
            "expert_tensor_parallel_size",
            framework.get("tensor_parallel_size", row["TP"]),
        ),
        "decode_context_parallel_size": dcp_size,
        "neuron_config": neuron_config,
    }
    if dcp_size > 1:
        admission = row.get("decode_memory_admission") or {}
        runtime = {"speculative_decoding": False}
        if admission.get("block_size") is not None:
            runtime["cp_kv_cache_interleave_size"] = admission[
                "block_size"]
        launch["required_runtime_settings"] = runtime
    if launch["expert_parallel_enabled"]:
        launch["cli_flags"] = ["--enable-expert-parallel"]
        backend = neuron.get("all2all_backend")
        if backend:
            launch["neuron_config"]["all2all_backend"] = backend
    dispatch = framework.get("moe_dispatch")
    if dispatch:
        launch["moe_dispatch"] = {key: dispatch[key] for key in ("expert_route", "realization")}
    if not row.get("launchable", True):
        # only when no launchable row exists (the selection's soft ordering)
        launch["launchable"] = False
        launch["launch_blockers"] = list(row.get("launch_blockers") or ())
    return launch


def _stable_id(prefix: str, value: dict) -> str:
    digest = hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()[:12]
    return f"{prefix}-{digest}"


def _configuration(bundle, row: dict) -> dict:
    payload = {
        "plan_type": row["mode"],
        "launch": _compact_launch(row),
        "component_routes": [
            _compact_route(bundle, route)
            for route in row.get("decode_routes") or ()
        ],
    }
    payload["configuration_id"] = _stable_id("cfg", payload)
    return payload


def _row_metrics(row: dict, serving: str, context: int) -> dict:
    metrics = {
        "decode_itl_ms": row["decode_step_ms"],
        "server_throughput_tps": row["system_throughput_tps"],
        "communication_ms": row["decode_comm_ms"],
        "binding": row["decode_binding"],
    }
    if serving == "colocated":
        ttft = row["prefill_ttft_ms"]
        metrics.update({
            "prefill_ttft_ms": ttft,
            "prefill_input_throughput_tps": (
                context * 1e3 / ttft if ttft > 0 else 0.0
            ),
        })
    return metrics


def _sla_verdict(metrics: dict, constraints: Sequence[dict]) -> dict:
    results = _constraint_results(metrics, constraints)
    return {
        "meets_sla": all(item["met"] for item in results),
        "constraint_results": results,
    }


def _constraint_results(
    metrics: dict,
    constraints: Sequence[dict],
) -> list[dict]:
    results = []
    for constraint in constraints:
        metric = constraint["metric"]
        actual = metrics[metric]
        target = constraint["value"]
        operator = constraint["operator"]
        if operator == "lte":
            met = actual <= target
        elif operator == "gte":
            met = actual >= target
        else:
            raise ValueError(f"unsupported SLA operator {operator!r}")
        results.append({
            "metric": metric,
            "actual": actual,
            "operator": operator,
            "target": target,
            "met": met,
        })
    return results


def _memory_feasible(row: dict, serving: str) -> bool:
    key = "colocated_hbm_ok" if serving == "colocated" else "hbm_ok"
    return bool(row.get(key, row.get("hbm_ok", False)))


def _dominates(candidate: dict, other: dict, serving: str) -> bool:
    minimize = ("decode_step_ms",)
    if serving == "colocated":
        minimize += ("prefill_ttft_ms",)
    return dominates(
        candidate, other, ("system_throughput_tps",), minimize)


def _pareto_rows(rows: Sequence[dict], serving: str) -> list[dict]:
    feasible = [
        row for row in rows if _memory_feasible(row, serving)
    ]
    launchable = [row for row in feasible if row.get("launchable", True)]
    feasible = launchable or feasible
    frontier = [
        row
        for row in feasible
        if not any(
            _dominates(other, row, serving)
            for other in feasible
            if other is not row
        )
    ]
    return sorted(
        frontier,
        key=lambda row: (
            row["decode_step_ms"],
            -row["system_throughput_tps"],
            row.get("prefill_ttft_ms", 0.0),
            row["peak_hbm_gb"],
        ),
    )


def _candidate_id(
    configuration_id: str,
    context: int,
    row: dict,
) -> str:
    return _stable_id("candidate", {
        "configuration_id": configuration_id,
        "context": context,
        "system_batch": row["system_batch"],
        "local_batch_min": row["min_local_batch"],
        "local_batch_max": row["max_local_batch"],
    })


_EXPERT_LOAD_KEYS = ("local_experts", "mean_pairs", "charged_pairs", "skew_factor", "active_local_experts",
                     "expert_weight_read_fraction", "expected_idle_partitions", "partition_duty")


def _expert_load_record(row: dict) -> Optional[dict]:
    """The routed load the candidate's expert ranks were priced at (``planner.cost.ExpertLoad``): the routing
    case (``routing``: ``uniform_mean``, ``worst``, ``skew:x`` or ``traffic:<histogram>``), the pool tokens the
    expert pool serves per layer, the charged partition's pairs, skew, active experts and weight read fraction,
    the expected idle partitions and the duty. None without expert parallelism."""
    dispatch = (row.get("decode_framework_parallelism") or {}).get("moe_dispatch") or {}
    load = dispatch.get("expert_load")
    if not load:
        return None
    out = {"routing": load["method"], "pool_tokens": load["tokens"]}
    out.update({key: load[key] for key in _EXPERT_LOAD_KEYS if key in load})
    return out


def _operating_point(
    row: dict,
    serving: str,
    context: int,
) -> dict:
    admission = row.get("decode_memory_admission") or {}
    expert_load = _expert_load_record(row)
    return {
        "system_batch": row["system_batch"],
        "runtime": {
            "active_request_replicas": row["active_replicas"],
            "local_batch_min": row["min_local_batch"],
            "local_batch_max": row["max_local_batch"],
            "recommended_max_num_seqs": row["max_local_batch"],
        },
        "metrics": _row_metrics(row, serving, context),
        "memory": {
            "peak_hbm_gb_per_rank": row["peak_hbm_gb"],
            "hbm_budget_gb_per_rank": row["hbm_budget_gb"],
            "max_fitting_local_batch": admission.get(
                "max_batch_size"),
            "capacity_source": admission.get("capacity_source"),
            "memory_budget_policy": admission.get("memory_budget_policy"),
            "kv_budget_gb_per_rank": (
                admission["available_kv_bytes"] / 1e9
                if admission.get("available_kv_bytes") is not None else None),
            "kv_budget_binding": admission.get("kv_budget_binding"),
            # parameters only; vLLM Neuron's "model weights" log line adds buffers
            "model_weight_gib_per_rank": (
                admission["model_weight_bytes_per_rank"] / 1024**3
                if admission.get("model_weight_bytes_per_rank") is not None else None),
        },
        **({"expert_load": expert_load} if expert_load else {}),
    }


def _public_collective(row: dict) -> dict:
    count = max(int(row.get("count", 1)), 1)
    out = {
        "component_id": row["component_id"],
        "operation_type": row["operation_type"],
        "physical_collective": row.get(
            "physical_collective", row["operation_type"]),
        "group_size": row["group_size"],
        "message_bytes": row["message_bytes"],
        "wire_bytes_per_rank": row.get("wire_bytes_per_rank"),
        "count": count,
        "latency_ms_per_call": row["time_ms"] / count,
        "total_latency_ms": row["time_ms"],
    }
    for key in (
        "implementation_path",
        "local_postprocess",
        "layout_route",
        "source_dp_size",
        "target_dp_size",
        "base_group_size",
        # the rank-group placement the collective was priced on
        "process_group",
        "group_rank_stride",
        "concurrent_groups",
        "span",
        "cost_model",
        "provisional",
        # vLLM Neuron's warning for a group shape the trn2 sweep measured as refused (it launches)
        "runtime_warning",
        # the expert dispatch's records (planner.expert_dispatch)
        "expert_route",
        "realization",
        "restore_consumer",
    ):
        if row.get(key) is not None:
            out[key] = row[key]
    return out


def build_execution_plan(
    row: dict,
    configuration_id: str,
    context: int,
) -> tuple[str, dict]:
    """Reshape the cell's canonical component and collective records."""
    collective_rows = [
        _public_collective(item)
        for item in row.get("decode_collectives") or ()
    ]
    operations_by_component = {}
    for item in collective_rows:
        operations_by_component.setdefault(
            item["component_id"], []).append(item["operation_type"])

    component_rows = []
    for component_id, record in row["decode_components"].items():
        count = max(int(record.get("layers", 1)), 1)
        component_rows.append({
            "component_id": component_id,
            "count": count,
            "latency_ms_per_call": record["time_ms"] / count,
            "total_latency_ms": record["time_ms"],
            "hbm_ms": record["load_ms"],
            "te_ms": record["flop_ms"],
            "binding": record["bound"],
            "weight_bytes": record["weight_bytes"],
            "kv_bytes": record["kv_bytes"],
            "activation_bytes": record[
                "component_activation_hbm_bytes"],
            "flops": record["flops"],
            "collective_operations": operations_by_component.get(
                component_id, []),
        })

    component_ms = sum(
        item["total_latency_ms"] for item in component_rows)
    collective_ms = sum(
        item["total_latency_ms"] for item in collective_rows)
    reconstructed = component_ms + collective_ms
    result_ms = row["decode_step_ms"]
    error = abs(reconstructed - result_ms)
    tolerance = max(1e-6, result_ms * 1e-9)
    execution_id = _stable_id("exec", {
        "configuration_id": configuration_id,
        "context": context,
        "system_batch": row["system_batch"],
        "local_batch": row["max_local_batch"],
    })
    return execution_id, {
        "execution_id": execution_id,
        "configuration_id": configuration_id,
        "plan_type": row["mode"],
        "context_tokens": context,
        "system_batch": row["system_batch"],
        "critical_replica": {
            "local_batch": row["max_local_batch"],
            "active_request_replicas": row["active_replicas"],
        },
        "component_breakdown": component_rows,
        "collective_breakdown": collective_rows,
        "totals": {
            "component_ms": component_ms,
            "collective_ms": collective_ms,
            "reconstructed_decode_itl_ms": reconstructed,
            "result_decode_itl_ms": result_ms,
        },
        "reconciliation": {
            "matches_result": error <= tolerance,
            "absolute_error_ms": error,
            "tolerance_ms": tolerance,
        },
    }


def _bucket_rungs(top: int) -> list[int]:
    """Per-replica rungs: the top batch plus every power of two below it.

    These are exactly the decode graphs vLLM Neuron compiles for a server launched with
    ``max_num_seqs=top`` (``vllm_memory.sequence_buckets``): driving that one server at any rung's
    concurrency runs an already-compiled graph with no padding rows and no recompile.
    """
    return sorted(set(sequence_buckets(max(int(top), 1))), reverse=True)


def _branch_batches(row: dict) -> list[int]:
    """System batches of the fixed-configuration ladder, highest first."""
    replicas = row["replica_count"]
    batches = {local_batch * replicas for local_batch in _bucket_rungs(row["max_local_batch"])}
    batches.add(row["system_batch"])
    return sorted(
        (
            batch
            for batch in batches
            if replicas <= batch <= row["system_batch"]
        ),
        reverse=True,
    )


def _ladder_entry(
    row: dict,
    serving: str,
    context: int,
    constraints: Sequence[dict],
    fallback_order: int,
    selected: bool,
    server_max_num_seqs: Optional[int] = None,
) -> dict:
    metrics = _row_metrics(row, serving, context)
    server_max_num_seqs = server_max_num_seqs or row["max_local_batch"]
    out = {
        "fallback_order": fallback_order,
        **_sla_verdict(metrics, constraints),
        "system_batch": row["system_batch"],
        "local_batch_min": row["min_local_batch"],
        "local_batch_max": row["max_local_batch"],
        "recommended_max_num_seqs": row["max_local_batch"],
        # Every rung runs on ONE server per replica launched with the top rung's max_num_seqs:
        # its compiled decode buckets include each rung exactly, so a rung is reached by
        # client concurrency alone (no recompile, no padding rows).
        "launch": {
            "server_max_num_seqs": server_max_num_seqs,
            "num_seqs_buckets": sequence_buckets(server_max_num_seqs),
            "client_concurrency_per_replica": row["max_local_batch"],
        },
        "expected_decode_itl_ms": metrics["decode_itl_ms"],
        "expected_server_throughput_tps": metrics[
            "server_throughput_tps"],
        "estimated_peak_hbm_gb_per_rank": row["peak_hbm_gb"],
    }
    if serving == "colocated":
        out["expected_prefill_ttft_ms"] = metrics["prefill_ttft_ms"]
    if selected:
        out["selected"] = True
    return out


def _selection_key(candidate_and_row: tuple[dict, dict]) -> tuple:
    """Rank on the exact metrics; only an exact tie goes to expert parallelism on, then fewer
    cores (``selection_cores``: a colocated row's instance world, a DI row's cores per request
    replica), lower peak HBM, then the larger expert degree (cost-identical expert degrees of
    one mesh)."""
    candidate, row = candidate_and_row
    metrics = candidate["operating_point"]["metrics"]
    ep_size = row.get("expert_parallel_size", 1) if row.get(
        "expert_parallel_enabled") else 0
    return (
        metrics["server_throughput_tps"],
        -metrics["decode_itl_ms"],
        -metrics.get("prefill_ttft_ms", 0.0),
        bool(ep_size),
        -row.get("selection_cores", row.get("cores_per_replica", row["TP"])),
        -row["peak_hbm_gb"],
        ep_size,
    )


def _whole_expert_pairs(pairs: Sequence[tuple[dict, dict]]) -> list:
    """Per mesh (TP, CP, DP) only the pairs at the largest expert degree present, the whole-expert degree
    (``plan.whole_expert_rows`` for the artifact path: hardware prefers whole experts and the roofline cannot
    price the slice penalty); pairs without expert parallelism pass through. Every degree stays in the
    Pareto candidates."""
    def degree(row):
        if row.get("expert_parallel_enabled"):
            return int(row.get("expert_parallel_size") or 0)
        return int(row.get("ep_degree") or 0)

    def mesh(row):
        return (row["TP"], row.get("CP", 1), row["DP"])

    top: dict = {}
    for _, row in pairs:
        top[mesh(row)] = max(top.get(mesh(row), 0), degree(row))
    return [pair for pair in pairs if degree(pair[1]) in (0, top[mesh(pair[1])])]


def _best_sla_pair(pairs: Sequence[tuple[dict, dict]]) -> Optional[tuple[dict, dict]]:
    """The selection rule, shared by the pick and its warning-free alternative: among the (candidate, row)
    pairs that meet every constraint (decode ITL, the prefill metric, the throughput floor), choosing for each
    mesh from its whole-expert degree (``_whole_expert_pairs``), the best by ``_selection_key``; None when none
    meets the SLA."""
    matching = _whole_expert_pairs([pair for pair in pairs if pair[0]["meets_sla"]])
    return max(matching, key=_selection_key) if matching else None


def _sla_pairs(rows: Sequence[dict], serving: str, context: int, constraints: Sequence[dict]) -> list:
    """(candidate-like, row) pairs for ``rows`` with the SLA verdict of their metrics, for ``_best_sla_pair``."""
    out = []
    for row in rows:
        metrics = _row_metrics(row, serving, context)
        out.append(({"operating_point": {"metrics": metrics}, **_sla_verdict(metrics, constraints)}, row))
    return out


def _context_result(
    bundle,
    context: int,
    candidate_rows: Sequence[dict],
    selection_criteria: dict,
    serving: str,
    execution_plans: dict,
    configuration_registry: dict,
) -> dict:
    frontier = _pareto_rows(candidate_rows, serving)
    if not frontier:
        return {
            "selection_status": "no_runnable_configuration",
            "selected_candidate_id": None,
            "pareto_candidates": [],
            "branch_ladder": [],
        }

    constraints = selection_criteria["constraints"]
    candidates_and_rows = []
    for row in frontier:
        configuration = _configuration(bundle, row)
        configuration_id = configuration["configuration_id"]
        configuration_registry[configuration_id] = configuration
        candidate_id = _candidate_id(
            configuration_id, context, row)
        execution_id, execution_plan = build_execution_plan(
            row, configuration_id, context)
        execution_plan["candidate_id"] = candidate_id
        execution_plans[execution_id] = execution_plan

        operating_point = _operating_point(
            row, serving, context)
        operating_point["execution_id"] = execution_id
        candidate = {
            "candidate_id": candidate_id,
            "configuration_id": configuration_id,
            "operating_point": operating_point,
            **_sla_verdict(operating_point["metrics"], constraints),
        }
        candidates_and_rows.append((candidate, row))

    selected_pair = _best_sla_pair(candidates_and_rows)
    ladder = []
    if selected_pair is not None:
        selected_row = selected_pair[1]
        server_max_num_seqs = selected_row["max_local_batch"]
        for batch in _branch_batches(selected_row):
            rung = evaluate_candidate_at_batch(
                bundle, selected_row, context, batch)
            if rung is None:
                continue
            ladder.append(_ladder_entry(
                rung,
                serving,
                context,
                constraints,
                fallback_order=len(ladder) + 1,
                selected=batch == selected_row["system_batch"],
                server_max_num_seqs=server_max_num_seqs,
            ))

    selected_row = selected_pair[1] if selected_pair is not None else None
    # the warning-free alternative passes the same SLA and the same selection key as the pick: the best
    # warning-free, memory-feasible candidate row meeting every constraint (None when none does)
    clean_rows = [row for row in candidate_rows
                  if _memory_feasible(row, serving) and not runtime_warnings(row)]
    best_clean = _best_sla_pair(_sla_pairs(clean_rows, serving, context, constraints))
    alternative = warning_free_alternative(
        selected_row, [best_clean[1]] if best_clean is not None else [])
    return {
        "selection_status": (
            "meets_sla"
            if selected_pair is not None
            else "no_candidate_meets_sla"
        ),
        "selected_candidate_id": (
            selected_pair[0]["candidate_id"]
            if selected_pair is not None
            else None
        ),
        # vLLM Neuron's refused-shape warnings on the selection's collectives, and the best
        # warning-free candidate on one line when there are any (a reader sees both)
        "selected_runtime_warnings": runtime_warnings(selected_row),
        "best_warning_free_alternative": (
            alternative["line"] if alternative is not None else None
        ),
        "pareto_candidates": [
            candidate for candidate, _row in candidates_and_rows
        ],
        "branch_ladder": ladder,
    }


def _base_result(bundle, serving: str, criteria: dict) -> dict:
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "artifact_type": "neuron_parallelism_planner_result",
        "model": bundle.raw.get("model"),
        "inputs": bundle.raw.get("_inputs"),
        "model_summary": {
            "num_layers": bundle.arch.num_layers,
            "hidden_size": bundle.arch.hidden_size,
            "max_context": bundle.arch.max_context,
        },
        "precision": {
            **bundle.raw.get("_precision", {}),
            "kv_cache_dtype_bytes": (
                bundle.arch.kv_dtype_bytes
                if bundle.arch.kv_dtype_bytes is not None
                else bundle.arch.dtype_bytes
            ),
        },
        "hardware": {
            "name": bundle.raw.get("hardware_name", "hw"),
            "logical_cores_per_node": bundle.hw.cores_per_node,
            "lnc": bundle.hw.lnc,
            "hbm_gib_per_logical_core": (
                bundle.hw.hbm_capacity_bytes_per_core / 1024**3
            ),
        },
        "serving": serving,
        "selection_criteria": criteria,
        "execution_breakdown_file": "execution_breakdown.json",
        "configurations": [],
        "contexts": {},
    }


def _execution_document(
    bundle,
    result: dict,
    execution_plans: dict,
) -> dict:
    contexts = {}
    for context, payload in result["contexts"].items():
        contexts[context] = {
            "selected_candidate_id": payload[
                "selected_candidate_id"],
            "candidate_execution_ids": {
                candidate["candidate_id"]: candidate[
                    "operating_point"]["execution_id"]
                for candidate in payload["pareto_candidates"]
            },
        }
    return {
        "schema_version": EXECUTION_SCHEMA_VERSION,
        "artifact_type": "neuron_parallelism_execution_breakdown",
        "source_result": "result.json",
        "model": bundle.raw.get("model"),
        "serving": result["serving"],
        "contexts": contexts,
        "execution_plans": execution_plans,
    }


def _assemble(
    bundle,
    serving: str,
    criteria: dict,
    context_rows: Sequence[tuple],
) -> tuple[dict, dict]:
    """Build result.json and execution_breakdown.json from per-context rows.

    ``context_rows`` holds ``(context, candidate_rows)`` pairs in output order.
    """
    result = _base_result(bundle, serving, criteria)
    # the expert-routing assumption every candidate was priced under (run-spec ``expert_traffic``)
    routing = routing_limitation(bundle.moe, ep_default_enabled(bundle.arch))
    if routing:
        result["expert_routing"] = routing
    execution_plans = {}
    configurations = {}
    for context, rows in context_rows:
        result["contexts"][str(context)] = _context_result(
            bundle,
            int(context),
            rows,
            criteria,
            serving,
            execution_plans,
            configurations,
        )
    result["configurations"] = [
        configurations[key] for key in sorted(configurations)
    ]
    return result, _execution_document(bundle, result, execution_plans)


def _criteria(
    *,
    decode_itl_ceiling_ms: float,
    server_throughput_tps_floor: Optional[float],
    prefill_metric: Optional[dict] = None,
) -> dict:
    constraints = [{
        "metric": "decode_itl_ms",
        "operator": "lte",
        "value": decode_itl_ceiling_ms,
    }]
    if prefill_metric is not None:
        constraints.append(prefill_metric)
    if server_throughput_tps_floor is not None:
        constraints.append({
            "metric": "server_throughput_tps",
            "operator": "gte",
            "value": server_throughput_tps_floor,
        })
    return {
        "optimize": {
            "metric": "server_throughput_tps",
            "direction": "maximize",
        },
        "constraints": constraints,
    }


def build_di_result(
    bundle,
    contexts: Sequence[int],
    system_batches: Optional[Sequence[int]] = None,
    prefill_itps_floor: Optional[float] = None,
    decode_itl_ceiling_ms: Optional[float] = None,
    server_throughput_tps_floor: Optional[float] = None,
) -> tuple[dict, dict]:
    """Build the current-stack DI Pareto recommendation."""
    if decode_itl_ceiling_ms is None:
        decode_itl_ceiling_ms = bundle.decode_itl_ceiling_ms
    if server_throughput_tps_floor is None:
        server_throughput_tps_floor = bundle.server_throughput_tps_floor
    runnable_bundle = _current_vllm_neuron_bundle(bundle)
    raw = _di_search(
        runnable_bundle,
        contexts,
        system_batches,
        prefill_itps_floor,
        decode_itl_ceiling_ms,
    )
    criteria = _criteria(
        decode_itl_ceiling_ms=decode_itl_ceiling_ms,
        server_throughput_tps_floor=server_throughput_tps_floor,
    )
    result, execution_breakdown = _assemble(
        runnable_bundle,
        "disaggregated",
        criteria,
        [
            (context, _di_candidate_rows(payload))
            for context, payload in raw["contexts"].items()
        ],
    )
    result["feasibility"] = raw.get("feasibility")
    return result, execution_breakdown


def build_disaggregated_result(
    bundle,
    contexts: Sequence[int],
    system_batches: Optional[Sequence[int]] = None,
    prefill_itps_floor: Optional[float] = None,
    decode_itl_ceiling_ms: Optional[float] = None,
    server_throughput_tps_floor: Optional[float] = None,
) -> tuple[dict, dict]:
    """Both DI roles: the decode server (``contexts``, the component-aware Pareto recommendation,
    unchanged) and the prefill server (``prefill``, ``planner.prefill_plan``), recommended
    independently. The KV connector and transfer between them are not planned.

    ``di_placement`` ``single_node`` (default) puts ONE prefill server and ONE decode server on one
    node, each spanning half its logical cores (``HW.server_cores``, ``HW.one_server_per_role``:
    TP x DP = half the node); ``separate_nodes`` gives each server role a whole node filled with
    as many vLLM servers as fit."""
    from planner.plan import ttft_ceiling_ms
    from planner.prefill_plan import build_prefill_section

    node_cores = bundle.hw.cores_per_node
    share = node_cores // 2 if bundle.di_placement == "single_node" else node_cores
    single = bundle.di_placement == "single_node"
    if single:
        bundle = replace(bundle, hw=replace(bundle.hw, server_cores=share,
                                            one_server_per_role=True))
    placement = {
        "mode": bundle.di_placement,
        "node_cores": node_cores,
        "prefill_server_cores": share,
        "decode_server_cores": share,
        "servers_per_role": 1 if single else "as many as fit",
        "throughput_scope": (
            "one server per role on half the node" if single else "each server role's whole node"),
    }

    result, execution_breakdown = build_di_result(
        bundle,
        contexts=contexts,
        system_batches=system_batches,
        prefill_itps_floor=prefill_itps_floor,
        decode_itl_ceiling_ms=decode_itl_ceiling_ms,
        server_throughput_tps_floor=server_throughput_tps_floor,
    )
    itps = bundle.prefill_itps_floor if prefill_itps_floor is None else prefill_itps_floor

    def ceiling(context: int) -> float:
        if bundle.prefill_ttft_ceiling_ms is not None:
            return bundle.prefill_ttft_ceiling_ms
        return ttft_ceiling_ms(context, itps)

    prefill, prefill_plans = build_prefill_section(bundle, contexts, ceiling)
    prefill["selection_criteria"]["prefill_sla"] = (
        {"prefill_ttft_ceiling_ms": bundle.prefill_ttft_ceiling_ms}
        if bundle.prefill_ttft_ceiling_ms is not None
        else {"prefill_itps_floor": itps, "ttft_ceiling_ms": "context / prefill_itps_floor"})
    result["placement"] = placement
    result["prefill"] = prefill
    result["decode"] = {
        "role": "decode_server",
        "kv_role": "kv_consumer",
        "recommendation": "contexts",
    }
    result["schema_version"] = DISAGGREGATED_SCHEMA_VERSION
    execution_breakdown["schema_version"] = DISAGGREGATED_SCHEMA_VERSION
    execution_breakdown["prefill_execution_plans"] = prefill_plans
    return result, execution_breakdown


def _colocated_candidate_rows(
    bundle,
    colocated_plan: dict,
    context: int,
) -> list[dict]:
    """Normalize the full cells already present in ``decode_bs_grid``."""
    rows = []
    hbm_budget_gb = usable_hbm(bundle.hw) / 1e9
    for cell_row in colocated_plan["decode_bs_grid"][context]:
        instances = (
            bundle.hw.cores_per_node // cell_row["cores"])
        # every vLLM DP engine owns its own requests, with or without EP
        lanes = cell_row["DP"]
        replicas = instances * lanes
        local_batch = cell_row["bs"]
        admission = cell_row["memory_admission"]
        itl_ceiling = cell_row["itl_ceiling_ms"]
        rows.append({
            "mode": "global",
            # the keys the warning-free alternative and its picker read on every candidate row
            "base_cell_id": (f"tp{cell_row['TP']}-dp{cell_row['DP']}-world{cell_row['cores']}"
                             f"-instances{instances}"),
            "cores_per_replica": cell_row["TP"],
            "itl_ok": itl_ceiling is None or cell_row["step_ms"] <= itl_ceiling,
            "hbm_ok": True,
            "TP": cell_row["TP"],
            "DP": cell_row["DP"],
            "global_CP": cell_row["CP"],
            "expert_parallel_enabled": cell_row[
                "expert_parallel_enabled"],
            "expert_parallel_size": cell_row[
                "expert_parallel_size"],
            "expert_tensor_parallel_size": cell_row[
                "expert_tensor_parallel_size"],
            "instance_count": instances,
            "request_replicas_per_instance": lanes,
            "replica_count": replicas,
            "active_replicas": replicas,
            "system_batch": local_batch * replicas,
            "min_local_batch": local_batch,
            "max_local_batch": local_batch,
            "decode_step_ms": cell_row["step_ms"],
            "system_throughput_tps": cell_row["tput_per_node"],
            "prefill_ttft_ms": cell_row["prefill_ttft_ms"],
            "ttft_ceiling_ms": cell_row["ttft_ceiling_ms"],
            "itl_ceiling_ms": cell_row["itl_ceiling_ms"],
            "colocated_hbm_ok": True,
            "peak_hbm_gb": cell_row["peak_hbm_gb"],
            "hbm_budget_gb": hbm_budget_gb,
            "decode_memory_admission": admission,
            "decode_comm_ms": cell_row["comm_ms"],
            "decode_collectives": cell_row["collectives"],
            "decode_framework_parallelism": cell_row[
                "framework_parallelism"],
            "decode_binding": cell_row["binding"],
            "decode_routes": [],
            "decode_components": cell_row["by_type"],
            "selection_cores": cell_row["cores"],
            "launchable": cell_row.get("launchable", True),
            "launch_blockers": cell_row.get("launch_blockers", []),
        })
    return rows


def build_colocated_result(
    bundle,
    colocated_plan: dict,
) -> tuple[dict, dict]:
    """Build the colocated global-sharding Pareto recommendation."""
    if colocated_plan["prefill_ttft_ceiling_ms"] is not None:
        prefill_metric = {
            "metric": "prefill_ttft_ms",
            "operator": "lte",
            "value": colocated_plan[
                "prefill_ttft_ceiling_ms"],
        }
    else:
        prefill_metric = {
            "metric": "prefill_input_throughput_tps",
            "operator": "gte",
            "value": colocated_plan["prefill_itps_floor"],
        }
    criteria = _criteria(
        decode_itl_ceiling_ms=colocated_plan[
            "decode_itl_ceiling_ms"],
        server_throughput_tps_floor=colocated_plan.get(
            "server_throughput_tps_floor"),
        prefill_metric=prefill_metric,
    )
    result, execution_breakdown = _assemble(
        bundle,
        "colocated",
        criteria,
        [
            (context, _colocated_candidate_rows(
                bundle, colocated_plan, context))
            for context in colocated_plan["buckets"]
        ],
    )
    # The contexts every candidate was planned and selected at: the run-spec's "contexts"
    # when it sets them, else the planner's own select_buckets choice.
    result["selection_criteria"]["contexts"] = list(colocated_plan["buckets"])
    result["selection_criteria"]["context_source"] = colocated_plan.get(
        "context_source", "select_buckets")
    result["feasibility"] = {
        "runtime_constraints": colocated_plan.get("runtime_constraints"),
        "excluded_meshes": colocated_plan.get("excluded_meshes", []),
        "excluded_tp_degrees": colocated_plan.get("excluded_tp_degrees", []),
    }
    return result, execution_breakdown
