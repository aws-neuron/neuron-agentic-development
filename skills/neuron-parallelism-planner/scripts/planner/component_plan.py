"""Component-wise route sweep and corrected global comparison.

For each context and total system batch, this module:

* sweeps the common TP/DP mesh;
* sweeps every valid route for every component variant inside that base cell;
* retains the complete component candidate tables and their local frontiers;
* selects one route per component and composes an end-to-end candidate;
* compares the selected candidate with the corrected global plan.

The composed candidate must map to one vLLM Neuron configuration. In
particular, DCP and each semantic component-DP setting have one value for the
whole graph. Decode tensors move through the framework's gathered-batch state
machine; component boundaries are not assumed to have one fixed layout.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace
from typing import Dict, Iterable, List, Optional, Sequence

from entitlement_formulas import (
    collective_cost_model_summary,
)
from planner.build import ModelBundle, cell, ep_default_enabled
from planner.expert_dispatch import routing_limitation
from planner.shard import (
    component_dp_infeasibility,
    constraints_summary,
    dp_column_infeasibility,
    refuses_warned_component_dp,
)
from planner import plan as planner_plan
from planner.plan import (
    CP_CHOICES,
    DP_CHOICES,
    build_grid,
    whole_expert_rows,
    cell_launch_blockers,
    cell_launchable,
    dominates,
    local_batch_admission,
    max_feasible_bs,
    model_buffer_bytes_per_rank,
    peak_hbm,
    ttft_ceiling_ms,
    usable_hbm,
    uses_vllm_neuron_memory_policy,
)
from planner.routes import (
    ComponentRoute,
    attention_route_candidates,
    component_boundary_collectives,
    component_intrinsic_collectives,
    component_input_dp,
    component_route_candidates,
    priced_collectives,
    source_transition_collectives,
)
from planner.segments import _attn_type_label, _ffn_label
from planner.shard import ShardConfig
from planner.vllm_memory import (
    decode_scheduler_batch_cap,
    scheduler_settings,
)

def attention_variants(bundle: ModelBundle) -> tuple:
    """Return attention variants in architecture order, without duplicates."""
    out = []
    for group in bundle.arch.attn_groups:
        variant = _attn_type_label(group)
        if variant not in out:
            out.append(variant)
    return tuple(out)


def component_variants(bundle: ModelBundle) -> tuple:
    """Return stable ``(component, variant)`` keys in composition order."""
    out = [("attention", variant) for variant in attention_variants(bundle)]
    ffn = []
    for group in bundle.arch.attn_groups:
        if group.dense_inter(bundle.arch) <= 0 and group.num_experts(bundle.arch) <= 0:
            continue
        variant = _ffn_label(bundle.arch, group)
        if variant not in ffn:
            ffn.append(variant)
    out.extend(("ffn", variant) for variant in ffn)
    out.append(("lm_head", ""))
    return tuple(out)


def component_dp_choices_for(
    bundle: ModelBundle,
    phase: str,
    component: Optional[str] = None,
    common_tp: Optional[int] = None,
    apply_feasibility: bool = True,
) -> tuple:
    """Return component-DP degrees enabled for this framework/model port. Only an attention-DP
    degree whose column vLLM Neuron's parallel state refuses is dropped (degree 1 always stays);
    every other component's degrees stay and are priced with the warning. ``apply_feasibility``
    False returns the offered degrees for the report."""
    if phase != "decode" or bundle.serving != "disaggregated":
        return (1,)
    if component == "lm_head":
        return (1,)
    key_by_component = {
        "attention": "attention_dp_choices",
        "ffn": "mlp_dp_choices",
    }
    if component is not None and component not in key_by_component:
        raise ValueError(f"unknown component {component!r}")
    key = (
        key_by_component[component]
        if component is not None
        else "component_dp_choices"
    )
    if component is not None and common_tp is not None:
        common_tp_key = key.replace("_choices", "_common_tp_choices")
        enabled_common_tp = bundle.raw.get(common_tp_key)
        if (
            enabled_common_tp is not None
            and common_tp not in tuple(int(value) for value in enabled_common_tp)
        ):
            return (1,)
    source_key = key if key in bundle.raw else "component_dp_choices"
    raw = bundle.raw.get(source_key, DP_CHOICES)
    if not isinstance(raw, (list, tuple)):
        raise ValueError(
            f"run-spec {source_key!r} must be a list of DP degrees")
    choices = tuple(dict.fromkeys(int(value) for value in raw))
    if 1 not in choices or any(value not in DP_CHOICES for value in choices):
        raise ValueError(
            f"run-spec {source_key!r} must include 1 and contain only "
            f"{DP_CHOICES!r}"
        )
    if common_tp is not None and apply_feasibility and component is not None:
        # Launch feasibility: a component-DP group is a DP column with stride TP. Drop the
        # degrees that cannot launch: the attention-DP column at a refused stride (vLLM Neuron
        # raises) and, by default, the MLP-DP column there (vLLM warns, the group aborts at the
        # first decode warmup); degree 1 always stays.
        choices = tuple(
            degree for degree in choices
            if component_dp_infeasibility(bundle, common_tp, degree, component) is None
        )
    return choices


def excluded_component_dp_degrees(bundle: ModelBundle) -> list:
    """Component-DP degrees removed by the launch-feasibility filter, per base TP and component:
    the degrees ``component_dp_choices_for`` offers minus the ones it keeps, so the report shows
    exactly what the sweep dropped."""
    if bundle.serving != "disaggregated":
        return []
    out = {}
    for common in component_base_grid(bundle):
        # the attention-DP column is refused (vLLM Neuron raises for it); the MLP-DP column too unless
        # the run-spec allows refused-stride MLP DP (it warns in vLLM Neuron, aborts on hardware)
        components = ("attention", "ffn") if refuses_warned_component_dp(bundle) else ("attention",)
        for component in components:
            offered = component_dp_choices_for(bundle, "decode", component, common.TP, apply_feasibility=False)
            kept = component_dp_choices_for(bundle, "decode", component, common.TP)
            for degree in offered:
                if degree in kept:
                    continue
                # one row per (TP, DP, degree): expert degrees of one mesh share its DP column
                key = (common.TP, common.DP, degree)
                entry = out.setdefault(key, {
                    "TP": common.TP, "DP": common.DP, "component_dp_size": degree, "components": [],
                    "reasons": {}})
                if component not in entry["components"]:
                    entry["components"].append(component)
                    entry["reasons"][component] = component_dp_infeasibility(
                        bundle, common.TP, degree, component)
    # ``reason`` joins the per-component reasons, so a row that drops both columns states both rules.
    for entry in out.values():
        entry["reason"] = "; ".join(entry["reasons"][c] for c in entry["components"])
    return list(out.values())


def context_choices_for(
    bundle: ModelBundle,
    phase: str,
    variant: Optional[str] = None,
) -> tuple:
    """Return DCP degrees enabled for this framework/model port."""
    raw = bundle.raw.get("dcp_choices", CP_CHOICES)
    source_label = "'dcp_choices'"
    by_variant = bundle.raw.get("dcp_choices_by_attention_variant", {})
    if not isinstance(by_variant, dict):
        raise ValueError(
            "run-spec 'dcp_choices_by_attention_variant' must be an object")
    if variant is not None and variant in by_variant:
        raw = by_variant[variant]
        source_label = f"dcp_choices_by_attention_variant[{variant!r}]"
    if not isinstance(raw, (list, tuple)):
        raise ValueError(
            f"run-spec {source_label} must be a list of DCP degrees")
    choices = tuple(dict.fromkeys(int(value) for value in raw))
    if 1 not in choices or any(value not in CP_CHOICES for value in choices):
        raise ValueError(
            f"run-spec {source_label} must include 1 and contain only "
            f"{CP_CHOICES!r}"
        )
    return choices


def component_base_grid(bundle: ModelBundle) -> List[ShardConfig]:
    """Common TP/DP meshes with CP removed as a role-wide axis.

    For dense models, multiple TP/DP decompositions can represent the same
    node-level request replicas.  Keep only the decomposition with the largest
    common DP for each ``(TP, replica_count)``.  It subsumes the smaller meshes
    because every component may still select CDP1 or any supported divisor.
    On an exactly tiled node this leaves one full-box mesh per TP.

    MoE models retain the global EP-aware grid because DP participates in the
    expert grid and dependent component DP with EP has no certified cost
    contract.
    """
    global_grid = [replace(cfg, CP=1) for cfg in build_grid(bundle)]
    if any(cfg.ep_enabled for cfg in global_grid):
        out = {
            (cfg.TP, cfg.DP, cfg.ep_enabled, cfg.ep_degree): cfg
            for cfg in global_grid
        }
        return sorted(
            out.values(),
            key=lambda cfg: (cfg.world, cfg.TP, cfg.DP, cfg.ep_degree or 0))

    tp_bases = {}
    for cfg in global_grid:
        tp_bases[cfg.TP] = replace(cfg, DP=1, CP=1)
    dp_choices = (
        (1,)
        if "DP" in planner_plan.DISABLED_AXES
        else DP_CHOICES
    )
    out = {}
    for base in tp_bases.values():
        for degree in dp_choices:
            if base.TP * degree > planner_plan.server_cores(bundle.hw):
                continue
            cfg = replace(base, DP=degree)
            instance_count = planner_plan.server_cores(bundle.hw) // cfg.world
            replica_count = instance_count * cfg.DP
            key = (cfg.TP, replica_count)
            incumbent = out.get(key)
            if incumbent is None or cfg.DP > incumbent.DP:
                out[key] = cfg
    return sorted(out.values(), key=lambda cfg: (cfg.world, cfg.TP, cfg.DP))


def replica_topology(bundle: ModelBundle, common: ShardConfig) -> dict:
    """Describe model instances and request-owning DP lanes for one base mesh. Every vLLM DP
    engine owns its own requests, with or without EP (the engines exchange tokens only inside
    the MoE block), so a request lane is one TP group."""
    instance_count = planner_plan.server_cores(bundle.hw) // common.world
    lanes_per_instance = common.DP
    return {
        "physical_world_per_instance": common.world,
        "instance_count": instance_count,
        "request_replicas_per_instance": lanes_per_instance,
        "replica_count": instance_count * lanes_per_instance,
        "cores_per_request_replica": common.TP,
    }


def assignment_for_common(
    bundle: ModelBundle,
    common: ShardConfig,
    system_batch: int,
) -> dict:
    topology = replica_topology(bundle, common)
    assignment = request_assignment(system_batch, topology["replica_count"])
    assignment.update(topology)
    return assignment


def request_assignment(system_batch: int, replicas: int) -> dict:
    if system_batch < 1 or replicas < 1:
        raise ValueError("system_batch and replicas must be positive")
    base, extra = divmod(system_batch, replicas)
    loads = [base + (1 if rank < extra else 0) for rank in range(replicas)]
    active = [load for load in loads if load]
    return {
        "system_batch": system_batch,
        "replica_count": replicas,
        "active_replicas": len(active),
        "min_local_batch": min(active) if active else 0,
        "max_local_batch": max(active) if active else 0,
        "request_assignment": loads,
    }


def _within_scheduler_batch_cap(
    bundle: ModelBundle,
    seq_len: int,
    assignment: dict,
) -> bool:
    """Cheap pre-filter for explicit per-DP-rank scheduler ceilings."""
    settings = scheduler_settings(bundle.raw, seq_len)
    return (
        assignment["max_local_batch"]
        <= decode_scheduler_batch_cap(settings)
    )


def minimum_full_system_batch(bundle: ModelBundle) -> int:
    """Minimum node batch that gives every request replica at least one request."""
    replicas = [
        replica_topology(bundle, common)["replica_count"]
        for common in component_base_grid(bundle)
    ]
    return min(replicas) if replicas else 1


def system_batch_ladder(
    max_system_batch: int,
    min_system_batch: int = 1,
) -> tuple:
    """Return powers of two within the full-replica range, plus both exact limits."""
    if max_system_batch < min_system_batch or min_system_batch < 1:
        return ()
    batches = [min_system_batch]
    batch = 1
    while batch < min_system_batch:
        batch *= 2
    while batch <= max_system_batch:
        if batch not in batches:
            batches.append(batch)
        batch *= 2
    if batches[-1] != max_system_batch:
        batches.append(max_system_batch)
    return tuple(sorted(batches))


def max_fitting_system_batch(bundle: ModelBundle, seq_len: int) -> int:
    """Find the largest node-level decode batch allowed by decode HBM.

    The bound includes both the global grid and the minimum-resident-HBM
    component route set for every common TP/DP mesh.  It therefore does not stop
    the system-batch axis before a component-sharded plan's additional capacity.
    Prefill HBM is reported separately and does not cap this decode-only axis.
    """
    maximum = 0
    for cfg in build_grid(bundle):
        # max_feasible_bs is per DP engine; every engine of every instance owns that many.
        replicas = replica_topology(bundle, cfg)["replica_count"]
        if not replicas:
            continue
        local_batch = max_feasible_bs(bundle, cfg, seq_len, False)
        maximum = max(maximum, local_batch * replicas)

    for common in component_base_grid(bundle):
        topology = replica_topology(bundle, common)
        if not topology["replica_count"]:
            continue

        decode_routes = minimum_hbm_routes(
            bundle, common, "decode", seq_len, 1)
        local_batch = max_feasible_bs(
            bundle,
            common,
            seq_len,
            False,
            routes=decode_routes,
        )
        if local_batch < 1:
            continue
        maximum = max(
            maximum,
            local_batch * topology["replica_count"],
        )
    return maximum


def _route_peak_hbm(
    bundle: ModelBundle,
    result: dict,
    common: ShardConfig,
    seq_len: int,
    bs: int,
    prefill: bool,
) -> float:
    """Conservative per-rank peak for a composed route assignment.

    Resident weights and KV state come from the route-aware cell.  The active
    hidden-state allowance uses the existing planner's four-buffer policy.  For
    prefill it keeps the full gathered FFN rows, so it does not claim a memory
    benefit from an attention-only DCP route.
    """
    live_tokens = seq_len * bs if prefill else bs
    # Component DP widens the local row count and effective TP group by the
    # same degree: (live_tokens * d) / (common.TP * d). The factors cancel, so
    # the four hidden-state buffers occupy the same per-rank space.
    activation = (
        4 * live_tokens * bundle.arch.hidden_size * bundle.arch.dtype_bytes
        / common.TP
    )
    activation_charge = (
        0.0 if uses_vllm_neuron_memory_policy(bundle.hw)
        else activation + result["dispatch_hbm_bytes"]
    )
    return (
        result["per_device_weight_bytes"]
        + model_buffer_bytes_per_rank(bundle)
        + result["per_device_kv_bytes"]
        + activation_charge
    )


def estimate_component_route(
    bundle: ModelBundle,
    common: ShardConfig,
    route: ComponentRoute,
    seq_len: int,
    bs: int,
) -> dict:
    """Estimate one route with all other component settings left at one.

    This is the per-component diagnostic view. The selected end-to-end cost is
    recomputed for a complete framework-compatible route combination because
    ``_dp_transition`` costs depend on adjacent component DP sizes.
    """
    prefill = route.phase == "prefill"
    result = cell(bundle, common, seq_len, bs, prefill, routes=(route,))
    record = result["by_type"][route.component_id]
    # an MoE FFN's exit collectives are its expert dispatch's records
    ep_comm_ms = result["comm_breakdown"]["ep_by_component_ms"].get(route.component_id, 0.0)
    route_comm_ms = result["comm_breakdown"]["route_by_component_ms"].get(
        route.component_id, 0.0) + ep_comm_ms
    route_collectives = [
        collective
        for collective in (
            list(result.get("route_collectives", ()))
            + list(result.get("ep_collectives", ()))
        )
        if collective["component_id"] == route.component_id
    ]
    return {
        "route": route.as_dict(common),
        "common_tp": common.TP,
        "common_dp": common.DP,
        "effective_tp": route.effective_tp(common),
        "effective_dp": route.effective_dp(common),
        "local_batch": bs,
        "component_batch": bs * (route.component_dp_size if route.component_dp_widens else 1),
        "component_floor_ms": record["time_ms"],
        "route_comm_ms": route_comm_ms,
        "route_latency_ms": record["time_ms"] + route_comm_ms,
        "route_collectives": route_collectives,
        "isolated_framework_parallelism": result["framework_parallelism"],
        "cost_scope": "isolated_route_other_component_settings_equal_one",
        "weight_bytes": record["weight_bytes"],
        "kv_bytes": record["kv_bytes"],
        "mandatory_hbm_bytes": record["mandatory_hbm_bytes"],
        "binding": record["bound"],
        "moe_dispatch": result["moe_dispatch"].get(route.component_id),
        "launchable": cell_launchable(result),
        "launch_blockers": cell_launch_blockers(result),
    }


def _latency_hbm_frontier(estimates: Sequence[dict]) -> list:
    out = []
    for row in estimates:
        dominated = any(
            other is not row
            and other["route_latency_ms"] <= row["route_latency_ms"]
            and other["mandatory_hbm_bytes"] <= row["mandatory_hbm_bytes"]
            and (
                other["route_latency_ms"] < row["route_latency_ms"]
                or other["mandatory_hbm_bytes"] < row["mandatory_hbm_bytes"]
            )
            for other in estimates
        )
        if not dominated:
            out.append(row)
    return sorted(
        out,
        key=lambda row: (
            row["route_latency_ms"],
            row["mandatory_hbm_bytes"],
        ),
    )


def _ordered_component_keys(bundle: ModelBundle) -> tuple:
    """Expand semantic component keys into model execution order."""
    out = []
    for _group_index, group in bundle.arch.ordered_layer_groups():
        out.append(("attention", _attn_type_label(group)))
        if (
            group.dense_inter(bundle.arch) > 0
            or group.num_experts(bundle.arch) > 0
        ):
            out.append(("ffn", _ffn_label(bundle.arch, group)))
    out.append(("lm_head", ""))
    return tuple(out)


def _route_identity(route: ComponentRoute) -> tuple:
    return (
        route.component,
        route.variant,
        route.phase,
        route.component_dp_size,
        route.context_degree,
        route.algorithm,
        route.attention_dp_algorithm,
        route.expert_route,
    )


def _route_framework_constraints(
    bundle: ModelBundle,
    route: ComponentRoute,
) -> tuple:
    constraints = []
    if route.framework_setting is not None:
        constraints.append(
            (route.framework_setting, route.component_dp_size)
        )
    if route.expert_route:
        # one dispatch implementation per serving instance (EP flag, all2all_backend)
        constraints.append(("expert_route", route.expert_route))
    if (
        route.component == "attention"
        and not bundle.arch.selective_attention_dcp
    ):
        constraints.append((
            "decode_context_parallel_size",
            route.context_degree,
        ))
    return tuple(constraints)


def _merge_route_framework_constraints(
    bundle: ModelBundle,
    settings: dict,
    route: ComponentRoute,
) -> Optional[dict]:
    out = dict(settings)
    for name, value in _route_framework_constraints(bundle, route):
        incumbent = out.get(name)
        if incumbent is not None and incumbent != value:
            return None
        out[name] = value
    return out


def _route_future_signature(route: ComponentRoute) -> tuple:
    """Future-relevant behavior after a route's aggregate body cost is paid."""
    return (
        component_input_dp(route),
        route.component,
        route.phase,
        route.component_dp_size,
        route.expert_route,
    )


def _route_output_signature(route: ComponentRoute) -> tuple:
    """State needed to price this component's pending output completion."""
    if route.component == "lm_head":
        return ("terminal",)
    return route.component, route.phase, route.component_dp_size, route.expert_route


@dataclass
class _RouteSearchPath:
    routes: Dict[tuple, ComponentRoute]
    framework_settings: Dict[str, int]
    last_route: Optional[ComponentRoute]
    variable_ms: float
    resident_hbm_bytes: float


def _route_path_rank(path: _RouteSearchPath) -> tuple:
    return (
        path.variable_ms,
        path.resident_hbm_bytes,
        tuple(
            (key, _route_identity(route))
            for key, route in sorted(path.routes.items())
        ),
    )


def _route_state_key(
    path: _RouteSearchPath,
    future_keys: set,
) -> tuple:
    """Key paths whose remaining costs and constraints are identical."""
    return (
        tuple(sorted(path.framework_settings.items())),
        (
            _route_output_signature(path.last_route)
            if path.last_route is not None
            else ("source",)
        ),
        tuple(
            (
                key,
                _route_future_signature(path.routes[key]),
            )
            for key in sorted(future_keys)
            if key in path.routes
        ),
    )


def _collective_rows_ms(
    bundle: ModelBundle,
    common: ShardConfig,
    rows,
) -> float:
    return sum(
        row["time_ms"]
        for row in priced_collectives(bundle.hw, common, rows)
    )


def _model_input_correction_ms(bundle: ModelBundle, common: ShardConfig, routes: dict,
                               ordered_keys: tuple, bs: int) -> float:
    """Exact minus assumed cost of the model input -> first layer transition.

    The search prices the model input boundary when it reaches the first attention, before the
    MoE dispatch fixes whether the stack is sequence parallel. It assumes a non-sequence-parallel
    stack and adds this correction once the MoE FFN route is known."""
    first_attention = next((k for k in ordered_keys if k[0] == "attention"), None)
    if first_attention is None:
        return 0.0
    attention = routes.get(first_attention)
    if attention is None:
        return 0.0
    # a decode all-to-all route keeps the stack sequence parallel (its embedding exit)
    sp = any(r.component == "ffn" and r.expert_route == "all_to_all" and r.phase == "decode"
             for r in routes.values())
    assumed = source_transition_collectives(bundle.arch, bundle.hw, attention, bs, common)
    exact = () if sp else assumed
    return (_collective_rows_ms(bundle, common, exact)
            - _collective_rows_ms(bundle, common, assumed))


def _dynamic_route_paths(
    bundle: ModelBundle,
    common: ShardConfig,
    phase: str,
    seq_len: int,
    bs: int,
    route_lists_by_key: dict,
    estimate_by_route: dict,
) -> tuple:
    """Stitch route candidates while retaining one best path per layout state."""
    ordered_keys = _ordered_component_keys(bundle)
    missing = sorted(set(ordered_keys) - set(route_lists_by_key))
    if missing:
        raise ValueError(f"ordered graph has no route candidates for {missing!r}")

    hardware_name = bundle.raw.get("hardware_name", "trn2")
    intrinsic_ms = {}
    for routes in route_lists_by_key.values():
        for route in routes:
            intrinsic_ms[route] = _collective_rows_ms(
                bundle,
                common,
                component_intrinsic_collectives(
                    bundle.arch,
                    bundle.hw,
                    common,
                    route,
                    seq_len,
                    bs,
                    hardware_name,
                ),
            )
    # the model-input correction is known once the first MoE FFN route is chosen
    moe_ffn_indices = [
        i for i, key in enumerate(ordered_keys)
        if key[0] == "ffn" and any(
            g.num_experts(bundle.arch) > 0
            for g in bundle.arch.attn_groups
            if ("ffn", _ffn_label(bundle.arch, g)) == key)]
    correction_index = moe_ffn_indices[0] if phase == "decode" and moe_ffn_indices else None

    paths = {
        ((), ("source",), ()): _RouteSearchPath(
            routes={},
            framework_settings={},
            last_route=None,
            variable_ms=0.0,
            resident_hbm_bytes=0.0,
        )
    }
    generated = 0
    pruned = 0
    expanded = 0
    peak_states = 1

    for index, key in enumerate(ordered_keys):
        future_keys = set(ordered_keys[index + 1:])
        next_paths = {}
        expanded += len(paths)
        for path in paths.values():
            already_selected = path.routes.get(key)
            candidates = (
                (already_selected,)
                if already_selected is not None
                else route_lists_by_key[key]
            )
            for route in candidates:
                settings = _merge_route_framework_constraints(
                    bundle,
                    path.framework_settings,
                    route,
                )
                if settings is None:
                    continue

                boundary_rows = (
                    source_transition_collectives(
                        bundle.arch,
                        bundle.hw,
                        route,
                        bs,
                        common,
                    )
                    if path.last_route is None
                    else component_boundary_collectives(
                        bundle.arch,
                        bundle.hw,
                        common,
                        path.last_route,
                        route,
                        bs,
                        settings=bundle.moe,
                    )
                )
                variable_ms = (
                    path.variable_ms
                    + _collective_rows_ms(bundle, common, boundary_rows)
                )
                resident_hbm_bytes = path.resident_hbm_bytes
                selected_routes = path.routes
                if already_selected is None:
                    estimate = estimate_by_route[route]
                    variable_ms += (
                        estimate["component_floor_ms"]
                        + intrinsic_ms[route]
                    )
                    resident_hbm_bytes += estimate["mandatory_hbm_bytes"]
                    selected_routes = dict(path.routes)
                    selected_routes[key] = route
                if index == correction_index:
                    variable_ms += _model_input_correction_ms(
                        bundle, common, selected_routes, ordered_keys, bs)

                candidate = _RouteSearchPath(
                    routes=selected_routes,
                    framework_settings=settings,
                    last_route=route,
                    variable_ms=variable_ms,
                    resident_hbm_bytes=resident_hbm_bytes,
                )
                generated += 1
                state_key = _route_state_key(candidate, future_keys)
                incumbent = next_paths.get(state_key)
                if (
                    incumbent is None
                    or _route_path_rank(candidate) < _route_path_rank(incumbent)
                ):
                    if incumbent is not None:
                        pruned += 1
                    next_paths[state_key] = candidate
                else:
                    pruned += 1
        if not next_paths:
            raise ValueError(
                f"no framework-compatible route path reaches component {key!r}"
            )
        paths = next_paths
        peak_states = max(peak_states, len(paths))

    cartesian = 1
    for routes in route_lists_by_key.values():
        cartesian *= len(routes)
    stats = {
        "algorithm": "dynamic_programming_over_ordered_activation_layouts",
        "ordered_component_instances": len(ordered_keys),
        "semantic_components": len(route_lists_by_key),
        "semantic_route_candidates": sum(
            len(routes) for routes in route_lists_by_key.values()
        ),
        "cartesian_route_combinations": cartesian,
        "expanded_states": expanded,
        "generated_paths": generated,
        "pruned_equivalent_paths": pruned,
        "peak_retained_states": peak_states,
        "terminal_states": len(paths),
        "state_equivalence": (
            "shared framework settings + pending output layout + "
            "future component layouts"
        ),
    }
    return tuple(paths.values()), stats


def select_component_routes(
    bundle: ModelBundle,
    common: ShardConfig,
    phase: str,
    seq_len: int,
    bs: int,
) -> dict:
    """Select an end-to-end route set that maps to one real vLLM Neuron config.

    ``decode_context_parallel_size`` and ``attention_dp_size`` are shared by all
    attention variants. ``mlp_dp_size`` is shared by all FFN variants. The
    selection walks the ordered component graph and retains one best path per
    future-equivalent activation-layout state. Component body costs are charged
    once per semantic variant; output collectives and layout transitions are
    charged at their actual adjacent boundaries.
    """
    route_lists_by_key = {}
    estimate_by_route = {}
    landscapes = {}
    for component, variant in component_variants(bundle):
        routes = component_route_candidates(
            bundle.arch,
            common,
            component,
            variant,
            phase,
            context_choices=context_choices_for(
                bundle, phase, variant if component == "attention" else None),
            component_dp_choices=component_dp_choices_for(
                bundle, phase, component, common.TP),
        )
        estimates = []
        for route in routes:
            estimate = estimate_component_route(
                bundle, common, route, seq_len, bs)
            estimates.append(estimate)
            estimate_by_route[route] = estimate
        if not estimates:
            raise ValueError(
                f"{component}/{variant}: no feasible route for "
                f"TP{common.TP} DP{common.DP} {phase}")
        route_lists_by_key[(component, variant)] = routes
        component_id = f"{component}/{variant}" if variant else component
        landscapes[component_id] = {
            "selected": None,
            "latency_hbm_frontier": _latency_hbm_frontier(estimates),
            "candidates": estimates,
            "transition_cost_scope": (
                "exact transitions are evaluated on framework route combinations"
            ),
        }

    retained_paths, search = _dynamic_route_paths(
        bundle,
        common,
        phase,
        seq_len,
        bs,
        route_lists_by_key,
        estimate_by_route,
    )
    framework_candidates = []
    winner = None
    winner_candidate = None
    winner_key = None
    variant_order = component_variants(bundle)
    for path in retained_paths:
        routes = tuple(path.routes[key] for key in variant_order)
        result = cell(
            bundle,
            common,
            seq_len,
            bs,
            phase == "prefill",
            routes=routes,
        )
        resident = (
            result["per_device_weight_bytes"]
            + result["per_device_kv_bytes"]
            + result["per_device_activation_hbm_bytes"]
        )
        peak = _route_peak_hbm(
            bundle,
            result,
            common,
            seq_len,
            bs,
            phase == "prefill",
        )
        admission = local_batch_admission(
            bundle,
            common,
            seq_len,
            bs,
            phase == "prefill",
            routes=routes,
        )
        hbm_ok = admission["admitted"]
        exact_variable_ms = (
            result["component_composition"]["component_floor_ms"]
            + result["comm_breakdown"]["route_internal_ms"]
        )
        if not math.isclose(
            path.variable_ms,
            exact_variable_ms,
            rel_tol=1e-10,
            abs_tol=1e-10,
        ):
            raise AssertionError(
                "layout DP cost drifted from the composed cell: "
                f"{path.variable_ms} != {exact_variable_ms}"
            )
        launchable = cell_launchable(result)
        candidate = {
            "routes": [route.as_dict(common) for route in routes],
            "framework_component_dp": result["framework_component_dp"],
            "framework_parallelism": result["framework_parallelism"],
            "launchable": launchable,
            "launch_blockers": cell_launch_blockers(result),
            "step_ms": result["step_ms"],
            "comm_ms": result["comm_ms"],
            "route_collectives": result["route_collectives"],
            "route_layout_path": result["route_layout_path"],
            "route_stitching_algorithm": result[
                "route_stitching_algorithm"
            ],
            "resident_hbm_bytes": resident,
            "peak_hbm_bytes": peak,
            "hbm_ok": hbm_ok,
            "memory_admission": admission,
            "search_variable_ms": path.variable_ms,
            "exact_variable_ms": exact_variable_ms,
            "search_state": {
                "framework_settings": dict(path.framework_settings),
                "terminal_output_layout": _route_output_signature(
                    path.last_route
                ),
            },
        }
        framework_candidates.append(candidate)
        # A route set that cannot launch stays visible but never wins over a launchable one.
        key = (
            0 if launchable else 1,
            0 if hbm_ok else 1,
            result["step_ms"] if hbm_ok else peak,
            resident,
            tuple(
                (
                    route.component,
                    route.variant,
                    route.component_dp_size,
                    route.context_degree,
                    route.algorithm,
                    route.attention_dp_algorithm,
                    route.expert_route,
                )
                for route in routes
            ),
        )
        if winner_key is None or key < winner_key:
            winner_key = key
            winner = tuple(routes)
            winner_candidate = candidate

    if winner is None:
        raise ValueError(
            f"no vLLM Neuron-compatible route combination for "
            f"TP{common.TP} DP{common.DP} {phase}")

    for route in winner:
        component_id = route.component_id
        landscapes[component_id]["selected"] = estimate_by_route[route]
    for candidate in framework_candidates:
        candidate["selected"] = candidate is winner_candidate
    return {
        "routes": winner,
        "landscapes": landscapes,
        "framework_candidates": framework_candidates,
        "selected_framework_candidate": winner_candidate,
        "search": search,
    }


def minimum_hbm_routes(
    bundle: ModelBundle,
    common: ShardConfig,
    phase: str,
    seq_len: int,
    bs: int,
) -> tuple:
    """Select a low-resident-HBM, framework-compatible route set."""
    route_lists = []
    for component, variant in component_variants(bundle):
        routes = component_route_candidates(
            bundle.arch,
            common,
            component,
            variant,
            phase,
            context_choices=context_choices_for(
                bundle, phase, variant if component == "attention" else None),
            component_dp_choices=component_dp_choices_for(
                bundle, phase, component, common.TP),
        )
        if not routes:
            raise ValueError(
                f"{component}/{variant}: no feasible route for "
                f"TP{common.TP} DP{common.DP} {phase}")
        route_lists.append(routes)

    winner = None
    winner_key = None
    for routes in itertools.product(*route_lists):
        if len({
            route.component_dp_size
            for route in routes
            if route.component == "attention"
        }) > 1:
            continue
        if len({
            route.component_dp_size
            for route in routes
            if route.component == "ffn"
        }) > 1:
            continue
        if len({route.expert_route for route in routes if route.expert_route}) > 1:
            continue
        if (
            len({
                route.context_degree
                for route in routes
                if route.component == "attention"
            }) > 1
            and not bundle.arch.selective_attention_dcp
        ):
            continue
        result = cell(
            bundle,
            common,
            seq_len,
            bs,
            phase == "prefill",
            routes=routes,
        )
        key = (
            result["per_device_weight_bytes"] + result["per_device_kv_bytes"],
            result["per_device_activation_hbm_bytes"],
            result["step_ms"],
        )
        if winner_key is None or key < winner_key:
            winner_key = key
            winner = tuple(routes)
    if winner is None:
        raise ValueError("no framework-compatible low-HBM route set")
    return winner


def select_attention_routes(
    bundle: ModelBundle,
    common: ShardConfig,
    phase: str,
    seq_len: int,
    bs: int,
) -> dict:
    """Select a framework-compatible attention-only route combination."""
    route_lists = []
    estimate_by_route = {}
    landscapes = {}
    for variant in attention_variants(bundle):
        routes = attention_route_candidates(
            bundle.arch,
            common,
            variant,
            phase,
            context_choices_for(bundle, phase, variant),
            component_dp_choices_for(
                bundle, phase, "attention", common.TP),
        )
        estimates = []
        for route in routes:
            estimate = estimate_component_route(
                bundle, common, route, seq_len, bs)
            estimates.append(estimate)
            estimate_by_route[route] = estimate
        if not estimates:
            raise ValueError(
                f"attention/{variant}: no feasible route for "
                f"TP{common.TP} DP{common.DP} {phase}")
        route_lists.append(routes)
        landscapes[f"attention/{variant}"] = {
            "selected": None,
            "latency_hbm_frontier": _latency_hbm_frontier(estimates),
            "candidates": estimates,
        }

    winner = None
    winner_key = None
    for routes in itertools.product(*route_lists):
        if (
            len({route.context_degree for route in routes}) > 1
            and not bundle.arch.selective_attention_dcp
        ):
            continue
        if len({route.component_dp_size for route in routes}) > 1:
            continue
        result = cell(
            bundle,
            common,
            seq_len,
            bs,
            phase == "prefill",
            routes=routes,
        )
        key = (
            result["step_ms"],
            result["per_device_weight_bytes"] + result["per_device_kv_bytes"],
        )
        if winner_key is None or key < winner_key:
            winner_key = key
            winner = tuple(routes)

    if winner is None:
        raise ValueError("no framework-compatible attention route set")
    for route in winner:
        landscapes[route.component_id]["selected"] = estimate_by_route[route]
    return {"routes": winner, "landscapes": landscapes}


def _decorate_candidate(
    bundle: ModelBundle,
    common: ShardConfig,
    assignment: dict,
    decode_result: dict,
    prefill_result: dict,
    decode_routes: Iterable[ComponentRoute],
    prefill_routes: Iterable[ComponentRoute],
    decode_peak: float,
    prefill_peak: float,
    ttft_ceiling: float,
    itl_ceiling: float,
    mode: str,
    global_cp: Optional[int] = None,
    system_throughput_tps: Optional[float] = None,
    replica_decode_step_ms: Optional[dict] = None,
) -> dict:
    step_ms = decode_result["step_ms"]
    system_batch = assignment["system_batch"]
    if system_throughput_tps is None:
        system_throughput_tps = system_batch * 1e3 / step_ms
    hbm_budget = usable_hbm(bundle.hw)
    decode_routes = tuple(decode_routes)
    prefill_routes = tuple(prefill_routes)
    decode_admission = local_batch_admission(
        bundle,
        common,
        decode_result["bucket"],
        assignment["max_local_batch"],
        False,
        routes=decode_routes,
    )
    prefill_admission = local_batch_admission(
        bundle,
        common,
        prefill_result["bucket"],
        1,
        True,
        routes=prefill_routes,
    )
    decode_hbm_ok = decode_admission["admitted"]
    prefill_hbm_ok = prefill_admission["admitted"]
    itl_ok = step_ms <= itl_ceiling
    ttft_ok = prefill_result["step_ms"] <= ttft_ceiling
    base_cell_id = (
        f"tp{common.TP}-dp{common.DP}"
        + (f"-ep{decode_result['ep_degree']}" if decode_result["expert_parallel_enabled"] else "")
        + f"-world{common.world}"
        f"-instances{assignment.get('instance_count', 1)}"
    )
    return {
        "mode": mode,
        "base_cell_id": base_cell_id,
        "TP": common.TP,
        "DP": common.DP,
        "expert_parallel_enabled": decode_result["expert_parallel_enabled"],
        "expert_parallel_size": decode_result["expert_parallel_size"],
        "expert_tensor_parallel_size": decode_result[
            "expert_tensor_parallel_size"],
        "ep_degree": decode_result["ep_degree"],
        "ep_tp": decode_result["ep_tp"],
        "global_CP": global_cp,
        "cores_per_replica": assignment.get(
            "cores_per_request_replica", common.world),
        **assignment,
        "decode_step_ms": step_ms,
        "system_throughput_tps": system_throughput_tps,
        "replica_decode_step_ms": replica_decode_step_ms or {
            str(assignment["max_local_batch"]): step_ms},
        "prefill_ttft_ms": prefill_result["step_ms"],
        "ttft_ceiling_ms": ttft_ceiling,
        "itl_ceiling_ms": itl_ceiling,
        "ttft_ok": ttft_ok,
        "itl_ok": itl_ok,
        # Selection is decode-only; prefill remains visible as a diagnostic.
        "hbm_ok": decode_hbm_ok,
        "decode_hbm_ok": decode_hbm_ok,
        "prefill_hbm_ok": prefill_hbm_ok,
        "colocated_hbm_ok": decode_hbm_ok and prefill_hbm_ok,
        "decode_sla_met": decode_hbm_ok and itl_ok,
        "colocated_sla_met": (
            decode_hbm_ok and prefill_hbm_ok and itl_ok and ttft_ok
        ),
        "peak_hbm_gb": decode_peak / 1e9,
        "prefill_peak_hbm_gb": prefill_peak / 1e9,
        "hbm_budget_gb": hbm_budget / 1e9,
        "decode_memory_admission": decode_admission,
        "prefill_memory_admission": prefill_admission,
        "decode_comm_ms": decode_result["comm_ms"],
        "decode_comm_breakdown": decode_result["comm_breakdown"],
        "decode_collectives": decode_result["collectives"],
        "decode_route_collectives": decode_result["route_collectives"],
        "decode_ep_collectives": decode_result["ep_collectives"],
        "decode_route_layout_path": decode_result["route_layout_path"],
        "decode_route_stitching_algorithm": decode_result[
            "route_stitching_algorithm"
        ],
        "decode_component_collective_policy": decode_result[
            "component_collective_policy"
        ],
        "decode_framework_parallelism": decode_result[
            "framework_parallelism"],
        "prefill_comm_ms": prefill_result["comm_ms"],
        "prefill_comm_breakdown": prefill_result["comm_breakdown"],
        "prefill_route_collectives": prefill_result["route_collectives"],
        "prefill_route_layout_path": prefill_result["route_layout_path"],
        "prefill_route_stitching_algorithm": prefill_result[
            "route_stitching_algorithm"
        ],
        "prefill_component_collective_policy": prefill_result[
            "component_collective_policy"
        ],
        "prefill_framework_parallelism": prefill_result[
            "framework_parallelism"],
        "decode_binding": decode_result["binding"],
        "decode_routes": [route.as_dict(common) for route in decode_routes],
        "prefill_routes": [route.as_dict(common) for route in prefill_routes],
        "decode_components": decode_result["by_type"],
        "launchable": cell_launchable(decode_result),
        "launch_blockers": cell_launch_blockers(decode_result),
    }


def _lane_groups(assignment: dict, common: ShardConfig) -> list:
    """Group the per-lane request assignment into the lanes that step together.

    Without EP across DP every lane is an independent replica. With it, the DP lanes of one
    instance run every MoE layer's collectives together, so they step in lockstep at the
    largest local batch among them (lanes are numbered instance-major).
    """
    loads = assignment["request_assignment"]
    if not common.cross_dp_ep:
        return [[load] for load in loads]
    width = max(common.DP, 1)
    return [loads[start:start + width] for start in range(0, len(loads), width)]


def _lane_system_throughput(assignment, common, step_for) -> tuple:
    """Sum throughput from the exact per-lane request assignment; ``step_for(bs)`` -> step ms."""
    by_batch = {}
    total = 0.0
    loads = assignment["request_assignment"]
    if not common.cross_dp_ep:
        # Independent replicas: each lane steps at its own local batch.
        for local_bs in sorted(set(loads)):
            if not local_bs:
                continue
            step = step_for(local_bs)
            by_batch[str(local_bs)] = step
            total += loads.count(local_bs) * local_bs * 1e3 / step
        return total, by_batch
    for group in _lane_groups(assignment, common):
        shape = max(group)
        if not shape:
            continue
        step = by_batch.get(str(shape))
        if step is None:
            step = step_for(shape)
            by_batch[str(shape)] = step
        total += sum(group) * 1e3 / step
    return total, by_batch


def _system_throughput(
    bundle: ModelBundle,
    common: ShardConfig,
    seq_len: int,
    assignment: dict,
    max_result: dict,
    routes: Iterable[ComponentRoute] = (),
) -> tuple:
    """Sum throughput from the exact per-lane request assignment (``_lane_system_throughput``):
    ``max_result`` is the cell at the assignment's largest local batch, ``routes`` the component
    routes the other local batches are costed under."""
    routes = tuple(routes)

    def step_for(local_bs):
        if local_bs == assignment["max_local_batch"]:
            return max_result["step_ms"]
        return cell(bundle, common, seq_len, local_bs, False, routes=routes)["step_ms"]

    return _lane_system_throughput(assignment, common, step_for)


def _eligible_assignment(
    bundle: ModelBundle,
    common: ShardConfig,
    seq_len: int,
    system_batch: int,
) -> Optional[dict]:
    """Return the request assignment when every replica gets a schedulable batch."""
    assignment = assignment_for_common(bundle, common, system_batch)
    if (
        not assignment["replica_count"]
        or system_batch < assignment["replica_count"]
        or not _within_scheduler_batch_cap(bundle, seq_len, assignment)
    ):
        return None
    return assignment


def _component_row(
    bundle: ModelBundle,
    common: ShardConfig,
    seq_len: int,
    assignment: dict,
    decode_routes: Sequence[ComponentRoute],
    prefill_routes: Sequence[ComponentRoute],
    ttft_ceiling: float,
    itl_ceiling: float,
) -> dict:
    """Cost one component-aware configuration with fixed decode/prefill routes."""
    local_bs = assignment["max_local_batch"]
    decode_result = cell(
        bundle, common, seq_len, local_bs, False, routes=decode_routes)
    decode_peak = _route_peak_hbm(
        bundle, decode_result, common, seq_len, local_bs, False)
    prefill_result = cell(
        bundle, common, seq_len, 1, True, routes=prefill_routes)
    prefill_peak = _route_peak_hbm(
        bundle, prefill_result, common, seq_len, 1, True)
    throughput, replica_steps = _system_throughput(
        bundle, common, seq_len, assignment, decode_result, decode_routes)
    return _decorate_candidate(
        bundle, common, assignment,
        decode_result, prefill_result,
        decode_routes, prefill_routes,
        decode_peak, prefill_peak,
        ttft_ceiling, itl_ceiling,
        mode="component_aware",
        system_throughput_tps=throughput,
        replica_decode_step_ms=replica_steps,
    )


def _global_row(
    bundle: ModelBundle,
    cfg: ShardConfig,
    seq_len: int,
    assignment: dict,
    ttft_ceiling: float,
    itl_ceiling: float,
) -> Optional[dict]:
    """Cost one model-wide configuration, or None when decode does not fit."""
    local_bs = assignment["max_local_batch"]
    if not local_batch_admission(
        bundle, cfg, seq_len, local_bs, False
    )["admitted"]:
        return None
    decode_result = cell(bundle, cfg, seq_len, local_bs, False)
    prefill_result = cell(bundle, cfg, seq_len, 1, True)
    decode_peak = peak_hbm(bundle, cfg, seq_len, local_bs, False)
    prefill_peak = peak_hbm(bundle, cfg, seq_len, 1, True)
    throughput, replica_steps = _system_throughput(
        bundle, cfg, seq_len, assignment, decode_result)
    return _decorate_candidate(
        bundle, cfg, assignment,
        decode_result, prefill_result,
        (), (),
        decode_peak, prefill_peak,
        ttft_ceiling, itl_ceiling,
        mode="global",
        global_cp=cfg.CP,
        system_throughput_tps=throughput,
        replica_decode_step_ms=replica_steps,
    )


def evaluate_candidate_at_batch(
    bundle: ModelBundle,
    template: dict,
    context: int,
    system_batch: int,
) -> Optional[dict]:
    """Re-evaluate one fixed sharding configuration at another system batch.

    This is the public seam used by result serialization to build an OOM
    fallback ladder. It deliberately owns route reconstruction, admission,
    costing, and candidate decoration so the serializer does not depend on
    component planner internals.
    """
    ep_enabled = template.get("expert_parallel_enabled", False)
    common = ShardConfig(
        TP=template["TP"],
        CP=(template.get("global_CP") or 1),
        DP=template["DP"],
        ep_enabled=ep_enabled,
        ep_degree=(
            template.get("expert_parallel_size")
            if ep_enabled
            else None
        ),
    )
    assignment = _eligible_assignment(
        bundle, common, context, system_batch)
    if assignment is None:
        return None

    ttft_ceiling = template["ttft_ceiling_ms"]
    itl_ceiling = template["itl_ceiling_ms"]
    if template["mode"] == "component_aware":
        return _component_row(
            bundle,
            common,
            context,
            assignment,
            tuple(
                ComponentRoute.from_dict(route)
                for route in template.get("decode_routes") or ()
            ),
            tuple(
                ComponentRoute.from_dict(route)
                for route in template.get("prefill_routes") or ()
            ),
            ttft_ceiling,
            itl_ceiling,
        )
    return _global_row(
        bundle, common, context, assignment, ttft_ceiling, itl_ceiling)


def runtime_warnings(row: Optional[dict]) -> list:
    """The distinct vLLM Neuron warnings on a candidate's decode collectives (groups whose shape the
    trn2 sweep measured as refused; vLLM warns and launches), in record order; [] for none."""
    if not row:
        return []
    out = []
    for key in ("decode_collectives", "decode_route_collectives", "decode_ep_collectives"):
        for record in row.get(key) or ():
            warning = record.get("runtime_warning")
            if warning and warning not in out:
                out.append(warning)
    return out


def _route_line(row: dict) -> str:
    """One line naming a candidate: base cell, routes, step and throughput."""
    routes = ", ".join(
        f"{r['component_id']}:dcp{r.get('context_degree', 1)}/dp{r.get('component_dp_size', 1)}"
        for r in row.get("decode_routes") or ()) or f"global CP{row.get('global_CP', 1)}"
    return (f"{row['base_cell_id']} [{routes}] {row['decode_step_ms']:.3f} ms, "
            f"{row['system_throughput_tps']:.0f} tok/s")


def warning_free_alternative(selected: Optional[dict], candidates: list) -> Optional[dict]:
    """When the selected candidate's collectives carry a runtime warning, the best candidate whose
    collectives carry none (the same selection order), as ``{"line": ..., "row": ...}``; None when
    the selection is warning-free or no warning-free candidate exists. A reader sees both."""
    if not selected or not runtime_warnings(selected):
        return None
    clean = [row for row in candidates if not runtime_warnings(row)]
    best = _pick(clean)
    if best is None:
        return None
    return {"line": _route_line(best), "base_cell_id": best["base_cell_id"],
            "decode_step_ms": best["decode_step_ms"],
            "system_throughput_tps": best["system_throughput_tps"],
            "decode_routes": best.get("decode_routes", [])}


def _pick(candidates: list) -> Optional[dict]:
    if not candidates:
        return None
    launchable = [row for row in candidates if row.get("launchable", True)]
    candidates = launchable or candidates
    feasible = [row for row in candidates if row.get("hbm_ok", True)]
    valid = [
        row for row in feasible
        if row["itl_ok"]
    ]
    pool = valid or feasible or candidates
    # The surfaced target is each mesh's whole-expert degree (plan.whole_expert_rows): hardware prefers
    # whole experts and the roofline cannot price the slice penalty; the sliced degrees stay in the
    # candidate list. Equal throughput and step: expert parallelism on wins, then fewer cores per
    # replica and lower peak HBM, then the larger degree.
    pool = whole_expert_rows(pool, mesh_key=("TP", "DP"))
    best = max(
        pool,
        key=lambda row: (
            row["system_throughput_tps"],
            -row["decode_step_ms"],
            bool(row.get("ep_degree")),
            -row["cores_per_replica"],
            -row["peak_hbm_gb"],
            row.get("ep_degree") or 0,
        ),
    )
    return {
        **best,
        # Compatibility alias: SLA means decode HBM plus ITL here.
        "sla_met": bool(valid),
        "selection_scope": "decode_only",
    }


def component_candidates(
    bundle: ModelBundle,
    seq_len: int,
    system_batch: int,
    ttft_ceiling: float,
    itl_ceiling: float,
) -> list:
    rows = []
    for common in component_base_grid(bundle):
        assignment = _eligible_assignment(
            bundle, common, seq_len, system_batch)
        if assignment is None:
            continue
        local_bs = assignment["max_local_batch"]
        decode_selection = select_component_routes(
            bundle, common, "decode", seq_len, local_bs)
        prefill_selection = select_component_routes(
            bundle, common, "prefill", seq_len, 1)
        row = _component_row(
            bundle,
            common,
            seq_len,
            assignment,
            decode_selection["routes"],
            prefill_selection["routes"],
            ttft_ceiling,
            itl_ceiling,
        )
        row["component_sweeps"] = decode_selection["landscapes"]
        row["framework_route_combinations"] = decode_selection[
            "framework_candidates"]
        row["selected_framework_route_combination"] = decode_selection[
            "selected_framework_candidate"]
        row["component_route_search"] = decode_selection["search"]
        # Compatibility alias for the initial prototype output.
        row["route_landscapes"] = row["component_sweeps"]
        rows.append(row)
    return rows


def global_candidates(
    bundle: ModelBundle,
    seq_len: int,
    system_batch: int,
    ttft_ceiling: float,
    itl_ceiling: float,
) -> list:
    """Global sharding candidates with one model-wide TP/DP/CP configuration."""
    rows = []
    for cfg in build_grid(bundle):
        assignment = _eligible_assignment(
            bundle, cfg, seq_len, system_batch)
        if assignment is None:
            continue
        row = _global_row(
            bundle, cfg, seq_len, assignment, ttft_ceiling, itl_ceiling)
        if row is not None:
            rows.append(row)
    return rows


def _is_pareto(row: dict, others: Iterable[dict]) -> bool:
    return not any(
        dominates(
            other, row, ("system_throughput_tps",), ("decode_step_ms",))
        for other in others
    )


def _frontier(rows: list) -> list:
    out = []
    for row in rows:
        if row is not None and _is_pareto(
                row, [other for other in rows if other is not None and other is not row]):
            out.append(row)
    return out


def _component_sweep_view(row: dict) -> dict:
    """Keep the complete component sweep without duplicating the full cell record."""
    return {
        "base_cell_id": row["base_cell_id"],
        "common_tp": row["TP"],
        "common_dp": row["DP"],
        "expert_parallel_enabled": row["expert_parallel_enabled"],
        "expert_parallel_size": row["expert_parallel_size"],
        "expert_tensor_parallel_size": row[
            "expert_tensor_parallel_size"],
        "ep_degree": row["ep_degree"],
        "ep_tp": row["ep_tp"],
        "physical_world_per_instance": row["physical_world_per_instance"],
        "instance_count": row["instance_count"],
        "request_replicas_per_instance": row["request_replicas_per_instance"],
        "replica_count": row["replica_count"],
        "minimum_system_batch_for_base": row["replica_count"],
        "request_assignment": row["request_assignment"],
        "min_local_batch": row["min_local_batch"],
        "max_local_batch": row["max_local_batch"],
        "hbm_ok": row["hbm_ok"],
        "ttft_ok": row["ttft_ok"],
        "itl_ok": row["itl_ok"],
        "composed_decode_step_ms": row["decode_step_ms"],
        "composed_system_throughput_tps": row["system_throughput_tps"],
        "composed_peak_hbm_gb": row["peak_hbm_gb"],
        "composed_decode_comm_ms": row["decode_comm_ms"],
        "composed_decode_comm_breakdown": row["decode_comm_breakdown"],
        "selected_route_collectives": row["decode_route_collectives"],
        "selected_route_layout_path": row["decode_route_layout_path"],
        "route_stitching_algorithm": row[
            "decode_route_stitching_algorithm"
        ],
        "component_collective_policy": row[
            "decode_component_collective_policy"
        ],
        "selected_framework_parallelism": row[
            "decode_framework_parallelism"],
        "selected_routes": row["decode_routes"],
        "framework_route_combinations": row.get(
            "framework_route_combinations", []),
        "selected_framework_route_combination": row.get(
            "selected_framework_route_combination"),
        "component_route_search": row.get("component_route_search"),
        "components": row["component_sweeps"],
    }


def compare_component_aware(
    bundle: ModelBundle,
    contexts: Sequence[int],
    system_batches: Optional[Sequence[int]] = None,
    prefill_itps_floor: Optional[float] = None,
    decode_itl_ceiling_ms: Optional[float] = None,
) -> dict:
    """Compare component-aware routes with the global plan."""
    itps = (
        bundle.prefill_itps_floor
        if prefill_itps_floor is None
        else prefill_itps_floor
    )
    itl = (
        bundle.decode_itl_ceiling_ms
        if decode_itl_ceiling_ms is None
        else decode_itl_ceiling_ms
    )
    collective_model = collective_cost_model_summary(bundle.hw)
    if collective_model["mode"] == "analytical":
        collective_limit = (
            "Collective latency uses the analytical per-hop and achieved-bandwidth "
            "proxy; it needs hardware calibration."
        )
    else:
        collective_limit = (
            "Collective latency uses the collectives file's record for each "
            "operation, group size and stride, log-log between measured sizes, with "
            "the analytical proxy for a message outside them or a group with no "
            "record."
        )
    if bundle.arch.selective_attention_dcp:
        dcp_scope_limit = (
            "This run opts into a model-specific selective-DCP contract; the "
            "configured DCP size may apply only to the attention variants listed "
            "by the emitted framework record."
        )
    else:
        dcp_scope_limit = (
            "Current generic vLLM exposes one graph-wide DCP size. A hybrid model "
            "cannot launch DCP only on one attention variant."
        )
    output = {
        "model": bundle.raw.get("model"),
        "hardware": bundle.raw.get("hardware_name", "hw"),
        "collective_cost_model": collective_model,
        "component_collective_policy": (
            bundle.arch.component_collective_policy
        ),
        "comparison_axis": "fixed_system_batch",
        "system_batch_sweep": (
            "explicit"
            if system_batches is not None
            else "powers_of_two_from_min_full_batch_plus_exact_limits"
        ),
        "prototype_scope": {
            "selection_phase": "decode",
            "component_dp_serving_requirement": (
                "DI decode consumer with data_parallel_size >= 2"
            ),
            "component_dp_enabled_for_this_run": (
                bundle.serving == "disaggregated"
            ),
            "dense_base_mesh_policy": (
                "largest common DP per TP and node-level replica count"
            ),
            "common_role_axes": ["TP", "DP"],
            "component_axes": [
                (
                    "model-selective decode context parallel size by "
                    "attention variant"
                    if bundle.arch.selective_attention_dcp
                    else "graph-wide decode context parallel size"
                ),
                "attention algorithm",
                "dependent component DP",
                "expert route (replicated / gather / all_to_all)",
            ],
            "explicit_component_records": [
                "attention variants",
                "FFN variants",
                "LM head",
            ],
            "implemented_algorithms": [
                "local",
                "dcp_prefill_q_gather_partial_merge",
                "dcp_decode_q_gather_lse_merge",
                "vLLM Neuron Attention DP Q-only A2A",
                "vLLM Neuron Attention DP Q+K+V A2A",
                "vLLM Neuron dense MLP DP",
                "vLLM Neuron component DP batch-state transitions",
                "Trn2 Attention-DP AllToAll fallback as AllGather plus local slice",
                "MoE dispatch: the cheapest legal realization (gather, sequence-parallel "
                "gather, all-to-all-v, fixed-size all-to-all) on the busiest expert partition",
            ],
            "limitations": [line for line in [
                "Prefill TTFT and HBM are diagnostics; they do not gate the "
                "decode-only comparison.",
                "Component DP is offered only when serving is "
                "'disaggregated', matching the current vLLM Neuron "
                "platform validator.",
                "MLP DP is rejected with the static expert-parallel gather dispatch; "
                "it has no effect on the all-to-all route and widens the experts on the "
                "replicated (EP-off) route.",
                # the routing case the run priced (run-spec ``expert_traffic``); None for a dense model
                routing_limitation(bundle.moe, ep_default_enabled(bundle.arch)),
                "Attention DP is not offered for MLA because the audited generic "
                "implementation does not define that route.",
                "Combined DCP and Attention DP is excluded because the audited "
                "runtime sends it through the unfused PyTorch fallback.",
                dcp_scope_limit,
                collective_limit,
                "On Trn2, Attention-DP logical AllToAll is priced as the implemented "
                "AllGather plus local-slice fallback, so the AllGather curve—not the "
                "native AllToAll curve—prices that route.",
                "Global and component DCP use Q gather and LSE gather. The "
                "output merge follows runtime auto mode: ReduceScatter at "
                "DCP2 and NKI AllToAll at DCP4+.",
            ] if line],
        },
        "prefill_itps_floor": itps,
        "decode_itl_ceiling_ms": itl,
        "serving": bundle.serving,
        "feasibility": {
            "runtime_constraints": constraints_summary(bundle.hw),
            "excluded_meshes": planner_plan.excluded_meshes(bundle),
            "excluded_tp_degrees": planner_plan.excluded_tp_degrees(bundle),
            "excluded_component_dp_degrees": excluded_component_dp_degrees(bundle),
        },
        "contexts": {},
    }

    min_system_batch = minimum_full_system_batch(bundle)
    output["minimum_full_system_batch"] = min_system_batch
    for seq_len in contexts:
        max_system_batch = max_fitting_system_batch(bundle, seq_len)
        context_batches = (
            tuple(system_batches)
            if system_batches is not None
            else system_batch_ladder(max_system_batch, min_system_batch)
        )
        ceiling = (
            bundle.prefill_ttft_ceiling_ms
            if bundle.prefill_ttft_ceiling_ms is not None
            else ttft_ceiling_ms(seq_len, itps)
        )
        rows = {
            "component_aware": [],
            "global": [],
        }
        points = {}
        for system_batch in context_batches:
            component_rows = component_candidates(
                bundle, seq_len, system_batch, ceiling, itl)
            component = _pick(component_rows)
            global_rows = global_candidates(
                bundle, seq_len, system_batch, ceiling, itl)
            global_ = _pick(global_rows)
            points[str(system_batch)] = {
                "component_aware": component,
                "global": global_,
                "candidate_rows": component_rows + global_rows,
                "component_vs_global": _delta(component, global_),
                # a selection whose collectives carry vLLM Neuron's refused-shape warning is shown
                # next to the best warning-free candidate, on one line, so a reader sees both
                "runtime_warnings": {
                    "component_aware": runtime_warnings(component),
                    "global": runtime_warnings(global_),
                },
                "best_warning_free_alternative": {
                    "component_aware": warning_free_alternative(component, component_rows),
                    "global": warning_free_alternative(global_, global_rows),
                },
                "component_sweep": {
                    "selected_base_cell_id": (
                        component["base_cell_id"] if component else None
                    ),
                    "base_cells": [
                        _component_sweep_view(row)
                        for row in component_rows
                    ],
                },
            }
            rows["component_aware"].append(component)
            rows["global"].append(global_)

        output["contexts"][str(seq_len)] = {
            "max_system_batch": max_system_batch,
            "swept_system_batches": list(context_batches),
            "system_batches": points,
            "pareto": {
                name: _frontier(values)
                for name, values in rows.items()
            },
        }
    return output


def _delta(component: Optional[dict], baseline: Optional[dict]) -> Optional[dict]:
    if component is None or baseline is None:
        return None
    return {
        "decode_step_ms": (
            component["decode_step_ms"] - baseline["decode_step_ms"]),
        "decode_step_percent": (
            component["decode_step_ms"] / baseline["decode_step_ms"] - 1) * 100,
        "system_throughput_tps": (
            component["system_throughput_tps"]
            - baseline["system_throughput_tps"]),
        "system_throughput_percent": (
            component["system_throughput_tps"]
            / baseline["system_throughput_tps"] - 1) * 100,
        "peak_hbm_gb": component["peak_hbm_gb"] - baseline["peak_hbm_gb"],
    }


def _decode_contexts_from_runspec(bundle: ModelBundle) -> tuple[int, ...]:
    """Return the explicit DI decode contexts from the run-spec (required for DI; validated
    by ``plan.runspec_contexts``, shared with colocated)."""
    raw_contexts = bundle.raw.get("contexts")
    if not isinstance(raw_contexts, list) or not raw_contexts:
        raise ValueError(
            "run-spec serving='disaggregated' requires a non-empty "
            "'contexts' list"
        )
    return planner_plan.runspec_contexts(bundle)


def run_disaggregated_plan(
    bundle: ModelBundle,
    outdir: str,
    system_batches: Optional[Sequence[int]] = None,
    prefill_itps_floor: Optional[float] = None,
    decode_itl_ceiling_ms: Optional[float] = None,
    server_throughput_tps_floor: Optional[float] = None,
) -> tuple[dict, list[str]]:
    """Run and serialize the DI recommendation: the decode server (component-aware, below) and
    the prefill server (``planner.prefill_plan``).

    ``python -m planner`` is the public dispatcher.  This function remains the
    implementation boundary used by that CLI and by focused tests; callers do
    not need to choose a separate planner command.

    ``result.json`` is the compact orchestrator contract and
    ``execution_breakdown.json`` contains the costed component and collective
    inventory.
    """
    if bundle.serving != "disaggregated":
        raise ValueError(
            "disaggregated planning is selected only for run-spec "
            "serving='disaggregated'"
        )

    contexts = _decode_contexts_from_runspec(bundle)
    from planner.emit import write_result_artifacts
    from planner.result import build_disaggregated_result

    result, execution_breakdown = build_disaggregated_result(
        bundle,
        contexts=contexts,
        system_batches=system_batches,
        prefill_itps_floor=prefill_itps_floor,
        decode_itl_ceiling_ms=decode_itl_ceiling_ms,
        server_throughput_tps_floor=server_throughput_tps_floor,
    )

    paths = write_result_artifacts(
        result,
        execution_breakdown,
        outdir=outdir,
    )
    return result, paths


if __name__ == "__main__":
    raise SystemExit(
        "planner.component_plan is an internal engine; use "
        "`python -m planner <run-spec>`"
    )
