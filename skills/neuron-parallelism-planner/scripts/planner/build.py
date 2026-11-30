"""Wiring: run-spec -> (Arch, HW, segments, meta), and a one-call per-cell entitlement.

Thin glue so the sweep / selection / oracle layers get everything from one entry point,
built on the §1/§2/§3 modules (segments / shard / cost).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import Dict, Optional, Tuple

from entitlement_formulas import Arch, HW, embed_read_bytes, load_runspec
from entitlement_formulas import comm_total_ms   # reuse the existing topology-aware comm model
from planner.expert_dispatch import (
    ExpertSettings,
    cell_dispatches,
    resolve_expert_settings,
)

from planner.segments import (
    build_weight_segments, build_kv_segments, build_flop_segments, _attn_type_label,
)
from planner.activation import (
    activation_instances,
    activation_records,
)
from planner.cost import (
    ExpertTraffic,
    OperatingPoint,
    apply_activation_records,
    expert_traffic_for_model,
    per_type_totals,
    roll_up_components,
    step_time,
)
from planner.shard import ShardConfig, expert_tp
from planner.routes import (
    execution_collectives,
    expert_dispatch_records,
    normalize_routes,
    route_communication,
)


@dataclass
class ModelBundle:
    """Everything a planner needs for one model, built once from the run-spec."""
    arch: Arch
    hw: HW
    weight_segs: list
    kv_segs: list
    flop_segs: list
    meta: Dict[str, Tuple[int, bool]]   # attn_type_label -> (n_kv, is_mla)
    raw: dict
    serving: str = "colocated"
    prefill_itps_floor: float = 30000.0  # prefill TTFT SLA (input-tokens/s floor)
    prefill_ttft_ceiling_ms: float = None  # flat prefill TTFT ceiling (ms); overrides the floor
    decode_itl_ceiling_ms: float = 50.0  # decode ITL SLA (max inter-token latency, ms)
    server_throughput_tps_floor: float = None
    di_placement: str = "single_node"   # disaggregated only: single_node | separate_nodes
    moe: Optional[ExpertSettings] = None   # planner.expert_dispatch settings, from the run-spec

    def __post_init__(self):
        if self.moe is None:
            self.moe = resolve_expert_settings(self.raw or {})
        # ``serving`` has one source of truth, this field (``build_bundle`` sets it from the run-spec,
        # callers flip it with ``dataclasses.replace``); the expert launch gates read it through
        # ``moe.serving``, so the settings follow the field rather than the run-spec they were parsed from.
        if self.moe.serving != self.serving:
            self.moe = replace(self.moe, serving=self.serving)


# "colocated" is the single-node end-to-end planner mode: one replica serves both phases.
# "disaggregated" plans both DI roles as vLLM Neuron launches them: the prefill server
# (kv_role kv_producer, planner.prefill_plan) and the decode server (kv_role kv_consumer,
# the component-aware planner.component_plan). It does not size the P:D replica ratio or
# price the KV transfer.
_SERVING_MODES = ("colocated", "disaggregated")
# Disaggregated layouts: both servers on one node with half the cores each (one vLLM server per
# role, the default), or each server role on its own node.
_DI_PLACEMENTS = ("single_node", "separate_nodes")



def validate_logical_core_geometry(hw) -> None:
    """Require an explicitly supported, internally consistent Trainium LNC geometry.

    The hardware JSON must already express TE, HBM bandwidth/capacity, and rank count per
    logical core. LNC1 and LNC2 are therefore both valid, but relabeling an LNC2 file as
    LNC1 without rescaling it is rejected when ``physical_cores_per_node`` is present.
    Link-bandwidth fields are topology contracts and are not LNC-scaled.
    """
    if hw.lnc not in (1, 2):
        raise ValueError(
            "this sweep supports Trainium LNC1 or LNC2 hardware files; "
            "got hw.lnc=%r" % (hw.lnc,))
    if (
        hw.physical_cores_per_node is not None
        and hw.cores_per_node * hw.lnc != hw.physical_cores_per_node
    ):
        raise ValueError(
            "inconsistent logical-core geometry: cores_per_node=%d * lnc=%d != "
            "physical_cores_per_node=%d. Use constants normalized for the selected LNC."
            % (hw.cores_per_node, hw.lnc, hw.physical_cores_per_node)
        )


def build_bundle(runspec_path: str) -> ModelBundle:
    arch, hw, _configs, raw = load_runspec(runspec_path)
    validate_logical_core_geometry(hw)
    meta: Dict[str, Tuple[int, bool]] = {}
    for g in arch.attn_groups:
        meta[_attn_type_label(g)] = (g.n_kv_heads, g.mla is not None)
    serving = raw.get("serving", "colocated")
    if serving not in _SERVING_MODES:
        raise ValueError(
            f"run-spec 'serving' must be one of {_SERVING_MODES}, got {serving!r}. "
            "'disaggregated' plans the DI prefill and decode server roles. P:D replica "
            "balancing, KV-transfer cost and any multi-node topology are out of scope "
            "for this planner."
        )
    if raw.get("di_placement") is not None and serving != "disaggregated":
        raise ValueError("run-spec 'di_placement' applies only to serving='disaggregated'")
    di_placement = raw.get("di_placement", "single_node")
    if di_placement not in _DI_PLACEMENTS:
        raise ValueError(
            f"run-spec 'di_placement' must be one of {_DI_PLACEMENTS}, got {di_placement!r}")
    if di_placement == "single_node" and hw.cores_per_node % 2:
        raise ValueError(
            f"di_placement='single_node' halves the node; cores_per_node={hw.cores_per_node} is odd")
    # SLA ceilings (policy knobs, run-spec overridable): prefill TTFT and decode ITL (max
    # inter-token latency, ms). The single colocated replica gates on BOTH (§4.2).
    # The prefill TTFT SLA is stated one of two mutually-exclusive ways: `prefill_itps_floor`,
    # an input-tokens/s floor giving a context-scaled ceiling (ttft_ceiling(S) = S / floor);
    # or `prefill_ttft_ceiling_ms`, a flat ceiling in ms applied at every context.
    if raw.get("prefill_itps_floor") is not None and raw.get("prefill_ttft_ceiling_ms") is not None:
        raise ValueError("set only one of 'prefill_itps_floor' or 'prefill_ttft_ceiling_ms' "
                         "(two ways to state the same prefill TTFT SLA).")
    itps = float(raw.get("prefill_itps_floor", 30000.0))
    ttft_ceil = raw.get("prefill_ttft_ceiling_ms")
    ttft_ceil = float(ttft_ceil) if ttft_ceil is not None else None
    itl = float(raw.get("decode_itl_ceiling_ms", 50.0))
    throughput_floor = raw.get("server_throughput_tps_floor")
    throughput_floor = (
        float(throughput_floor)
        if throughput_floor is not None
        else None
    )
    if throughput_floor is not None and throughput_floor <= 0:
        raise ValueError(
            "'server_throughput_tps_floor' must be positive"
        )
    parse_ep_degree_choices(raw.get("ep_degree_choices"))   # fail fast on a malformed key
    moe = resolve_expert_settings(raw, os.path.dirname(os.path.abspath(runspec_path)))
    if isinstance(moe.traffic, ExpertTraffic):             # a stated case needs no model check
        routed = _routed_groups(arch)
        expert_traffic_for_model(moe.traffic, routed[0].num_experts(arch) if routed else 0,
                                 routed[0].experts_per_tok(arch) if routed else 0,
                                 sum(g.count for g in routed))
    return ModelBundle(
        arch=arch, hw=hw,
        weight_segs=build_weight_segments(arch),
        kv_segs=build_kv_segments(arch),
        flop_segs=build_flop_segments(arch),
        meta=meta, raw=raw, serving=serving,
        prefill_itps_floor=itps, prefill_ttft_ceiling_ms=ttft_ceil,
        decode_itl_ceiling_ms=itl,
        server_throughput_tps_floor=throughput_floor,
        di_placement=di_placement,
        moe=moe,
    )


def ep_default_enabled(arch: Arch) -> bool:
    """EP is on by default iff the model has routed experts (matches the old _ep_for)."""
    return any(g.num_experts(arch) > 0 for g in arch.attn_groups)


# --- the expert grid (§2.2) ------------------------------------------------------------------
# num_local_experts = num_experts // ep_degree, each local expert's intermediate sharded over
# ep_tp = world // ep_degree (vLLM Neuron neuron_parallel_state._build_ep_group_ranks): a degree
# must divide num_experts and the world, and ep_tp the expert intermediate. An EP-enabled
# ep_degree of 1 is resolved to TP*DP by the framework, so ep_degree 1 is the EP-off mesh.


def _routed_groups(arch: Arch):
    return [g for g in arch.attn_groups if g.num_experts(arch) > 0]


# An expert-parallel degree must leave each rank at least this many expert intermediate columns: four 128-wide
# tensor-engine tiles. A thinner slice wastes PE utilization.
MIN_EXPERT_SLICE_COLUMNS = 512


def ep_degree_problem(arch: Arch, world: int, ep_degree: int) -> Optional[str]:
    """Why ``ep_degree`` cannot shard this model's routed experts over ``world`` ranks."""
    degree = int(ep_degree)
    if degree < 1:
        return f"ep_degree {ep_degree} must be a positive integer"
    if world % degree:
        return (f"world TP*DP={world} is not divisible by ep_degree {degree} "
                "(ep_tp = world / ep_degree must be an integer)")
    if degree == 1 and world > 1:
        return ("ep_degree 1 is not an expert split: vLLM Neuron resolves an EP-enabled "
                "ep_degree of 1 to TP*DP")
    ep_tp = world // degree
    for g in _routed_groups(arch):
        experts = g.num_experts(arch)
        if degree > experts:
            return f"ep_degree {degree} exceeds num_experts {experts}"
        if experts % degree:
            return (f"num_experts {experts} is not divisible by ep_degree {degree} "
                    "(num_local_experts = num_experts // ep_degree)")
        if g.moe_inter(arch) % ep_tp:
            return (f"expert intermediate {g.moe_inter(arch)} is not divisible by "
                    f"ep_tp {ep_tp} (= world {world} / ep_degree {degree})")
        if g.moe_inter(arch) // ep_tp < MIN_EXPERT_SLICE_COLUMNS:
            return (f"ep_tp {ep_tp} leaves {g.moe_inter(arch) // ep_tp} of {g.moe_inter(arch)} expert columns per "
                    f"rank (< {MIN_EXPERT_SLICE_COLUMNS}, four 128-wide tensor-engine tiles)")
    return None


def valid_ep_degrees(arch: Arch, world: int) -> Tuple[int, ...]:
    """Every launchable expert-parallel degree for this world, ascending (empty for dense)."""
    if not _routed_groups(arch):
        return ()
    cap = min(min(g.num_experts(arch) for g in _routed_groups(arch)), world)
    return tuple(d for d in range(1, cap + 1) if ep_degree_problem(arch, world, d) is None)


def default_ep_degree(arch: Arch, world: int) -> Optional[int]:
    """The largest valid ep_degree <= min(num_experts, world), or None when none exists. Ties
    between degrees resolve to the larger degree, i.e. the smaller ``ep_tp``: fewer copies of
    each routed token (the token fan-out of an expert's TP group)."""
    degrees = valid_ep_degrees(arch, world)
    return degrees[-1] if degrees else None


def resolve_ep_config(arch: Arch, cfg: ShardConfig) -> ShardConfig:
    """Pin ``cfg.ep_degree`` for an EP-enabled mesh: validate an explicit degree, or default an
    unset one to :func:`default_ep_degree`. Raises ValueError when the mesh has no valid degree."""
    if not cfg.ep_enabled or not _routed_groups(arch):
        return cfg
    if cfg.ep_degree is None:
        degree = default_ep_degree(arch, cfg.world)
        if degree is None:
            raise ValueError(
                f"no expert-parallel degree shards {arch.num_experts} experts over world "
                f"TP*DP={cfg.world} (ep_degree must divide num_experts and the world, and "
                "ep_tp must divide the expert intermediate)")
        return replace(cfg, ep_degree=degree)
    problem = ep_degree_problem(arch, cfg.world, cfg.ep_degree)
    if problem is not None:
        raise ValueError(f"TP{cfg.TP} DP{cfg.DP} EP{cfg.ep_degree}: {problem}")
    return cfg


def parse_ep_degree_choices(value) -> Optional[Tuple[int, ...]]:
    """Validate the run-spec ``ep_degree_choices`` key: absent, or a non-empty list of positive
    ints (1 adds the EP-off mesh). Returns None or the de-duplicated degrees."""
    if value is None:
        return None
    if (not isinstance(value, (list, tuple)) or not value
            or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in value)):
        raise ValueError(
            f"run-spec 'ep_degree_choices' must be a non-empty list of positive ints, got {value!r}")
    return tuple(dict.fromkeys(int(v) for v in value))


def ep_degree_choices_for(bundle: "ModelBundle", world: int) -> Tuple[int, ...]:
    """The expert-parallel degrees the sweep offers at one world size: every valid degree, or exactly the
    run-spec's ``ep_degree_choices`` that are valid here. The list is an allowlist of what the launch
    supports: a world that admits none of the listed degrees offers no expert-parallel config (the mesh
    leaves the grid, ``plan.excluded_meshes`` says why); 1 names the EP-off mesh (``plan._mesh_configs``),
    never a degree."""
    valid = valid_ep_degrees(bundle.arch, world)
    requested = parse_ep_degree_choices(bundle.raw.get("ep_degree_choices"))
    if not valid or requested is None:
        return valid
    return tuple(d for d in sorted(requested) if d in valid and d != 1)


def cell(bundle: ModelBundle, cfg: ShardConfig, S: int, bs: int, prefill: bool,
         routes=None) -> dict:
    """One (config, bucket, bs, regime) entitlement.

    regime: decode, prefill (standard, CP 1) or prefill_dcp (CP > 1: vLLM Neuron's DCP prefill,
    full-TP projections, token-sharded KV cache, DCP Q/LSE gathers and output ReduceScatter).
    cores = world = TP*DP (CP carved from TP).

    ``bs`` is ONE DP engine's request batch: attention, KV, embedding and LM head are charged for
    those rows; with expert parallelism across DP engines the routed experts run on the rows their
    dispatch delivers and its collectives (``routes.expert_dispatch_records``, the cell's ``ep_collectives`` rows)
    replace the FFN TP AllReduce. An
    EP-enabled ``cfg`` with ``ep_degree=None`` gets the model's default degree (``resolve_ep_config``)."""
    a = bundle.arch
    cfg = resolve_ep_config(a, cfg)
    regime = "decode"
    if prefill:
        # vLLM Neuron runs DCP prefill on every server launched with DCP > 1.
        regime = "prefill_dcp" if cfg.CP > 1 else "prefill"
    op = OperatingPoint(S=S, bs=bs, regime=regime)
    phase = "prefill" if prefill else "decode"
    route_map = normalize_routes(routes, cfg, phase, arch=a)
    if (
        bundle.serving != "disaggregated"
        and any(
            route.component_dp_size > 1
            for route in route_map.values()
        )
    ):
        raise ValueError(
            "vLLM Neuron component DP requires a DI decode consumer; "
            "set run-spec serving='disaggregated'")
    # one dispatch record per MoE FFN variant: realization, rows, expert load and collectives
    dispatches = cell_dispatches(a, bundle.hw, cfg, route_map, S, bs, phase, bundle.moe)
    activation_policy = a.activation_io_policy
    activation_by_instance = activation_instances(
        a, cfg, op, activation_policy, route_map, dispatches=dispatches)
    activation_by_record = activation_records(
        a, cfg, op, activation_policy, route_map, dispatches=dispatches)

    # §3.1: boundary-distinct records retain every distinct execution component for latency.
    # After costing, the report clubs roles into one row per (component, variant). The work
    # roll-up remains useful for aggregate memory/FLOP reporting and fit checks.
    base_per_type = per_type_totals(
        bundle.weight_segs, bundle.kv_segs, bundle.flop_segs,
        cfg, op, bundle.meta, a.dtype_bytes, a.w_elem_bytes,
        a.vocab_table_effective_elem_bytes, routes=route_map,
        dispatches=dispatches, expert_weight_dtype_bytes=a.expert_elem_bytes,
        # an untied step streams the lm_head table and gathers one embedding row per input token
        embed_read_bytes=None if a.tie_embeddings else embed_read_bytes(a, op.n_tok))
    per_type = apply_activation_records(base_per_type, activation_by_record)
    triples = roll_up_components(per_type)

    # comm: reuse the existing topology-aware model for TP/CP/PP. EP communication is priced per dispatch
    # record (cell_dispatches -> expert_dispatch_records, net of the TP AllReduces it replaces); the former
    # world-span increment (comm_ep_ms, the EP argument of comm_total_ms) is gone.
    common_comm = comm_total_ms(
        a, bundle.hw, cfg.TP, 1, 1 if route_map else cfg.CP,
        S, bs, prefill)
    route_comm = route_communication(
        a,
        bundle.hw,
        cfg,
        route_map,
        S,
        bs,
        hardware_name=bundle.raw.get("hardware_name", "trn2"),
        dispatches=dispatches,
        settings=bundle.moe,
    )
    ep_comm = expert_dispatch_records(
        a, bundle.hw, cfg, route_map, S, bs, phase, dispatches=dispatches, settings=bundle.moe)
    common_tp_ms = max(
        common_comm["tp"]
        - route_comm["replaced_common_tp_ms"]
        - ep_comm["replaced_common_tp_ms"],
        0.0,
    )
    comm = (
        common_tp_ms
        + common_comm["cp"]
        + common_comm["pp"]
        + ep_comm["total_ms"]
        + route_comm["total_ms"]
    )
    # The public execution artifact is a decode-step breakdown. Keep prefill
    # cells on their existing aggregate communication path instead of building
    # an unused per-call inventory.
    collectives = (
        execution_collectives(
            a,
            bundle.hw,
            cfg,
            route_map,
            S,
            bs,
            phase,
            common_comm,
            route_comm,
            comm,
            ep_comm=ep_comm,
            dispatches=dispatches,
        )
        if not prefill
        else ()
    )

    sc = step_time(
        per_type, bundle.hw, comm,
        activation_io_policy=activation_policy)
    step = sc.as_dict()
    reported_components = sc.component_summaries()
    components = [c.as_dict() for c in reported_components]
    component_composition = sc.component_composition()

    pdw = sum(t.resident_weight_bytes for t in triples.values())
    read_w = sum(t.weight_bytes for t in triples.values())
    pdk = sum(t.kv_bytes for t in triples.values())
    pda = sum(t.activation_bytes for t in triples.values())
    pdf = sum(t.flops for t in triples.values())
    ep_degree, ep_tp = cfg.ep_grid() if cfg.ep_enabled else (None, None)
    return {
        "TP": cfg.TP, "CP": cfg.CP, "DP": cfg.DP, "cores": cfg.world,
        "expert_parallel_enabled": cfg.ep_enabled,
        "expert_parallel_size": cfg.ep_grid()[0] if cfg.ep_enabled else 1,
        "expert_tensor_parallel_size": expert_tp(cfg),
        "ep_degree": ep_degree, "ep_tp": ep_tp,
        "bucket": S, "bs": bs, "prefill": prefill, "regime": regime,
        "per_device_weight_bytes": pdw,
        "per_device_weight_read_bytes": read_w,
        "per_device_kv_bytes": pdk,
        "per_device_activation_hbm_bytes": pda,
        "per_device_flops": pdf,
        # total-model AI (§3 Triple.ai over the summed triple): FLOPs / mandatory HBM bytes.
        "ai": pdf / (read_w + pdk + pda) if (read_w + pdk + pda) else 0.0,
        # the expert dispatch records, their per-rank buffers, and the routed-expert weight bytes a
        # rank reads per step (the busiest rank's active experts; None for a dense model)
        "moe_dispatch": {f"ffn/{v}": d.summary() for v, d in dispatches.items()},
        "dispatch_hbm_bytes": sum(d.dispatch_hbm_bytes for d in dispatches.values()),
        "expert_weight_read_bytes": (
            sum(t.routed_expert_read_bytes for t in base_per_type.values()) if dispatches else None),
        "triples": {k: (v.weight_bytes, v.kv_bytes, v.flops) for k, v in triples.items()},
        "step_ms": sc.step_ms, "comm_ms": comm, "binding": step["binding"],
        "comm_breakdown": {
            "tp_ms": common_tp_ms,
            "tp_ms_before_route_replacement": common_comm["tp"],
            "tp_ms_replaced_by_explicit_routes": route_comm[
                "replaced_common_tp_ms"],
            "cp_ms": common_comm["cp"],
            "cp_by_attention_ms": common_comm.get("cp_by_attention", {}),
            # the expert dispatch's collectives; tp_ms is net of the TP AllReduces they replace
            "ep_ms": ep_comm["total_ms"],
            "ep_pattern": ep_comm["pattern"],
            "ep_by_component_ms": ep_comm["by_component_ms"],
            "tp_ms_replaced_by_expert_parallel": ep_comm["replaced_common_tp_ms"],
            "route_internal_ms": route_comm["total_ms"],
            "route_by_component_ms": route_comm["by_component_ms"],
        },
        "framework_component_dp": route_comm["framework_component_dp"],
        "framework_parallelism": route_comm["framework_parallelism"],
        "component_routes": [
            route.as_dict(cfg) for route in route_map.values()],
        "collectives": list(collectives),
        "route_collectives": route_comm["collectives"],
        "ep_collectives": ep_comm["collectives"],
        "route_layout_path": route_comm["layout_path"],
        "route_stitching_algorithm": route_comm["stitching_algorithm"],
        "component_collective_policy": route_comm[
            "component_collective_policy"
        ],
        "step": step,
        "components": components,
        "activation_boundaries": [
            instance.as_dict() for instance in activation_by_instance],
        "component_composition": component_composition,
        # §3.1 per-layer-type breakdown (component/type -> bytes/flops + load/flop/time ms):
        "by_type": {
            c.name: {
                "layers": c.layers,
                "weight_bytes": c.weight_bytes,
                "resident_weight_bytes": c.resident_bytes,
                "kv_bytes": c.kv_bytes,
                "component_input_hbm_bytes": c.activation_input_bytes,
                "component_output_hbm_bytes": c.activation_output_bytes,
                "component_activation_hbm_bytes": c.activation_bytes,
                "mandatory_hbm_bytes": c.hbm_bytes,
                "flops": c.flops,
                "load_ms": c.load_ms,
                "flop_ms": c.flop_ms,
                "time_ms": c.time_ms,
                "per_layer_ms": c.time_ms / c.layers if c.layers else 0.0,
                "ai": c.ai,
                "bound": c.binding,
            }
            for c in reported_components
        },
    }
