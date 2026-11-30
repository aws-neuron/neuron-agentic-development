"""§4 sweep + selection: enumerate the config x context-bucket grid (via planner.build.cell)
and select a recommendation per bucket under the serving objective.

Gate-then-rank (design.md §4.2): SLA ceilings decide which configs are valid, per-node
throughput ranks the valid set. One replica serves BOTH phases, so a config is valid only
if it meets BOTH the prefill TTFT ceiling and the decode ITL ceiling. The grid knobs
(TP/CP/DP choices, N_BUCKETS, batch granularity) are the constants below.

SCOPE: single-node, colocated serving ONLY. Every planned config must fit inside one node
(`TP * DP <= hw.cores_per_node`); the grid enforces this in `build_grid`. Splitting prefill
and decode into separate pools (disaggregated serving) and any topology spanning 2+ nodes
or instances are out of scope and are not modeled -- see `max_cores()` below and
`entitlement_formulas._link_bw`, which raises rather than pricing a cross-node link.
"""

from __future__ import annotations

from dataclasses import replace
from typing import List, Optional

from entitlement_formulas import (
    LEGACY_USABLE_FRACTION_MEMORY_POLICY,
    VLLM_NEURON_DEFAULT_GPU_MEMORY_UTILIZATION,
    VLLM_NEURON_DEFAULT_KV_CAP_FRACTION,
    VLLM_NEURON_FIXED_HEADROOM_MEMORY_POLICY,
    VLLM_NEURON_MEMORY_POLICY,
    global_dcp_is_valid,
)
from planner.build import (
    ModelBundle,
    cell,
    ep_default_enabled,
    ep_degree_choices_for,
    parse_ep_degree_choices,
    valid_ep_degrees,
)
from planner.shard import constraints_summary
from planner.shard import ShardConfig
from planner.vllm_memory import (
    UnsupportedKVCacheSpec,
    decode_scheduler_batch_cap,
    kv_cache_capacity,
    scheduler_settings,
)

USABLE_FRACTION = 0.90
# TP degrees are candidate divisors; each is kept per-model in build_grid only if it EXACTLY
# divides every TP-sharded dimension (query heads, vocab, MLP intermediate) -- see _tp_is_valid.
# So the grid is not powers-of-two only: a 96-Q-head model can use TP 6/12/24/48 when those
# also divide its vocab and intermediate, and the latency-optimal config can land on one of
# them. TP64 is the full Trn2/Trn3 LNC2 node; TP128 is a full 16-chip Trn3 LNC1 node.
TP_CHOICES = (4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)
CP_CHOICES = (1, 2, 4, 8)
# DP replicates within ONE node. Capped so that TP*DP can never exceed a single node's
# logical-core count (see max_cores); multi-node replication is out of scope.
DP_CHOICES = (1, 2, 4, 8, 16, 32)
BUCKET_STEP = 4096
N_BUCKETS = 6
PREFILL_ITPS_FLOOR = 30000.0


def server_cores(hw) -> int:
    """Logical cores one server may occupy: ``hw.server_cores`` when a serving layout shares the
    node between roles (single-node disaggregated serving), else the whole node."""
    return getattr(hw, "server_cores", None) or hw.cores_per_node


def max_cores(hw) -> int:
    """Hard ceiling on cores a single planned config may use: the server's share of ONE node
    (``server_cores``; the whole node unless a single-node DI layout splits it).

    Single-node serving is a scope constraint, not a tunable: a config spanning 2+ nodes is
    never emitted.
    """
    return server_cores(hw)

# Axes the sweep may use. A DISABLED axis is pinned to degree 1 (EP: pinned OFF), so it never
# appears in any planned config -- for what-if analysis (e.g. TP-only planning). PP is NOT an
# axis here: it is out of scope for the whole engine (not implemented by vllm-neuron;
# ShardConfig has no PP field), so it is excluded rather than default-disabled. Nothing in
# {TP,CP,DP,EP} is disabled by default.
#
# This is a BEHAVIOR knob, and it is CLI-ONLY: `--disable-cp` / `--enable-cp` etc. in __main__,
# or set_disabled_axes() in-process. It used to also read $PARALLELISM_PLANNER_DISABLE_AXES; that
# was removed because an exported variable silently changes what every later run plans -- a
# reader of the output cannot see it, and this family now reads exactly two environment variables
# (NEURON_PROJECT_ROOT, NEURON_AGENTIC_DEVELOPMENT_ROOT), both of which are locations, not
# behavior. Behavior belongs on the command line, where it appears in the transcript.
GRID_AXES = ("TP", "CP", "DP", "EP")

DISABLED_AXES = set()


def set_disabled_axes(axes) -> None:
    """Replace the disabled-axis set (used by the CLI). Each entry must be in GRID_AXES."""
    axes = {a.strip().upper() for a in axes}
    bad = axes - set(GRID_AXES)
    if bad:
        raise ValueError("unknown axes %r; valid axes are %s."
                         % (sorted(bad), ", ".join(GRID_AXES)))
    global DISABLED_AXES
    DISABLED_AXES = axes


def _axis_choices(name, full):
    """Degrees this axis may take: (1,) if disabled, else its full choice tuple."""
    return (1,) if name in DISABLED_AXES else full


def usable_hbm(hw) -> float:
    """Per-rank HBM the framework lets model parameters/buffers plus KV cache occupy."""
    policy = getattr(hw, "memory_budget_policy", VLLM_NEURON_MEMORY_POLICY)
    if policy == VLLM_NEURON_MEMORY_POLICY:
        return hw.hbm_capacity_bytes_per_core * getattr(
            hw, "gpu_memory_utilization", VLLM_NEURON_DEFAULT_GPU_MEMORY_UTILIZATION)
    if policy == VLLM_NEURON_FIXED_HEADROOM_MEMORY_POLICY:
        reserve = getattr(hw, "reserved_hbm_bytes_per_core", 0.0)
        return max(hw.hbm_capacity_bytes_per_core - reserve, 0.0)
    if policy == LEGACY_USABLE_FRACTION_MEMORY_POLICY:
        return (
            hw.hbm_capacity_bytes_per_core
            * getattr(hw, "usable_fraction", USABLE_FRACTION)
        )
    raise ValueError(f"unknown memory_budget_policy {policy!r}")


def uses_vllm_neuron_memory_policy(hw) -> bool:
    """True for both vLLM Neuron contracts: their reserve already covers activations/scratch."""
    return getattr(hw, "memory_budget_policy", VLLM_NEURON_MEMORY_POLICY) in (
        VLLM_NEURON_MEMORY_POLICY,
        VLLM_NEURON_FIXED_HEADROOM_MEMORY_POLICY,
    )


def model_buffer_bytes_per_rank(b: ModelBundle) -> float:
    """Explicit model-buffer assumption paired with analytical parameter bytes."""
    return float(b.raw.get("_model_buffer_bytes_per_rank", 0.0))


def kv_budget_cap_bytes(hw) -> Optional[float]:
    """vLLM Neuron's KV heuristic cap (HBM * gmu * KV_GMU_BUDGET_CAP_FRACTION), or None."""
    if getattr(hw, "memory_budget_policy", VLLM_NEURON_MEMORY_POLICY) != VLLM_NEURON_MEMORY_POLICY:
        return None
    return usable_hbm(hw) * getattr(
        hw, "kv_gmu_budget_cap_fraction", VLLM_NEURON_DEFAULT_KV_CAP_FRACTION)


def kv_budget_details(
    b: ModelBundle,
    per_device_weight_bytes: float,
) -> dict:
    """The KV budget and which term binds: the HBM left after parameters, or the KV cap."""
    user_budget = max(
        usable_hbm(b.hw)
        - per_device_weight_bytes
        - model_buffer_bytes_per_rank(b),
        0.0,
    )
    cap = kv_budget_cap_bytes(b.hw)
    if cap is not None and cap < user_budget:
        return {"available_kv_bytes": cap, "kv_budget_binding": "kv_gmu_budget_cap",
                "hbm_left_for_kv_bytes": user_budget, "kv_budget_cap_bytes": cap}
    return {"available_kv_bytes": user_budget, "kv_budget_binding": "hbm_after_parameters",
            "hbm_left_for_kv_bytes": user_budget, "kv_budget_cap_bytes": cap}


def available_kv_budget(
    b: ModelBundle,
    per_device_weight_bytes: float,
) -> float:
    """vLLM-visible KV budget after local parameters and buffers (and, by default, the cap)."""
    return kv_budget_details(b, per_device_weight_bytes)["available_kv_bytes"]


def kv_budget_meets_minimum(
    b: ModelBundle,
    per_device_weight_bytes: float,
) -> bool:
    if not uses_vllm_neuron_memory_policy(b.hw):
        return True
    return available_kv_budget(b, per_device_weight_bytes) >= getattr(
        b.hw,
        "minimum_kv_budget_bytes_per_core",
        0.0,
    )


def _activation_bytes(a, S, bs, prefill, TP, CP) -> float:
    live = (S * bs / CP) if prefill else bs
    return 4 * live * a.hidden_size * a.dtype_bytes / TP


def cell_launch_blockers(c: dict) -> list:
    """Why the framework cannot launch the cell's mesh with its expert route (kind, value, what is
    required); [] when it can, and for dense cells."""
    dispatch = (c.get("framework_parallelism") or {}).get("moe_dispatch") or {}
    return list(dispatch.get("launch_blockers", ()))


def cell_launchable(c: dict) -> bool:
    return not cell_launch_blockers(c)


def peak_hbm(b: ModelBundle, cfg: ShardConfig, S, bs, prefill) -> float:
    c = cell(b, cfg, S, max(bs, 0) if bs else 0, prefill)
    act = _activation_bytes(b.arch, S, bs, prefill, cfg.TP, cfg.CP)
    # Fixed vLLM headroom already covers activations, expert dispatch buffers, internal
    # tensors, scratch, DMA rings, runtime state, compiled code, and safety margin. Charging
    # these estimates again would reduce the KV cache twice.
    activation_charge = (
        0.0 if uses_vllm_neuron_memory_policy(b.hw) else act + c["dispatch_hbm_bytes"]
    )
    return (
        c["per_device_weight_bytes"]
        + model_buffer_bytes_per_rank(b)
        + c["per_device_kv_bytes"]
        + activation_charge
    )


def max_batch_details(
    b: ModelBundle,
    cfg: ShardConfig,
    S,
    prefill,
    routes=None,
) -> dict:
    """Resolve local request capacity through vLLM's cache and scheduler flow."""
    weight_result = cell(b, cfg, S, 0, prefill, routes=routes)
    weight_bytes = weight_result["per_device_weight_bytes"]
    settings = scheduler_settings(b.raw, S)
    available = available_kv_budget(b, weight_bytes)
    per_request_non_kv_bytes = (
        0.0
        if uses_vllm_neuron_memory_policy(b.hw)
        else _activation_bytes(
            b.arch, S, 1, prefill, cfg.TP, cfg.CP
        )
    )
    if not kv_budget_meets_minimum(b, weight_bytes):
        return {
            **settings,
            "capacity_source": "vllm_neuron_minimum_kv_budget_rejected",
            "framework_exact_structure": True,
            "available_kv_bytes": available,
            "model_weight_bytes_per_rank": weight_bytes,
            "model_buffer_bytes_per_rank": model_buffer_bytes_per_rank(b),
            "max_batch_size": 0,
        }

    try:
        result = kv_cache_capacity(
            b,
            cfg,
            S,
            available,
            prefill=prefill,
            routes=routes,
            per_request_non_kv_bytes=per_request_non_kv_bytes,
        )
    except UnsupportedKVCacheSpec as error:
        one = cell(b, cfg, S, 1, prefill, routes=routes)
        per_request_kv = one["per_device_kv_bytes"]
        per_request = per_request_kv + per_request_non_kv_bytes
        scheduler_batch_cap = (
            settings["max_prefills_per_batch"]
            if prefill
            else decode_scheduler_batch_cap(settings)
        )
        byte_capacity = (
            scheduler_batch_cap
            if per_request <= 0
            else int(available // per_request)
        )
        result = {
            **settings,
            "capacity_source": "analytical_custom_kv_upper_bound",
            "framework_exact_structure": False,
            "unsupported_kv_cache_spec": str(error),
            "available_kv_bytes": available,
            "semantic_kv_bytes_per_request": per_request_kv,
            "per_request_non_kv_bytes": per_request_non_kv_bytes,
            "max_kv_concurrency": (
                float("inf") if per_request <= 0 else available / per_request
            ),
            "max_batch_size": max(
                min(byte_capacity, scheduler_batch_cap),
                0,
            ),
            "scheduler_batch_cap": scheduler_batch_cap,
        }
    budget = kv_budget_details(b, weight_bytes)
    result.update({
        "model_weight_bytes_per_rank": weight_bytes,
        "model_buffer_bytes_per_rank": model_buffer_bytes_per_rank(b),
        "memory_budget_policy": getattr(b.hw, "memory_budget_policy", VLLM_NEURON_MEMORY_POLICY),
        "kv_budget_binding": budget["kv_budget_binding"],
        "hbm_left_for_kv_bytes": budget["hbm_left_for_kv_bytes"],
        "kv_budget_cap_bytes": budget["kv_budget_cap_bytes"],
    })
    return result


def max_feasible_bs(
    b: ModelBundle,
    cfg: ShardConfig,
    S,
    prefill,
    routes=None,
) -> int:
    return int(
        max_batch_details(
            b, cfg, S, prefill, routes=routes
        )["max_batch_size"]
    )


def local_batch_admission(
    b: ModelBundle,
    cfg: ShardConfig,
    S: int,
    bs: int,
    prefill: bool,
    routes=None,
) -> dict:
    details = max_batch_details(
        b, cfg, S, prefill, routes=routes
    )
    return {
        **details,
        "requested_batch_size": bs,
        "admitted": 0 <= bs <= details["max_batch_size"],
    }


def _ep_enabled(a):
    """EP on iff the model has routed experts AND the EP axis is not disabled."""
    return ep_default_enabled(a) and "EP" not in DISABLED_AXES


def _dp_choices(a):
    # DP only widens the grid when EP is live (world = TP*DP); otherwise DP is a free outer
    # multiplier, not a swept axis. Honors a disabled DP axis.
    full = DP_CHOICES if _ep_enabled(a) else (1,)
    return _axis_choices("DP", full)


def max_q_heads(a) -> int:
    """The TP ceiling: TP cannot exceed the query-head count of the narrowest attention group
    (see references/tp-feasibility-and-kv-replication.md)."""
    return min(g.n_q_heads for g in a.attn_groups)


def kv_heads_shard_evenly(n_kv: int, tp: int) -> bool:
    """vLLM QKVParallelLinear: whole KV heads per rank when TP <= n_kv, else whole replicas."""
    if n_kv <= 0:
        return True
    return n_kv % tp == 0 if tp <= n_kv else tp % n_kv == 0


def _tp_is_valid(a, TP) -> bool:
    """TP must EXACTLY divide every dimension it shards, and not exceed the query-head ceiling.

    A non-divisor TP would need padding, which the cost model does not represent and which the
    serving stack may reject outright -- so recommending one here risks a config that is then
    BLOCKED at deploy (e.g. "TP=24 ... blocked by vocab_size % 24 != 0"). The TP-sharded
    dimensions, all checked here:
      - each attention group's query-head count -- Q/O projections shard on it.
      - each attention group's KV-head count, under the run-spec's ``kv_head_sharding``
        (default ``even``, vLLM's QKVParallelLinear rule; see ``kv_heads_shard_evenly``). MLA
        caches one latent head, which every TP replicates.
      - the vocab table -- the embedding / LM-head is vocab-sharded.
      - each PRESENT MLP intermediate width -- the always-on dense path and, when the layer has
        routed experts, the per-expert MoE intermediate (gate/up/down shard the intermediate).

    This is deliberately conservative toward stacks that PAD vocab/intermediate up to a TP
    multiple: such a config is technically runnable, but its (small) padding cost is unmodeled,
    so the planner declines to recommend it rather than quote an optimistic floor -- the same
    stance the head check already takes.
    """
    return tp_rejection_reason(a, TP) is None


def tp_rejection_reason(a, TP) -> Optional[str]:
    """Why ``TP`` cannot shard this model (None when it can); the rules of ``_tp_is_valid``."""
    if TP > max_q_heads(a):
        return f"TP {TP} exceeds the {max_q_heads(a)} query heads of the narrowest attention group"
    if a.vocab_size % TP:
        return f"vocab_size {a.vocab_size} is not divisible by TP {TP}"
    for g in a.attn_groups:
        if g.n_q_heads % TP:
            return f"{g.n_q_heads} query heads are not divisible by TP {TP}"
        if (getattr(a, "kv_head_sharding", "even") == "even" and g.mla is None
                and not kv_heads_shard_evenly(g.n_kv_heads, TP)):
            return (f"{g.n_kv_heads} KV heads cannot be sharded evenly over TP {TP} "
                    "(vLLM QKVParallelLinear: n_kv % TP == 0 when TP <= n_kv, else TP % n_kv == 0; "
                    "set run-spec kv_head_sharding='padded' for a stack that pads KV heads)")
        if g.dense_inter(a) and g.dense_inter(a) % TP:
            return f"FFN intermediate {g.dense_inter(a)} is not divisible by TP {TP}"
        if g.num_experts(a) and g.moe_inter(a) % TP:
            return f"MoE intermediate {g.moe_inter(a)} is not divisible by TP {TP}"
    return None


def excluded_tp_degrees(b: ModelBundle) -> list:
    """Grid TP degrees (within one node) the model cannot use, each with its reason."""
    out = []
    for TP in _axis_choices("TP", TP_CHOICES):
        if TP > max_cores(b.hw):
            continue
        reason = tp_rejection_reason(b.arch, TP)
        if reason is not None:
            out.append({"TP": TP, "reason": reason})
    return out


def _mesh_configs(b: ModelBundle, TP: int, CP: int, DP: int) -> List[ShardConfig]:
    """The configs one (TP, CP, DP) mesh contributes: one per offered expert-parallel degree
    (``ep_degree_choices_for``) for a MoE model, plus the EP-off mesh when ``ep_degree_choices``
    lists 1. Without a list, a MoE mesh with no valid degree falls back to EP off at DP 1 (the same
    cost: experts replicated, intermediate TP-sharded, one TP AllReduce) and leaves the grid at DP > 1.
    With a list, a mesh admitting none of the listed degrees leaves the grid (``excluded_meshes``)."""
    off = ShardConfig(TP=TP, CP=CP, DP=DP, ep_enabled=False)
    if not _ep_enabled(b.arch):
        return [off]
    requested = parse_ep_degree_choices(b.raw.get("ep_degree_choices"))
    degrees = ep_degree_choices_for(b, TP * DP)
    out = [ShardConfig(TP=TP, CP=CP, DP=DP, ep_enabled=True, ep_degree=d) for d in degrees]
    if (requested is None and not degrees and DP == 1) or (requested is not None and 1 in requested):
        out.append(off)
    return out


def _grid_candidates(b: ModelBundle) -> List[ShardConfig]:
    """Every config that fits the node and one core's HBM. No mesh is excluded for its rank
    groups: vLLM Neuron's parallel state raises only for attention-DP (and encoder-DP) groups at a
    refused stride, which are component-DP degrees, not meshes (``planner.shard``). A MoE mesh
    contributes one config per offered expert degree (``_mesh_configs``)."""
    a, hw = b.arch, b.hw
    cap = usable_hbm(hw)
    core_cap = max_cores(hw)
    grid = []
    for TP in _axis_choices("TP", TP_CHOICES):
        if not _tp_is_valid(a, TP):
            continue
        for CP in _axis_choices("CP", CP_CHOICES):
            if TP % CP:
                continue
            if not global_dcp_is_valid(a, TP, CP):
                continue
            for DP in _dp_choices(a):
                cores = TP * DP
                # single-node scope: a config may never span more than one node.
                if cores > core_cap:
                    continue
                for cfg in _mesh_configs(b, TP, CP, DP):
                    # weight-fit: per-device weights (bs=0) must fit one core.
                    weight_bytes = cell(
                        b, cfg, 8192, 0, False
                    )["per_device_weight_bytes"]
                    if (
                        peak_hbm(b, cfg, 8192, 0, False) > cap
                        or not kv_budget_meets_minimum(b, weight_bytes)
                    ):
                        continue
                    grid.append(cfg)
    return sorted(grid, key=lambda c: (c.world, c.TP, c.CP, c.ep_degree or 0))


def build_grid(b: ModelBundle) -> List[ShardConfig]:
    """The fitting grid. Every mesh launches: a group at a refused stride that is not the
    attention-DP group is priced with vLLM Neuron's warning, not excluded (planner.shard).
    Under ``hw.one_server_per_role`` the grid is restricted to one-server meshes
    (``one_server_meshes``)."""
    grid = list(_grid_candidates(b))
    return one_server_meshes(b, grid) if getattr(b.hw, "one_server_per_role", False) else grid


def one_server_meshes(b: ModelBundle, grid) -> List[ShardConfig]:
    """The meshes of ONE vLLM server spanning exactly ``server_cores`` (TP x DP = server cores).

    A mesh already that wide is kept. A narrower mesh without expert parallelism becomes the same
    server with more DP replicas (independent replicas cost the same per engine). A narrower mesh
    with expert parallelism is dropped: widening its DP would put the experts across DP engines,
    which the grid already lists at full width."""
    cores = server_cores(b.hw)
    out = {}
    for cfg in grid:
        if cfg.world == cores:
            out.setdefault((cfg.TP, cfg.CP, cfg.DP, cfg.ep_enabled, cfg.ep_degree), cfg)
        elif not cfg.ep_enabled and cfg.world < cores and cores % cfg.world == 0:
            wide = replace(cfg, DP=cfg.DP * (cores // cfg.world))
            out.setdefault((wide.TP, wide.CP, wide.DP, False, None), wide)
    return list(out.values())


def excluded_meshes(b: ModelBundle) -> list:
    """Fitting meshes removed before ranking, with the reason for each: MoE meshes with no valid
    expert-parallel degree at DP > 1, and under a run-spec ``ep_degree_choices`` (an exact allowlist)
    meshes admitting none of the listed degrees. None when the list includes 1: every such mesh then
    stays in the grid as its EP-off config (``_mesh_configs``). None for their rank groups (vLLM
    Neuron warns, it does not raise, for every group but attention / encoder DP)."""
    a = b.arch
    out = []
    requested = parse_ep_degree_choices(b.raw.get("ep_degree_choices"))
    if not _ep_enabled(a) or (requested is not None and 1 in requested):
        return out
    for TP in _axis_choices("TP", TP_CHOICES):
        for DP in _dp_choices(a):
            world = TP * DP
            if world > max_cores(b.hw) or not _tp_is_valid(a, TP):
                continue
            valid = valid_ep_degrees(a, world)
            if requested is None:
                if DP > 1 and not valid:
                    out.append({"TP": TP, "DP": DP, "ep_degree": None,
                                "reason": "no expert-parallel degree divides num_experts and the world "
                                          f"{world} with ep_tp dividing the expert intermediate"})
            elif not ep_degree_choices_for(b, world):
                out.append({"TP": TP, "DP": DP, "ep_degree": None,
                            "reason": f"none of ep_degree_choices {list(requested)} is a valid expert-parallel "
                                      f"degree for world {world} (valid: {list(valid) or 'none'})"})
    return out


def _bucket_best_efficiency(b: ModelBundle, grid, S) -> float:
    """Best decode itl-otps tradeoff at context S: max over configs of (per-node throughput /
    ITL) at each config's max-feasible batch. Rewards a context that delivers high aggregate
    throughput at low inter-token latency. Ranked over the launchable configs when any fit at S, so
    a mesh the framework cannot launch never moves a bucket edge."""
    best = {True: 0.0, False: 0.0}
    N = b.hw.cores_per_node
    for cfg in grid:
        bs = max_feasible_bs(b, cfg, S, False)
        if not bs:
            continue
        c = cell(b, cfg, S, bs, False)
        if c["step_ms"] <= 0:
            continue
        otps_per_node = (cfg.DP * bs * 1e3 / c["step_ms"]) * N / c["cores"]
        eff = otps_per_node / c["step_ms"]
        best[cell_launchable(c)] = max(best[cell_launchable(c)], eff)
    return best[True] if best[True] > 0.0 else best[False]


def select_buckets(b: ModelBundle, n=N_BUCKETS) -> List[int]:
    """n context buckets by best itl-otps tradeoff, from the 4k-multiple grid. Full context is
    pinned last; the rest are log-spread into n-1 geometric bins, each keeping the
    best-efficiency 4k-multiple."""
    mx_ctx = b.arch.max_context
    mx = (mx_ctx // BUCKET_STEP) * BUCKET_STEP
    cands = list(range(2 * BUCKET_STEP, mx + 1, BUCKET_STEP))
    if len(cands) <= n:
        return cands
    lo, hi = float(cands[0]), float(mx)
    edges = [lo * (hi / lo) ** (i / (n - 1)) for i in range(n)]
    grid = build_grid(b)
    picks = []
    for blo, bhi in zip(edges[:-1], edges[1:]):
        binc = [S for S in cands if blo - 1 <= S <= bhi + 1 and S < mx and S not in picks]
        if not binc:
            continue
        picks.append(max(binc, key=lambda S: _bucket_best_efficiency(b, grid, S)))
    return sorted(set(picks))[:n - 1] + [mx]


def runspec_contexts(b: ModelBundle) -> Optional[tuple]:
    """The run-spec's ``contexts`` (strictly increasing positive token lengths within the
    model's max context), or None when the run-spec does not set it. Shared by both serving
    modes: colocated plans these contexts instead of ``select_buckets``; disaggregated
    requires them."""
    raw_contexts = b.raw.get("contexts")
    if raw_contexts is None:
        return None
    if not isinstance(raw_contexts, list) or not raw_contexts:
        raise ValueError("run-spec 'contexts' must be a non-empty list of token lengths")
    if any(not isinstance(c, int) or isinstance(c, bool) or c < 1 for c in raw_contexts):
        raise ValueError("run-spec 'contexts' must contain positive integer token lengths")
    contexts = tuple(raw_contexts)
    if list(contexts) != sorted(set(contexts)):
        raise ValueError("run-spec 'contexts' must be strictly increasing and unique")
    if b.arch.max_context is not None and contexts[-1] > b.arch.max_context:
        raise ValueError("run-spec context %d exceeds model max context %d"
                         % (contexts[-1], b.arch.max_context))
    return contexts


def min_kv_heads(a) -> int:
    return min(g.n_kv_heads for g in a.attn_groups)


def ttft_ceiling_ms(S, itps_floor=PREFILL_ITPS_FLOOR) -> float:
    """Prefill TTFT SLA: constant input-token-throughput floor -> ceiling linear in context."""
    return S / itps_floor * 1e3


# --- shared building blocks ----------------------------------------------------

def dominates(a, b, maximize=(), minimize=()) -> bool:
    """True iff `a` is no worse than `b` on every axis and strictly better on one."""
    no_worse = (all(a[k] >= b[k] for k in maximize)
                and all(a[k] <= b[k] for k in minimize))
    better = (any(a[k] > b[k] for k in maximize)
              or any(a[k] < b[k] for k in minimize))
    return no_worse and better


def is_pareto(row, others) -> bool:
    """3-axis decode Pareto within a bucket: high throughput (otps), low ITL (step_ms), low
    cores. A row is dominated iff some other row is >= otps AND <= ITL AND <= cores, strictly
    better on at least one. Mirrors the old sweep.py::is_pareto."""
    return not any(dominates(o, row, ("otps",), ("step_ms", "cores")) for o in others)


def is_pareto_pn(row, others) -> bool:
    """2-axis DP-normalized decode Pareto within a bucket: high per-node throughput
    (tput_per_node), low ITL (step_ms). Footprint is normalized out via no-overhead DP, so
    cores drops as an axis. Mirrors the old visualize.py::_is_pareto_2d."""
    return not any(dominates(o, row, ("tput_per_node",), ("step_ms",)) for o in others)


def decode_grid(b: ModelBundle, grid, S) -> list:
    """Every fitting config's decode cell at max-feasible batch, annotated with per-node
    throughput and BOTH Pareto flags (3-axis `pareto`, DP-normalized 2-axis `pareto_pn`).
    This is the full landscape the reports show (transparency); selection picks a row from it,
    it is not itself filtered."""
    N = b.hw.cores_per_node
    rows = []
    for cfg in grid:
        admission = max_batch_details(b, cfg, S, False)
        bs = admission["max_batch_size"]
        if not bs:
            continue
        c = cell(b, cfg, S, bs, False)
        # bs is one DP engine's batch; every engine decodes each step
        otps = cfg.DP * bs * 1e3 / c["step_ms"]
        rows.append({
            **c,
            "max_bs": bs,
            "memory_admission": admission,
            "otps": otps,
            "tput_per_node": otps * N / c["cores"],
            "launchable": cell_launchable(c),
            "launch_blockers": cell_launch_blockers(c),
        })
    for r in rows:
        r["pareto"] = is_pareto(r, [o for o in rows if o is not r])
        r["pareto_pn"] = is_pareto_pn(r, [o for o in rows if o is not r])
    return sorted(rows, key=lambda r: (r["cores"], r["TP"]))


def _bs_ladder(max_bs: int) -> list:
    """A batch ladder from 1 up to max_bs for the interactivity sweep: powers of two, plus
    max_bs itself, deduped and sorted. The exact final value is the vLLM
    cache/scheduler limit; it is not rounded to a planner-only granularity.
    O(log max_bs) points -- enough to trace the ITL/throughput curve without a dense scan."""
    if max_bs < 1:
        return []
    xs, b = [1], 2
    while b < max_bs:
        xs.append(b)
        b *= 2
    xs.append(max_bs)
    return sorted(set(x for x in xs if x >= 1))


def decode_bs_sweep(b: ModelBundle, grid, S) -> list:
    """Interactivity landscape: every fitting config swept over a batch ladder (1 -> max
    feasible bs), not just at max batch like decode_grid. Each (config, bs) is a full decode
    cell annotated with otps / tput_per_node / peak_hbm_gb, flagged `pareto_pn` (the existing
    DP-normalized per-node-throughput-vs-ITL dominance). This is the below-max-batch companion
    to decode_grid: it traces the ITL/throughput tradeoff the throughput-capacity landscape
    (all cells at max batch, ITL ~flat) cannot show. The max-bs point of each config's sweep
    coincides with that config's decode_grid row."""
    N = b.hw.cores_per_node
    rows = []
    for cfg in grid:
        admission = max_batch_details(b, cfg, S, False)
        mbs = admission["max_batch_size"]
        if not mbs:
            continue
        for bs in _bs_ladder(mbs):
            c = cell(b, cfg, S, bs, False)
            if c["step_ms"] <= 0:
                continue
            otps = cfg.DP * bs * 1e3 / c["step_ms"]
            rows.append({**c, "max_bs": mbs,
                         "memory_admission": admission,
                         "otps": otps,
                         "tput_per_node": otps * N / c["cores"],
                         "launchable": cell_launchable(c),
                         "launch_blockers": cell_launch_blockers(c),
                         "peak_hbm_gb": peak_hbm(b, cfg, S, bs, False) / 1e9})
    for r in rows:
        r["pareto_pn"] = is_pareto_pn(r, [o for o in rows if o is not r])
    return sorted(rows, key=lambda r: (r["cores"], r["TP"], r["bs"]))


def ttft_by_config(b: ModelBundle, grid, S) -> dict:
    """Prefill TTFT at bs=1 for every config -> {_cfg_key: ttft_ms}. The SLA-validity gate
    (§4.2): a config is valid at S iff its bs=1 TTFT <= ttft_ceiling(S)."""
    out = {}
    for cfg in grid:
        c = cell(b, cfg, S, 1, True)
        out[_cfg_key(c)] = c["step_ms"]
    return out


def prefill_grid(b: ModelBundle, grid, S) -> list:
    """Every fitting config's PREFILL cell at max-feasible batch -- the prefill counterpart of
    decode_grid. Mirrors the old sweep's prefill half (prefill evaluated at its own
    max-feasible bs, not bs=1)."""
    rows = []
    for cfg in grid:
        admission = max_batch_details(b, cfg, S, True)
        bs = admission["max_batch_size"]
        if not bs:
            continue
        c = cell(b, cfg, S, bs, True)
        rows.append({
            **c,
            "max_bs": bs,
            "memory_admission": admission,
        })
    return sorted(rows, key=lambda r: (r["cores"], r["TP"]))


def sweep_cells(b: ModelBundle, grid=None, buckets=None):
    """Full sweep: every (config x bucket) as a COMPLETE cell dict, decode and prefill each at
    its max-feasible batch. Mirrors the old sweep.py::sweep_cells -- the raw material behind
    both selection and the saved sweep_results.json. Returns (decode_cells, prefill_cells),
    flat across buckets."""
    grid = build_grid(b) if grid is None else grid
    buckets = select_buckets(b) if buckets is None else buckets
    decode, prefill = [], []
    for S in buckets:
        decode.extend(decode_grid(b, grid, S))
        prefill.extend(prefill_grid(b, grid, S))
    return decode, prefill


def sweep_results(b: ModelBundle) -> dict:
    """The full-sweep dump (same shape as the old sweep_results.json): grid/bucket metadata
    plus the COMPLETE decode + prefill cell dicts. Serialized to disk by the CLI; nothing in
    this dict is slimmed -- it is every cell's full output at max-feasible bs."""
    grid = build_grid(b)
    buckets = select_buckets(b)
    decode, prefill = sweep_cells(b, grid, buckets)
    # interactivity landscape: the below-max-batch bs sweep, flat across buckets.
    decode_bs = [r for S in buckets for r in decode_bs_sweep(b, grid, S)]
    return {"model": b.raw.get("model"), "hardware": b.raw.get("hardware_name", "hw"),
            "disabled_axes": sorted(DISABLED_AXES),
            "runtime_constraints": constraints_summary(b.hw),
            "excluded_meshes": excluded_meshes(b),
            "excluded_tp_degrees": excluded_tp_degrees(b),
            "grid_size": len(grid), "buckets": buckets,
            "bs_policy": (
                "vllm_kv_cache_blocks_capped_by_explicit_scheduler_limits"
            ),
            "decode": decode, "prefill": prefill, "decode_bs_sweep": decode_bs}


def _cfg_key(r) -> tuple:
    """(TP, CP, DP), plus the expert degree when the row has one (several expert degrees can
    share one mesh)."""
    key = (r["TP"], r["CP"], r.get("DP", 1))
    return key + (r["ep_degree"],) if r.get("ep_degree") else key


def _annotate(
    dgrid,
    ttfts,
    ttft_ceil,
    itl_ceil,
    throughput_floor=None,
):
    """Attach each decode row's SLA metrics and gate verdicts."""
    out = []
    for r in dgrid:
        t = ttfts.get(_cfg_key(r))
        if t is None:
            continue
        out.append({**r, "ttft_ms": t, "ttft_ceiling_ms": ttft_ceil, "itl_ceiling_ms": itl_ceil,
                    "ttft_ok": t <= ttft_ceil, "itl_ok": r["step_ms"] <= itl_ceil,
                    "throughput_ok": (
                        throughput_floor is None
                        or r["tput_per_node"] >= throughput_floor
                    )})
    return out


def whole_expert_rows(rows, mesh_key=("TP", "CP", "DP")) -> list:
    """The rows a selection chooses from: for every mesh (``mesh_key``) only its whole-expert degree, the
    largest expert degree the sweep priced for that mesh (fewest intermediate slices per expert); rows
    without an expert degree pass through. Under balanced routing a mesh's degrees price the same and the
    roofline has no term for the slice penalty hardware shows (TP16 x DP4 EP64 ahead of EP16 on GPT-OSS
    trn2; TP-sliced experts 20-30 percent behind whole experts on Gemma 4 A4B at equal bytes), so the
    surfaced target is the whole-expert degree; every degree stays in the ranked landscape."""
    top = {}
    for r in rows:
        if r.get("ep_degree"):
            k = tuple(r.get(f) for f in mesh_key)
            top[k] = max(top.get(k, 0), int(r["ep_degree"]))
    return [r for r in rows if not r.get("ep_degree") or int(r["ep_degree"]) == top[tuple(r.get(f) for f in mesh_key)]]


def select_colocated(
    dgrid,
    ttfts,
    ttft_ceil,
    itl_ceil,
    throughput_floor=None,
) -> dict:
    """§4.2 colocated: a config is VALID iff it meets BOTH the prefill TTFT ceiling (bs=1) and
    the decode ITL ceiling (max-feasible bs). Among the valid set, pick max per-node decode
    throughput (tie -> expert parallelism on, then fewer cores, then the larger expert degree),
    choosing for each mesh from its whole-expert degree only (``whole_expert_rows``; the sliced degrees
    stay in the landscape). Unreachable -> closest to admissible (see _fallback). A row the framework
    cannot launch (``launch_blockers``) is never selected while a launchable row exists."""
    rows = _annotate(
        dgrid,
        ttfts,
        ttft_ceil,
        itl_ceil,
        throughput_floor,
    )
    if not rows:
        return None
    rows = [r for r in rows if r.get("launchable", True)] or rows
    valid = [
        r
        for r in rows
        if r["ttft_ok"] and r["itl_ok"] and r["throughput_ok"]
    ]
    if valid:
        best = max(whole_expert_rows(valid), key=lambda r: (r["tput_per_node"], bool(r.get("ep_degree")), -r["cores"],
                                                            r.get("ep_degree") or 0))
        return {**best, "sla_met": True}
    return _fallback(rows, both=True)


def _fallback(rows, both) -> dict:
    """Unreachable-gate fallback for colocated: the config closest to admissible. With both
    gates, prefer the one that misses by the least on the phase that fails -- rank by whether
    each gate is met, then by the tighter miss. Simplest robust choice: lowest TTFT among those
    meeting ITL if any, else lowest TTFT overall."""
    itl_ok = [r for r in rows if r["itl_ok"]]
    pool = itl_ok or rows
    best = min(pool, key=lambda r: (r["ttft_ms"], not r.get("ep_degree"), r["cores"],
                                    -(r.get("ep_degree") or 0)))
    return {**best, "sla_met": False}


# --- selection modes -----------------------------------------------------------

def plan(b: ModelBundle, serving="colocated", prefill_itps_floor=PREFILL_ITPS_FLOOR,
         decode_itl_ceiling_ms=50.0, prefill_ttft_ceiling_ms=None,
         server_throughput_tps_floor=None) -> dict:
    """Per-bucket plan (§4.2). Gate on the SLA ceilings, rank valid configs by per-node
    throughput.

    Serving is COLOCATED and SINGLE-NODE by construction: one replica serves both phases, so
    a config is VALID iff its bs=1 prefill TTFT <= ceiling AND its max-bs decode ITL <=
    ceiling. Valid configs are ranked by per-node throughput. Splitting the phases into
    separate prefill/decode pools is out of scope; `serving` is accepted only as "colocated"
    and any other value raises.

    prefill_ttft_ceiling_ms: flat prefill TTFT ceiling (ms) applied at every context; when set,
    it replaces the context-scaled ttft_ceiling(S) = S / prefill_itps_floor.
    """
    if serving != "colocated":
        raise ValueError(
            f"serving={serving!r} is not supported: this planner models single-node, "
            "colocated serving only. Disaggregated / split prefill-decode pools and any "
            "multi-node or multi-instance topology are out of scope."
        )
    grid = build_grid(b)
    contexts = runspec_contexts(b)
    buckets = list(contexts) if contexts is not None else select_buckets(b)
    out = {"serving": "colocated", "buckets": buckets, "grid_size": len(grid),
           "context_source": "runspec" if contexts is not None else "select_buckets",
           "disabled_axes": sorted(DISABLED_AXES),
           # launch feasibility: the fitting meshes the runtime cannot route, and the
           # constraints that decided it (planner.shard).
           "runtime_constraints": constraints_summary(b.hw),
           "excluded_meshes": excluded_meshes(b),
           "excluded_tp_degrees": excluded_tp_degrees(b),
           "prefill_itps_floor": prefill_itps_floor,
           "prefill_ttft_ceiling_ms": prefill_ttft_ceiling_ms,
           "decode_itl_ceiling_ms": decode_itl_ceiling_ms,
           "server_throughput_tps_floor": server_throughput_tps_floor,
           "max_cores": max_cores(b.hw),
           "decode_grid": {}, "decode_bs_grid": {}, "selected": {}}

    for S in buckets:
        dgrid = decode_grid(b, grid, S)
        ttfts = ttft_by_config(b, grid, S)
        ttft_ceil = (prefill_ttft_ceiling_ms if prefill_ttft_ceiling_ms is not None
                     else ttft_ceiling_ms(S, prefill_itps_floor))
        itl_ceil = decode_itl_ceiling_ms
        out["decode_grid"][S] = dgrid
        # below-max-batch interactivity landscape (consumed by visualize.pareto_per_node)
        out["decode_bs_grid"][S] = [
            {
                **row,
                "prefill_ttft_ms": ttfts[_cfg_key(row)],
                "ttft_ceiling_ms": ttft_ceil,
                "itl_ceiling_ms": itl_ceil,
            }
            for row in decode_bs_sweep(b, grid, S)
        ]
        out["selected"][S] = select_colocated(
            dgrid,
            ttfts,
            ttft_ceil,
            itl_ceil,
            server_throughput_tps_floor,
        )
    return out


def kv_replication_factor(a, TP) -> float:
    """Worst-case KV replication across groups at this TP: max over groups of TP/min(TP,n_kv).
    1 = no group replicates (TP <= min_kv_heads); >1 = the cache is duplicated that many ways."""
    return max(TP / min(TP, g.n_kv_heads) for g in a.attn_groups)


def prefix_cache_headroom(b: ModelBundle, cfg: ShardConfig, S: int) -> dict:
    """Worst-case full-context capacity of the same block pool used for prefixes."""
    details = max_batch_details(b, cfg, S, False)
    if details.get("bytes_per_block") and details.get("blocks_per_request"):
        kv_per_seq = (
            details["bytes_per_block"] * details["blocks_per_request"]
        )
    else:
        kv_per_seq = details.get("semantic_kv_bytes_per_request", 0.0)
    return {
        "free_hbm_gb": details["available_kv_bytes"] / 1e9,
        "kv_bytes_per_seq_gb": kv_per_seq / 1e9,
        "cacheable_full_ctx_seqs": details.get("max_kv_concurrency", 0.0),
        "capacity_source": details["capacity_source"],
        "global_kv_replication": kv_replication_factor(b.arch, cfg.TP),
    }
