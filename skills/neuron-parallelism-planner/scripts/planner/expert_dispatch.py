"""The MoE expert dispatch: how a DP engine's tokens reach their experts and come back.

Each expert route has realizations written as collective step lists (operation, process group,
bytes), priced by ``entitlement_formulas.price_collective`` on the groups of ``planner.shard.Mesh``:

* ``REPLICATED`` -- EP off: experts on every engine, the intermediate on the engine's TP group
  (``TP x mlp_dp`` under MLP DP); only the FFN's TP AllReduce.
* ``GATHER`` -- AllGather of the engines' rows over the DP column, local experts on the gathered
  rows, AllReduce over the world, slice back. At DP 1 nothing is dispatched (``tp_only``).
* ``SEQUENCE_PARALLEL_GATHER`` -- ReduceScatter[TP] at the attention exit, AllGather[world] of the
  shards, ReduceScatter[world] of the expert outputs, AllGather[TP] back to the engine's rows.
* ``ALL_TO_ALL`` -- rows stay sequence parallel; each routed (token, expert) row travels over the
  EP column to the partition owning the expert and back (all-to-all-v). At DP 1 the EP column is
  the TP group; with ``ep_tp > 1`` the partition gathers and reduce-scatters its rows.
* ``FIXED_ALL_TO_ALL`` -- the same exchange with fixed-size, dropless buffers of
  ``(rows / TP) x min(top_k, E_L)`` rows per destination; padding moves bytes, not FLOPs.

A route runs its cheapest legal realization, net of the TP AllReduces it replaces. Every expert rank is
priced at its routed (token, expert) pairs on every realization (``cost.expert_load_for``);
``expert_dispatch_policy: "vllm_neuron"`` only removes what a vLLM Neuron constraint forbids
(``VLLM_NEURON_CONSTRAINTS``) and otherwise prices like ``ideal``. ``FRAMEWORK`` holds what vLLM Neuron
runs per route, with its source.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

from entitlement_formulas import NATIVE_ALL_TO_ALL, collective_record_exists, price_collective
from planner.cost import ExpertLoad, ExpertTraffic, TrafficCase, expert_load_for, expert_traffic_from_spec
from planner.shard import Group, Mesh, ShardConfig, hw_topology


class Dispatch(str, Enum):
    """The dispatch realizations of the MoE FFN boundary. The value is the record label."""

    REPLICATED = "replicated"
    GATHER = "gather_dispatch"
    SEQUENCE_PARALLEL_GATHER = "sequence_parallel_gather_dispatch"
    ALL_TO_ALL = "all_to_all_dispatch"
    FIXED_ALL_TO_ALL = "fixed_all_to_all_dispatch"

    @property
    def all_to_all(self) -> bool:
        """An all-to-all exchange of routed rows over the EP column (variable or fixed-size)."""
        return self in (Dispatch.ALL_TO_ALL, Dispatch.FIXED_ALL_TO_ALL)

    @property
    def expert_parallel(self) -> bool:
        return self is not Dispatch.REPLICATED


TP_ONLY = "tp_only"      # the GATHER route at DP 1: the expert reduction is the FFN's TP AllReduce

# The expert routes and the realizations each offers.
ROUTE_REALIZATIONS: Dict[str, Tuple[Dispatch, ...]] = {
    "replicated": (Dispatch.REPLICATED,),
    "gather": (Dispatch.GATHER, Dispatch.SEQUENCE_PARALLEL_GATHER),
    "all_to_all": (Dispatch.ALL_TO_ALL, Dispatch.FIXED_ALL_TO_ALL),
}
ALL_TO_ALL_REALIZATIONS = (Dispatch.ALL_TO_ALL.value, Dispatch.FIXED_ALL_TO_ALL.value)
EXPERT_ROUTES = tuple(ROUTE_REALIZATIONS)
EXPERT_PARALLEL_ROUTES = ("gather", "all_to_all")

# --- record names (every collective a dispatch issues is a record of the MoE FFN component) ----
EP_ATTENTION_EXIT_REDUCE_SCATTER = "ep_attention_exit_reduce_scatter"
EP_SEQUENCE_ALL_GATHER = "ep_sequence_all_gather"
EP_DISPATCH_ALL_GATHER = "ep_dispatch_all_gather"
EP_COMBINE_ALL_REDUCE = "ep_combine_all_reduce"
EP_COMBINE_REDUCE_SCATTER = "ep_combine_reduce_scatter"
EP_RESTORE_ALL_GATHER = "ep_restore_all_gather"
EP_DISPATCH_ALL_TO_ALL = "ep_dispatch_all_to_all"
EP_COMBINE_ALL_TO_ALL = "ep_combine_all_to_all"
EP_PARTITION_ALL_GATHER = "ep_partition_all_gather"
EP_PARTITION_REDUCE_SCATTER = "ep_partition_reduce_scatter"
EP_MODEL_INPUT_ALL_GATHER = "ep_model_input_all_gather"
EP_ALL_GATHERS = (EP_SEQUENCE_ALL_GATHER, EP_DISPATCH_ALL_GATHER, EP_RESTORE_ALL_GATHER,
                  EP_PARTITION_ALL_GATHER, EP_MODEL_INPUT_ALL_GATHER)
EP_REDUCE_SCATTERS = (EP_ATTENTION_EXIT_REDUCE_SCATTER, EP_COMBINE_REDUCE_SCATTER,
                      EP_PARTITION_REDUCE_SCATTER)
EP_ALL_TO_ALLS = (EP_DISPATCH_ALL_TO_ALL, EP_COMBINE_ALL_TO_ALL)


# =============================================================================================
# What vLLM Neuron runs per expert route, with its source
# =============================================================================================

FRAMEWORK = {
    "source": {
        "repository": "private-vllm-neuron", "branch": "neuron-staging",
        "revision": "55744d9916464d98baba5678beb72d705c201288",
        "source_files": ["vllm_neuron/parallel/neuron_parallel_state.py", "vllm_neuron/vllm/platform.py",
                         "vllm_neuron/parallel/all2all.py", "vllm_neuron/model/gpt_oss/model_bf16.py",
                         "vllm_neuron/functional/moe/moe_tkg.py"],
    },
    # the route a cell runs when no explicit FFN route names one
    "default_route": {"expert_parallel": "gather", "no_expert_parallel": "replicated"},
    # platform.py _validate_component_dp_config: mlp_dp_size must be 1 with the static dispatch;
    # all2all_backend='neuron' is exempt
    "mlp_dp": {"replicated": "allowed", "gather": "rejected", "all_to_all": "allowed_no_effect"},
    "all2all_backend": {"replicated": None, "gather": None, "all_to_all": "neuron"},
    # launch gate: EP across the DP engines needs every engine on the same phase and bucket each
    # step, which a colocated server does not guarantee; EP inside one engine (DP 1) serves colocated
    "cross_dp_serving": {
        "equals": "disaggregated",
        "source": "the vLLM Neuron V2 runner raises on a mixed prefill/decode step (neuron-staging "
                  "a7ac30a6); production wide EP is disaggregated decode"},
    # launch gate on the DI prefill server (kv_producer): EP across its DP engines. Not implemented:
    # the V2 runner blocks MoE with DP > 1 unless the experimental VLLM_NEURON_ALLOW_V2_WIDE_EP is
    # set, and the V1 runner's cross-DP sync makes an idle DP rank run a decode-shaped dummy batch
    # (execute_dummy_batch) while a pure kv_producer compiles no decode graph
    # (neuron_worker.compile_or_warm_up_model). The only DI DP+EP CI topology runs its prefill
    # server at TP8 x DP4 without EP (test_logits_di.py dp4tp8_dp4tp8ep32). Run-spec
    # ``allow_prefill_wide_ep`` lifts the gate for what-if planning.
    "cross_dp_prefill_server": {
        "required": "vLLM Neuron wide-EP prefill producer (not implemented; run-spec "
                    "allow_prefill_wide_ep lifts this gate)",
        "source": "private-vllm-neuron neuron-staging 55744d99: model_runner_v2_policy.py MoE/EP "
                  "with DP gate; neuron_model_runner.py execute_dummy_batch (decode-shaped); "
                  "neuron_worker.py skips decode warmup on a kv_producer"},
}


def expert_routes(expert_parallel: bool) -> Tuple[str, ...]:
    """The expert routes a mesh with this EP setting offers."""
    return EXPERT_PARALLEL_ROUTES if expert_parallel else ("replicated",)


def default_route(expert_parallel: bool) -> str:
    return FRAMEWORK["default_route"]["expert_parallel" if expert_parallel else "no_expert_parallel"]


def mlp_dp_policy(route: str) -> str:
    return FRAMEWORK["mlp_dp"][route]


def platform_of(raw: dict) -> str:
    """The platform key of a run-spec: ``hardware_name`` when given, else the hardware file's own
    name (``trn3_*`` -> trn3), else trn2."""
    name = str(raw.get("hardware_name") or os.path.basename(str(raw.get("hardware", ""))) or "trn2").lower()
    return "trn3" if name.startswith("trn3") else "trn2"


# The realizations a vLLM Neuron constraint forbids (applied under expert_dispatch_policy "vllm_neuron").
VLLM_NEURON_CONSTRAINTS = (
    {"forbids": Dispatch.ALL_TO_ALL, "platform": "trn2", "topology": "torus",
     "reason": "the variable all-to-all dispatcher needs NeuronSwitch or a multi-server torus; a single trn2 "
               "node raises at communicator init",
     "source": "vllm-neuron-upstream-a7ac30a6 vllm_neuron/parallel/all2all.py:89-112 "
               "NeuronAll2AllManager._validate_topology"},
)


def forbidden_by_vllm_neuron(dispatch: "Dispatch", platform: str, hw=None) -> Optional[dict]:
    """The vLLM Neuron constraint that forbids ``dispatch`` on this platform and fabric, or None. The fabric is
    the hardware file's ``topology`` (``shard.hw_topology``, the same reading the 8x8 mesh placement uses): an
    absent label matches no fabric-specific constraint, exactly as it selects no fabric-specific mesh."""
    topology = hw_topology(hw)
    for entry in VLLM_NEURON_CONSTRAINTS:
        if entry["forbids"] is dispatch and entry["platform"] == platform and entry["topology"] == topology:
            return entry
    return None


EXPERT_DISPATCH_POLICIES = ("ideal", "vllm_neuron")


@dataclass(frozen=True)
class ExpertSettings:
    """The expert settings of one run: the dispatch policy (run-spec ``expert_dispatch_policy``:
    ``ideal``, the default, or ``vllm_neuron``), the serving mode, the platform and the measured
    routing traffic (run-spec ``expert_traffic``: None or "balanced" = uniform routing, a histogram, the
    "worst" or "random" case or ``{"skew": x}``).
    ``balanced_load`` charges the mean expert partition instead of the busiest one (the
    hardware-entitlement floor; not a run-spec key)."""

    expert_dispatch_policy: str = "ideal"
    serving: str = "colocated"
    platform: str = "trn2"
    traffic: Optional[object] = None          # ExpertTraffic | TrafficCase | None
    balanced_load: bool = False
    # run-spec ``allow_prefill_wide_ep``: price a DI prefill server's EP across DP as launchable
    allow_prefill_wide_ep: bool = False


def resolve_expert_settings(raw: dict, base_dir: Optional[str] = None) -> ExpertSettings:
    """The expert settings of a run-spec dict (see ``ExpertSettings``); ``base_dir`` resolves a relative
    ``expert_traffic`` path (the run-spec's directory)."""
    policy = str(raw.get("expert_dispatch_policy", "ideal"))
    if policy not in EXPERT_DISPATCH_POLICIES:
        raise ValueError(f"run-spec 'expert_dispatch_policy' must be one of {EXPERT_DISPATCH_POLICIES}, "
                         f"got {policy!r}")
    traffic = None
    spec = raw.get("expert_traffic")
    if spec == "balanced" or spec is None:
        traffic = None                                       # uniform routing: every partition the even share
    elif spec in ("worst", "random"):
        traffic = TrafficCase(spec)
    elif isinstance(spec, dict) and "skew" in spec:
        if set(spec) != {"skew"}:
            raise ValueError("run-spec 'expert_traffic' {\"skew\": x} takes no other key")
        traffic = TrafficCase("skew", spec["skew"])
    elif isinstance(spec, (str, dict, list)):
        traffic = expert_traffic_from_spec(spec, base_dir)   # a measured histogram
    else:
        raise ValueError("run-spec 'expert_traffic' must be absent or \"balanced\", \"random\", \"worst\", {\"skew\": x}, "
                         "or a histogram (path, counts or {path | counts | per_layer_counts, top_k})")
    return ExpertSettings(expert_dispatch_policy=policy, serving=str(raw.get("serving", "colocated")),
                          platform=platform_of(raw), traffic=traffic,
                          allow_prefill_wide_ep=bool(raw.get("allow_prefill_wide_ep", False)))


def routing_limitation(settings: Optional[ExpertSettings], routed: bool = True) -> Optional[str]:
    """The expert-routing assumption a report states, derived from the run's settings: the run-spec's
    ``expert_traffic`` (uniform routing, the ``worst`` case, a stated skew or a measured histogram) and
    ``balanced_load``. None for a model without routed experts."""
    if settings is None or not routed:
        return None
    traffic = settings.traffic
    if traffic is None or getattr(traffic, "uniform", False):
        if settings.balanced_load:
            return ("Expert routing is uniform and independent; every expert partition is charged its mean "
                    "routed load (balanced) in decode and prefill.")
        return ("Expert routing is uniform and independent: every expert partition carries the even routed "
                "share in decode and prefill, so the expert degrees of a mesh price alike; a measured histogram "
                "or a stated case charges the busiest partition instead.")
    if isinstance(traffic, TrafficCase):
        case = {"worst": "the stated worst case (every expert partition at its cap)",
                "random": "uniform routing that waits for the busiest expert partition of each step's draw",
                }.get(traffic.kind, f"a stated skew of {traffic.skew:g}x the even partition share")
    else:
        tokens = f", {traffic.tokens:,} tokens" if getattr(traffic, "tokens", 0) else ""
        case = f"the measured routing histogram {traffic.source!r}{tokens}"
    if settings.balanced_load:
        return (f"Expert routing follows {case} (run-spec expert_traffic), charged at the mean partition load "
                "(balanced) in decode and prefill.")
    fade = ("the sampling term fades as the batch grows" if getattr(traffic, "kind", None) == "random"
            else "static skew does not fade with the token count")
    return (f"Expert routing follows {case} (run-spec expert_traffic): decode and prefill charge the busiest "
            f"expert partition; {fade}.")


def default_expert_settings() -> ExpertSettings:
    return resolve_expert_settings({})


# =============================================================================================
# Steps: the collectives of each realization, written out
# =============================================================================================


@dataclass(frozen=True)
class Collective:
    """One collective of a dispatch realization: what the framework issues, on which group."""

    name: str                 # the record's operation_type (EP_* above)
    operation: str            # all_gather | reduce_scatter | all_reduce | all_to_all | all_to_all_v
    group: Group
    local_bytes: float        # one rank's input shard (AllGather) or full per-rank input
    message_bytes: float      # the logical tensor: gathered result, or the full reduction input
    result_layout: str        # the rows every rank holds afterwards (a label)
    dtype: str
    count_per_layer: float = 1.0
    extra: Tuple[Tuple[str, object], ...] = ()

    def price(self, hw) -> dict:
        # an all-to-all of the dispatch prices from its own record, else analytically (never an
        # AllGather-and-slice proxy)
        return price_collective(hw, self.operation, self.group, self.message_bytes,
                                local_bytes=self.local_bytes, all_to_all_impl=NATIVE_ALL_TO_ALL,
                                proxy_when_unmeasured=self.operation not in ("all_to_all", "all_to_all_v"))


@dataclass(frozen=True)
class DispatchShape:
    """Everything a realization's steps need for one MoE variant of one cell."""

    hidden: int
    dtype_bytes: int
    experts: int
    top_k: int
    TP: int
    DP: int
    ep_degree: int
    ep_tp: int
    rows: int                # rows per engine (decode: B_local; prefill: S * B_local)
    seq_len: int
    phase: str               # decode | prefill
    attention_dp: int = 1
    mlp_dp: int = 1

    @property
    def mesh(self) -> Mesh:
        return Mesh(TP=self.TP, DP=self.DP, ep_degree=self.ep_degree, ep_tp=self.ep_tp)

    @property
    def row_bytes(self) -> float:
        """One engine's rows: rows x hidden x dtype."""
        return float(self.rows) * self.hidden * self.dtype_bytes

    @property
    def sp_share_rows(self) -> int:
        """Rows per rank in the sequence-parallel layout: the engine's rows split over TP, padded to
        whole equal shares (the equal-chunk ReduceScatter / AllGather)."""
        return math.ceil(self.rows / max(self.TP, 1))

    @property
    def sp_row_bytes(self) -> float:
        """One engine's rows padded to TP whole shares (= row_bytes when TP divides the rows)."""
        return float(self.sp_share_rows * max(self.TP, 1)) * self.hidden * self.dtype_bytes

    @property
    def dtype(self) -> str:
        return f"{self.dtype_bytes}-byte"


def _gathered(engines: int) -> str:
    return "local" if engines <= 1 else f"gathered{engines}"


def _sp(tp: int) -> str:
    return f"sp{tp}" if tp > 1 else "local"


def gather_steps(shape: DispatchShape) -> List[Collective]:
    """GATHER: AllGather the engines' rows over the DP column, reduce the partials over the world,
    slice back (free). Prefill enters from sequence-parallel rows: a TP AllGather first."""
    mesh, rb, dt = shape.mesh, shape.row_bytes, shape.dtype
    steps: List[Collective] = []
    if shape.phase == "prefill":
        steps.append(Collective(EP_SEQUENCE_ALL_GATHER, "all_gather", mesh.tp(),
                                rb / shape.TP, rb, "local", dt))
    steps.append(Collective(EP_DISPATCH_ALL_GATHER, "all_gather", mesh.dp_column(shape.DP),
                            rb, rb * shape.DP, _gathered(shape.DP), dt))
    steps.append(Collective(EP_COMBINE_ALL_REDUCE, "all_reduce", mesh.world_group(),
                            rb * shape.DP, rb * shape.DP, _gathered(shape.DP), dt))
    return steps


def sequence_parallel_gather_steps(shape: DispatchShape) -> List[Collective]:
    """SEQUENCE_PARALLEL_GATHER: ReduceScatter[TP] at the attention exit, AllGather[world] of the
    shards, ReduceScatter[world] of the expert outputs, AllGather[TP] restores the engine's rows.
    Rows TP does not divide are padded to whole shares (``sp_share_rows``)."""
    mesh, rb, dt, TP = shape.mesh, shape.sp_row_bytes, shape.dtype, shape.TP
    return [
        Collective(EP_ATTENTION_EXIT_REDUCE_SCATTER, "reduce_scatter", mesh.tp(),
                   rb, rb, _sp(TP), dt),
        Collective(EP_DISPATCH_ALL_GATHER, "all_gather", mesh.component_tp(shape.DP),
                   rb / TP, rb * shape.DP, _gathered(shape.DP), dt),
        Collective(EP_COMBINE_REDUCE_SCATTER, "reduce_scatter", mesh.component_tp(shape.DP),
                   rb * shape.DP, rb * shape.DP, _sp(TP), dt),
        Collective(EP_RESTORE_ALL_GATHER, "all_gather", mesh.tp(), rb / TP, rb, "local", dt),
    ]


def all_to_all_steps(shape: DispatchShape, load: ExpertLoad, fixed: bool = False) -> Tuple[List[Collective], dict]:
    """ALL_TO_ALL: rows stay sequence parallel. Every rank sends ``(rows / TP) x top_k`` routed rows over
    its EP column; the busiest partition's rank receives that partition's charged load over its
    ``ep_tp`` columns, and the exchange is priced at the larger of the two. With ``ep_tp > 1`` the
    partition gathers / reduce-scatters the received rows. The restore into the next consumer's rows
    is ``restore_steps``.

    ``fixed``: every rank sends each EP destination a buffer padded for that destination's worst case,
    ``(rows / TP) x min(top_k, E_L)`` rows, as the fixed-size ``all_to_all``; the experts still compute
    the busiest partition's routed rows (``received_max_partition``)."""
    mesh, rb, dt = shape.mesh, shape.sp_row_bytes, shape.dtype
    adp = max(shape.attention_dp, 1)
    row_bytes = float(shape.hidden * shape.dtype_bytes)
    sp_rows = float(shape.sp_share_rows)
    sent = sp_rows * shape.top_k
    received = load.charged_pairs if load.tokens else sent * max(shape.ep_tp, 1)
    received = min(received, load.cap) if load.tokens else received
    received_per_rank = received / max(shape.ep_tp, 1)
    a2a_rows = max(sent, received_per_rank)
    group = mesh.ep()
    operation, extra = "all_to_all_v", ()
    computed_partition = received
    if fixed:
        local_experts = max(shape.experts // max(shape.ep_degree, 1), 1)
        per_destination = sp_rows * min(shape.top_k, local_experts)
        operation, extra = "all_to_all", (("rows_per_destination", per_destination),)
        sent = received_per_rank = a2a_rows = per_destination * group.size
        received = received_per_rank * max(shape.ep_tp, 1)
    sp = _sp(shape.TP)
    steps: List[Collective] = [
        Collective(EP_ATTENTION_EXIT_REDUCE_SCATTER, "reduce_scatter",
                   mesh.component_tp(adp), rb * adp, rb * adp, sp, dt),
        Collective(EP_DISPATCH_ALL_TO_ALL, operation, group, a2a_rows * row_bytes,
                   a2a_rows * row_bytes * group.size, sp, "dispatch-row",
                   extra=(("rows_sent_per_rank", sent), ("rows_received_max_rank", received_per_rank),
                          ("row_bytes", row_bytes)) + extra)]
    if shape.ep_tp > 1:
        tp_group = mesh.ep_tp_group()
        steps.append(Collective(EP_PARTITION_ALL_GATHER, "all_gather", tp_group,
                                received_per_rank * row_bytes, received * row_bytes, sp, "dispatch-row"))
        steps.append(Collective(EP_PARTITION_REDUCE_SCATTER, "reduce_scatter", tp_group,
                                received * row_bytes, received * row_bytes, sp, "combine-row"))
    steps.append(Collective(EP_COMBINE_ALL_TO_ALL, operation, group, a2a_rows * row_bytes,
                            a2a_rows * row_bytes * group.size, sp, "combine-row"))
    # HBM buffers of the exchange on one rank: what it sends and what it receives. The fixed form pads both to the
    # same ``a2a_rows``; the variable form sends ``sent`` routed rows and receives the busiest rank's ``received_per_rank``
    # (not ``sp_rows x group.size``, which is neither: 16x too many at top-k 4 on 64 ranks, too few on 2).
    exchange = {"received_max_partition": computed_partition,
                "buffer_rows_send": a2a_rows if fixed else sent,
                "buffer_rows_receive": a2a_rows if fixed else received_per_rank}
    return steps, exchange


def restore_steps(shape: DispatchShape, target_engines: int, to_head: bool = False) -> List[Collective]:
    """Sequence-parallel rows -> the next consumer's rows: the next attention's component-DP rows
    (AllGather over the component TP supergroup) or the LM head's local rows (over TP)."""
    mesh, rb, dt = shape.mesh, shape.sp_row_bytes, shape.dtype
    engines = 1 if to_head else max(int(target_engines), 1)
    group = mesh.component_tp(engines)
    return [Collective(EP_RESTORE_ALL_GATHER, "all_gather", group, rb / shape.TP,
                       rb / shape.TP * group.size, _gathered(engines), dt)]


def model_input_steps(shape: DispatchShape, first_engines: int) -> List[Collective]:
    """A sequence-parallel stack (an all-to-all dispatch) hands the first layer its rows with one
    AllGather."""
    return [Collective(EP_MODEL_INPUT_ALL_GATHER, s.operation, s.group, s.local_bytes,
                       s.message_bytes, s.result_layout, s.dtype)
            for s in restore_steps(shape, first_engines)]


def steps(dispatch: Dispatch, shape: DispatchShape, load: ExpertLoad) -> List[Collective]:
    """The collectives of ``dispatch`` for this cell (empty for the replicated experts and for the
    gather route inside one engine, whose expert reduction is the FFN's TP AllReduce)."""
    if dispatch is Dispatch.REPLICATED:
        return []
    if dispatch is Dispatch.GATHER:
        return gather_steps(shape) if shape.DP > 1 else []
    if dispatch is Dispatch.SEQUENCE_PARALLEL_GATHER:
        return sequence_parallel_gather_steps(shape)
    return all_to_all_steps(shape, load, fixed=dispatch is Dispatch.FIXED_ALL_TO_ALL)[0]


def sequence_parallel_legal(shape: DispatchShape) -> bool:
    """The sequence-parallel gather is legal in decode with DP > 1 when attention DP equals MLP DP
    (it owns the attention exit). Rows TP does not divide are padded to whole shares, which keeps
    the equal-chunk collective contract."""
    return shape.phase == "decode" and shape.DP > 1 and shape.attention_dp == shape.mlp_dp


def gates(dispatch: Dispatch, shape: DispatchShape, settings: ExpertSettings) -> List[dict]:
    """Launch blockers of ``dispatch`` on this mesh (empty = launchable) for every cross-DP form
    (DP > 1): outside disaggregated serving, and on the disaggregated PREFILL server unless the
    run-spec sets ``allow_prefill_wide_ep``. A group at a refused stride is not a blocker: its
    records carry vLLM Neuron's warning (``runtime_warning``)."""
    if not (dispatch.expert_parallel and shape.DP > 1):
        return []
    gate = FRAMEWORK["cross_dp_serving"]
    mode = str(settings.serving or "colocated")
    if mode != gate["equals"]:
        return [{"kind": "serving", "value": mode, "required": gate["equals"]}]
    if shape.phase == "prefill" and not settings.allow_prefill_wide_ep:
        prefill_gate = FRAMEWORK["cross_dp_prefill_server"]
        return [{"kind": "serving_role", "value": "kv_producer",
                 "required": prefill_gate["required"]}]
    return []


# =============================================================================================
# The per-cell dispatch record of one MoE FFN variant
# =============================================================================================


@dataclass
class MoeDispatch:
    """How one MoE FFN variant's tokens reach their experts in one cell: the route, the realization
    kept (its price and why it won), its steps and what they replace, the expert load and the rows
    per class."""

    variant: str
    route: str
    realization: str                      # Dispatch.value, or TP_ONLY
    phase: str
    layers: int
    pattern: str
    shape: DispatchShape
    load: Optional[ExpertLoad] = None
    steps: Tuple[Collective, ...] = ()
    replaces: Tuple[dict, ...] = ()
    output_lands_in_next_input: bool = False
    row_multipliers: Dict[str, float] = field(default_factory=dict)
    activation_rows: float = 1.0
    dispatch_hbm_bytes: float = 0.0
    launch: dict = field(default_factory=lambda: {"launchable": True, "blockers": []})
    collective_ms_per_layer: float = 0.0
    net_collective_ms_per_layer: float = 0.0
    selection: str = ""
    excluded: Dict[str, str] = field(default_factory=dict)   # realization -> why the runtime cannot run it

    def rows(self, cls: str) -> float:
        return float(self.row_multipliers.get(cls, 1.0))

    def summary(self) -> dict:
        out = {"variant": self.variant, "expert_route": self.route, "realization": self.realization,
               "pattern": self.pattern, "phase": self.phase, "moe_layers": self.layers,
               "collective_ms_per_layer": self.collective_ms_per_layer,
               "net_collective_ms_per_layer": self.net_collective_ms_per_layer,
               "selection": self.selection, "launch": dict(self.launch)}
        if self.load is not None:
            out["expert_load"] = self.load.as_dict()
        if self.excluded:
            out["excluded_realizations"] = dict(self.excluded)
        return out


def _tp_reduce(component: str, shape: DispatchShape, engines: int = 1) -> dict:
    """A component-output AllReduce over the (component) TP group that a realization replaces."""
    group = shape.mesh.component_tp(engines)
    return {"component": component, "operation": "all_reduce", "group": group.name,
            "group_size": group.size, "message_bytes": engines * shape.row_bytes}


def _steps_seconds(collectives: Sequence[Collective], hw) -> float:
    return sum(c.price(hw)["seconds"] * c.count_per_layer for c in collectives)


def _replaced_reduces(dispatch: Dispatch, shape: DispatchShape) -> Tuple[dict, ...]:
    """The TP AllReduces a realization stands in for: the FFN exit for the gather forms, the
    attention exit too for the sequence-parallel and all-to-all forms (decode)."""
    if dispatch is Dispatch.REPLICATED:
        return ()
    if dispatch.all_to_all:
        return (_tp_reduce("attention", shape, max(shape.attention_dp, 1)), _tp_reduce("ffn", shape))
    if dispatch is Dispatch.SEQUENCE_PARALLEL_GATHER:
        return (_tp_reduce("attention", shape), _tp_reduce("ffn", shape))
    return (_tp_reduce("ffn", shape),)


def _replaced_seconds(replaces: Sequence[dict], shape: DispatchShape, hw) -> float:
    """The price of the replaced AllReduces, each on its own (component) TP group."""
    mesh, total = shape.mesh, 0.0
    for entry in replaces:
        engines = max(int(round(entry["message_bytes"] / shape.row_bytes)), 1) if shape.row_bytes else 1
        total += price_collective(hw, "all_reduce", mesh.component_tp(engines), entry["message_bytes"])["seconds"]
    return total


def dispatch_shape(arch, cfg: ShardConfig, group, bs: int, seq_len: int, phase: str,
                   attention_dp: int = 1, mlp_dp: int = 1) -> DispatchShape:
    ep_degree, ep_tp = cfg.ep_grid() if cfg.ep_enabled else (1, cfg.TP)
    rows = seq_len * bs if phase == "prefill" else bs
    return DispatchShape(
        hidden=arch.hidden_size, dtype_bytes=arch.dtype_bytes,
        experts=group.num_experts(arch), top_k=group.experts_per_tok(arch),
        TP=cfg.TP, DP=cfg.DP, ep_degree=ep_degree, ep_tp=ep_tp, rows=rows, seq_len=seq_len,
        phase=phase, attention_dp=attention_dp, mlp_dp=mlp_dp)


def plan_dispatch(route: str, shape: DispatchShape, *, variant: str, layers: int,
                  settings: ExpertSettings, hw=None) -> MoeDispatch:
    """One MoE variant's dispatch record for an expert route: every legal realization is priced, net
    of the TP AllReduces it replaces, and the cheapest kept. A group at a refused stride is priced
    too, its records carrying vLLM Neuron's warning (``price_collective``). Under the ``vllm_neuron``
    policy the realizations a vLLM Neuron constraint forbids are removed first."""
    if route not in ROUTE_REALIZATIONS:
        raise ValueError(f"unknown expert route {route!r} (routes: {EXPERT_ROUTES})")
    platform = settings.platform
    decode = shape.phase == "decode"

    uniform = settings.traffic is None or getattr(settings.traffic, "uniform", False)

    def charge(tokens: int, partitions: int) -> ExpertLoad:
        """The routed load of one of ``partitions`` expert partitions over ``tokens`` rows (the rows the expert
        pool serves: the engine's rows, times DP under a cross-DP form), the same under both dispatch policies.
        Decode: the most-loaded partition under the run-spec's traffic case. Prefill: balanced routed work under
        uniform routing; under a histogram or a stated case the busiest partition too (static skew does not fade
        with the token count)."""
        return expert_load_for(tokens, shape.top_k, shape.experts, partitions,
                               balanced=settings.balanced_load or (not decode and uniform), traffic=settings.traffic)

    common = dict(variant=variant, route=route, phase=shape.phase, layers=layers, shape=shape)
    # the decode router runs inside the fused MoE kernel on the dispatched rows; a prefill router
    # scores the sequence-parallel slice
    local_router_rows = 1.0 if decode else 1.0 / shape.TP
    if route == "replicated":
        # experts replicated per engine; a component-DP route widens the rows and the intermediate
        # exactly like a dense MLP-DP route
        return MoeDispatch(realization=Dispatch.REPLICATED.value, pattern="replicated",
                           load=charge(shape.rows * max(shape.mlp_dp, 1), 1),
                           row_multipliers={"routed_experts": 1.0, "router": local_router_rows}, **common)
    if shape.DP <= 1 and (route == "gather" or not decode):
        # the expert grid lives inside one engine: nothing is gathered; the expert reduction is the
        # FFN output's TP AllReduce. The all-to-all route's prefill is the gather path.
        return MoeDispatch(realization=TP_ONLY, pattern=TP_ONLY, load=charge(shape.rows, shape.ep_degree),
                           row_multipliers={"routed_experts": 1.0, "router": local_router_rows}, **common)

    load = charge(shape.rows * shape.DP, shape.ep_degree)
    bodies: Dict[Dispatch, List[Collective]] = {}
    exchanges: Dict[Dispatch, dict] = {}
    excluded: Dict[str, str] = {}
    for realization in ROUTE_REALIZATIONS[route]:
        if not decode and route == "all_to_all":
            realization = Dispatch.GATHER                       # the all-to-all route's prefill is the gather path
        elif realization is Dispatch.SEQUENCE_PARALLEL_GATHER and not sequence_parallel_legal(shape):
            continue
        if settings.expert_dispatch_policy == "vllm_neuron" and forbidden_by_vllm_neuron(realization, platform, hw):
            continue
        if realization is Dispatch.ALL_TO_ALL:
            # the runtime's support for a variable all-to-all is irregular (aborts observed on trn2 LNC2 for 64-,
            # 32- and contiguous 16-rank groups, on trn3 LNC1 for 16 ranks one per chip): without a measured record
            # for this exact group it is taken not to run; the fixed-size form stays, so the route is never lost
            column = shape.mesh.ep()
            if not collective_record_exists(hw, "all_to_all_v", column.size,
                                            column.rank_stride(hw) if hw is not None else None):
                excluded[realization.value] = ("no measured AllToAllV record for this group; the runtime's support is "
                                               "irregular (aborts observed: trn2 32/64/contiguous 16, trn3 LNC1 16 "
                                               "one-per-chip)")
                continue
        if realization.all_to_all:
            bodies[realization], exchanges[realization] = all_to_all_steps(
                shape, load, fixed=realization is Dispatch.FIXED_ALL_TO_ALL)
        else:
            bodies[realization] = steps(realization, shape, load)
    if not bodies:
        raise ValueError(f"expert route {route!r}: no legal {shape.phase} realization for this cell")
    # Every legal realization is priced; the dispatch's groups are never the attention-DP group, so
    # a refused stride only puts vLLM Neuron's warning on the records (price_collective).
    priced = {name: _steps_seconds(body, hw) for name, body in bodies.items()}
    net = {name: priced[name] - _replaced_seconds(_replaced_reduces(name, shape), shape, hw) for name in bodies}
    chosen = min(net, key=net.get)
    blockers = gates(chosen, shape, settings)

    if chosen.all_to_all:
        exchange = exchanges[chosen]
        pattern = "fixed_all_to_all" if chosen is Dispatch.FIXED_ALL_TO_ALL else "all_to_all_v"
        activation_rows = exchange["received_max_partition"] / max(shape.rows, 1)
        buffers = (exchange["buffer_rows_send"] + exchange["buffer_rows_receive"]) * float(
            shape.hidden * shape.dtype_bytes)
    elif chosen is Dispatch.SEQUENCE_PARALLEL_GATHER:
        pattern, activation_rows = "cross_dp_rsag", float(shape.DP)
        buffers = 2.0 * shape.DP * shape.sp_row_bytes
    else:
        pattern = "cross_dp_allgather_allreduce" if decode else "cross_dp_prefill"
        activation_rows = float(shape.DP)
        buffers = 2.0 * shape.DP * shape.row_bytes
    return MoeDispatch(
        realization=chosen.value, pattern=pattern, load=load, steps=tuple(bodies[chosen]),
        replaces=_replaced_reduces(chosen, shape), output_lands_in_next_input=chosen.all_to_all,
        # the router runs where the rows are when the routing decision is needed: on the gathered rows under the
        # gather forms in decode (every rank routes the DP engines' rows it received), on the rank's own
        # sequence-parallel share under the all-to-all forms (the routing result IS the dispatch metadata, so it
        # precedes the exchange) and in prefill
        row_multipliers={"routed_experts": float(shape.DP),
                         "router": float(shape.DP) if decode and not chosen.all_to_all else 1.0 / shape.TP},
        activation_rows=activation_rows, dispatch_hbm_bytes=buffers,
        launch={"launchable": not blockers, "blockers": blockers},
        collective_ms_per_layer=priced[chosen] * 1e3, net_collective_ms_per_layer=net[chosen] * 1e3,
        selection=("only legal realization" if len(bodies) == 1
                   else "cheapest legal realization (net of the TP AllReduces it replaces)"),
        excluded=excluded, **common)


def moe_variants(arch) -> Dict[str, list]:
    """FFN variant label -> its layer groups, for the routed-expert variants only."""
    from planner.segments import _ffn_label
    out: Dict[str, list] = {}
    for group in arch.attn_groups:
        if group.num_experts(arch) > 0:
            out.setdefault(_ffn_label(arch, group), []).append(group)
    return out


def cell_dispatches(arch, hw, cfg: ShardConfig, routes, seq_len: int, bs: int, phase: str,
                    settings: Optional[ExpertSettings] = None) -> Dict[str, MoeDispatch]:
    """One dispatch record per MoE FFN variant of a cell. An explicit FFN route names its expert
    route; an implicit one uses the framework's default route for the mesh's EP setting."""
    settings = settings or default_expert_settings()
    routes = routes or {}
    adp = max([r.component_dp_size for r in routes.values() if r.component == "attention"] or [1])
    out: Dict[str, MoeDispatch] = {}
    for variant, groups in moe_variants(arch).items():
        route = routes.get(("ffn", variant))
        name = route.expert_route if route is not None and route.expert_route else default_route(cfg.ep_enabled)
        if (name in EXPERT_PARALLEL_ROUTES) != bool(cfg.ep_enabled):
            raise ValueError(
                f"ffn/{variant}: expert route {name!r} needs expert parallelism "
                f"{'on' if name in EXPERT_PARALLEL_ROUTES else 'off'}, the mesh has it "
                f"{'on' if cfg.ep_enabled else 'off'}")
        mdp = route.component_dp_size if route is not None else 1
        shape = dispatch_shape(arch, cfg, groups[0], bs, seq_len, phase, adp, mdp)
        out[variant] = plan_dispatch(name, shape, variant=variant, layers=sum(g.count for g in groups),
                                     settings=settings, hw=hw)
    return out


def sequence_parallel_stack(dispatches: Dict[str, MoeDispatch], phase: str) -> bool:
    """Whether the input embedding hands the decode stack sequence-parallel rows (an all-to-all
    dispatch's embedding exit)."""
    return phase == "decode" and any(
        d.realization in ALL_TO_ALL_REALIZATIONS for d in dispatches.values())
