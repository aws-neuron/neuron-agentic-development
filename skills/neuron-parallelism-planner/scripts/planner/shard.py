"""Section 2 -- sharding: the single owner of all parallelism divisors.

`divisor(cls, layer_type, cfg, regime)` answers "how many ranks share one copy of this
(class, type) piece?" -- per-device = aggregate / divisor. This is the ONLY layer that knows
TP/CP/DP/EP. It encodes, in one place (so the three §3 consumers cannot drift):

  - attention Q/O: full TP in every regime (vLLM Neuron DCP prefill keeps full-TP head sharding).
  - attention K/V weight: min(head_tp, n_kv) -- the replication ceiling.
  - dense MLP: full TP (framework-prescribed; EP re-groups only the routed experts -- §2.2).
  - routed experts: world = TP*DP  (= ep_degree * ep_tp), the only EP-sharded class; with EP
    across DP engines they run on the rows the expert dispatch delivers (``expert_dispatch_rows``).
  - embed / lm_head: full TP.
  - component activations: body inputs/outputs use the route-local row layout. Standard
    prefill uses an AllGather/ReduceScatter bracket; decode component DP uses vLLM
    Neuron's gathered-batch state and component TP-group AllReduce.
  - CP (cp_g): shards the KV cache by token in decode AND in DCP prefill (each DCP rank writes
    only its interleaved token shard); it never shards prefill compute: DCP prefill projects
    Q/K/V for all S tokens at full TP and attends the DCP-gathered query heads against the
    local KV shard, so per-rank attention FLOPs are unchanged. Capped types (sliding window)
    -> 1 (our convention, §2.1).

PP is deferred (§2 scope); ShardConfig has no PP field. n_kv per attention-type is supplied
by the caller from the segment's arch group (kept out of this module so it stays arch-free).

The placement model (bottom of the file) is the other half of sharding: WHERE a process group
sits on the node's chips. ``Mesh`` derives every group's shape (size, constant rank stride,
concurrent groups) from TP x DP (and the expert grid) the way vLLM Neuron's ``neuron_parallel_state`` builds them,
``span_class`` says whether the group is on one chip, contiguous across chips or one rank per
chip, and ``ranks_routable`` mirrors the runtime's refused-stride rule. Feasibility
(the refused-stride filter at the bottom of this module) and collective pricing
(entitlement_formulas.price_collective) both read
these shapes; nothing else derives rank sets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ShardConfig:
    """``ep_degree`` must divide the world; the model-dependent rules and the default degree
    ``cell`` gives an unset one live in ``planner.build`` (``resolve_ep_config``)."""

    TP: int
    CP: int = 1
    DP: int = 1
    ep_enabled: bool = False
    ep_degree: Optional[int] = None   # expert-dim split; None => full EP (= world)

    def __post_init__(self):
        if self.ep_degree is not None:
            degree = int(self.ep_degree)
            if degree < 1 or self.world % degree:
                raise ValueError(
                    f"ep_degree {self.ep_degree} must be a positive divisor of the world "
                    f"TP*DP = {self.world} (ep_tp = world / ep_degree must be an integer)")

    @property
    def world(self) -> int:
        return self.TP * self.DP

    @property
    def cross_dp_ep(self) -> bool:
        """EP spans the DP engines: vLLM Neuron's cross-DP expert dispatch/combine is live."""
        return bool(self.ep_enabled) and self.DP > 1

    def ep_grid(self) -> tuple[int, int]:
        """(ep_degree, ep_tp) with ep_degree*ep_tp == world. Full EP => (world, 1)."""
        w = self.world
        ep_deg = w if self.ep_degree is None else int(self.ep_degree)
        ep_tp = max(w // max(ep_deg, 1), 1)
        return ep_deg, ep_tp


# regime is "decode" | "prefill" | "prefill_dcp" (a prefill cell at DCP > 1)
Regime = str


def head_tp(cfg: ShardConfig, regime: Regime) -> int:
    """The head-shard-axis size for attention weights: full TP in every regime. vLLM Neuron's
    DCP prefill projects Q/K/V at full-TP head sharding, the same scheme as DCP decode."""
    return cfg.TP


def head_divisor(cfg: ShardConfig, regime: Regime, n_heads: int) -> int:
    """Ranks sharing a head-partitioned width, capped when heads replicate."""
    return max(min(head_tp(cfg, regime), max(int(n_heads), 1)), 1)


def expert_tp(cfg: ShardConfig) -> int:
    """Tensor-parallel degree inside one local routed expert."""
    return cfg.ep_grid()[1] if cfg.ep_enabled else cfg.TP


def activation_width_divisor(
        axis: str, cfg: ShardConfig, regime: Regime, n_heads: int = 0) -> int:
    """Divisor for one activation width axis.

    Activation ownership is expressed semantically by the caller; all TP/CP/EP
    arithmetic remains here:

      - ``hidden`` / ``replicated``: full hidden/latent width on every rank;
      - ``heads``: a query/key/value head width, capped at ``n_heads``;
      - ``tensor_parallel`` / ``vocab``: the ordinary TP axis;
      - ``expert_tensor_parallel``: the TP axis within a local routed expert.
    """
    if axis in ("hidden", "replicated"):
        return 1
    if axis == "heads":
        if n_heads <= 0:
            raise ValueError("heads activation axis requires n_heads > 0")
        return head_divisor(cfg, regime, n_heads)
    if axis in ("tensor_parallel", "vocab"):
        return cfg.TP
    if axis == "expert_tensor_parallel":
        return expert_tp(cfg)
    raise KeyError("unknown activation sharding axis %r" % axis)


def activation_row_divisor(layout: str, cfg: ShardConfig, regime: Regime) -> int:
    """Divisor for the row axis of a component-boundary activation.

    The component graph declares the tensor's semantic layout; this function owns
    the TP/CP arithmetic:

      - ``attention_body``: the gathered attention input and pre-output-collective
        partial. Standard and DCP prefill have all rows; decode has the route's
        gathered batch.
      - ``ffn_body``: the gathered FFN input and pre-output-collective partial,
        with the route's gathered rows on every component TP rank.
      - ``sampled``: selected rows gathered for the final lm_head.

    Sequence-parallel bridges and decode ``_dp_transition`` communication are
    outside the body-only component floor and are priced separately.
    """
    if layout == "attention_body":
        # DCP prefill attends all S query rows on every rank (Q is gathered across the DCP
        # group by head, not split by token), so the body keeps the full row count.
        return 1
    if layout in ("ffn_body", "sampled"):
        return 1
    raise KeyError("unknown activation row layout %r" % layout)


def expert_dispatch_rows(cls: str, cfg: ShardConfig, regime: Regime) -> float:
    """Rows a rank processes for this class per row the engine owns under the gather dispatch
    (the fallback without a ``planner.expert_dispatch`` record): with EP across DP engines the
    routed experts, and the decode router fused into their kernel, run on DP x the engine's rows;
    a prefill router scores the sequence-parallel slice (1 / TP); every other class runs on the
    engine's own rows."""
    if cls == "router" and regime in ("prefill", "prefill_dcp"):
        return 1.0 / max(cfg.TP, 1)
    if not cfg.cross_dp_ep:
        return 1
    if cls == "routed_experts":
        return cfg.DP
    if cls == "router" and regime == "decode":
        return cfg.DP
    return 1


def routed_expert_activation_multiplier(cfg: ShardConfig, active_experts: int,
                                        rows: Optional[float] = None) -> float:
    """Average active expert invocations resident on one rank per row the engine owns: the rows
    the dispatch delivers (``rows``, else ``expert_dispatch_rows``) x active_experts / ep_degree."""
    if not cfg.ep_enabled:
        return float(active_experts)
    ep_degree, _ep_tp = cfg.ep_grid()
    if rows is None:
        rows = expert_dispatch_rows("routed_experts", cfg, "decode")
    return float(active_experts) * rows / ep_degree


def cp_g(
    cfg: ShardConfig,
    regime: Regime,
    cap: Optional[int],
    n_kv: int,
    is_mla: bool,
) -> int:
    """Effective CP for an attention-type's sequence (KV cache / prefill token compute).

      - capped (sliding-window) type -> 1 (constant cache; our convention, §2.1).
      - standard prefill -> 1 (whole-prompt KV at full TP, cache not CP-sharded).
      - decode / prefill-DCP -> min(CP, TP // n_kv), the replication CP reclaims (MLA: n_kv=1).
        In prefill-DCP this divides only the KV cache (the rank's interleaved token shard),
        never the attention FLOPs (``flop_divisor``).
    """
    if cap is not None:
        return 1
    if regime == "prefill":
        return 1
    nkv = 1 if is_mla else max(n_kv, 1)
    return min(cfg.CP, max(cfg.TP // nkv, 1))


def weight_divisor(
    cls: str,
    cfg: ShardConfig,
    regime: Regime,
    n_kv: int = 0,
    is_mla: bool = False,
) -> int:
    """Per-device WEIGHT divisor for a class (§2.1/§2.2)."""
    if cls == "attn_qo":
        return head_tp(cfg, regime)
    if cls == "attn_kv":
        nkv = 1 if is_mla else max(n_kv, 1)
        return head_divisor(cfg, regime, nkv)
    if cls == "dense_mlp":
        return cfg.TP                       # framework-prescribed full TP (§2.2)
    if cls == "routed_experts":
        return cfg.world if cfg.ep_enabled else cfg.TP
    if cls == "router":
        # REPLICATED on every rank, not sharded -- VERIFIED against the Neuron stack, not
        # assumed. NeuronxDistributed modules/moe/routing.py builds the gate as a plain
        #     self.linear_router = torch.nn.Linear(hidden_size, num_experts, ...)
        # (not a Column/RowParallelLinear, though that module imports parallel_layers for other
        # purposes), and get_router_logits() returns all `num_experts` logits per rank with no
        # expert-dim all-gather and no hidden-dim all-reduce -- either of which a sharded gate
        # would require before top-k. The Mantle/Pumice kernel path agrees: router_weights is
        # [H, E_global] while the expert MLPs are sliced to E_local under EP.
        # Consequence: the router does NOT shrink with TP, so its share of per-device FFN
        # weight GROWS with TP (~1.5% of routed-FFN weight at TP=32 on gemma-4-26B-A4B) and is
        # linear in num_experts.
        return 1
    if cls == "embed":
        return cfg.TP
    raise KeyError(f"unknown weight class {cls!r}")


def kv_cache_divisor(
    cfg: ShardConfig,
    regime: Regime,
    cap: Optional[int],
    n_kv: int,
    is_mla: bool,
) -> int:
    """Per-device KV-CACHE divisor: head divisor x sequence (CP) divisor (§2.1).

    head divisor = min(head_tp, n_kv) with head_tp = TP in every regime; sequence divisor =
    cp_g (1 in standard prefill; the DCP degree in decode and DCP prefill).
    """
    nkv = 1 if is_mla else max(n_kv, 1)
    head_div = head_divisor(cfg, regime, nkv)
    return head_div * cp_g(cfg, regime, cap, n_kv, is_mla)


def flop_divisor(
    cls: str,
    cfg: ShardConfig,
    regime: Regime,
    cap: Optional[int] = None,
    n_kv: int = 0,
    is_mla: bool = False,
) -> int:
    """Per-device FLOP divisor (§2.3): the class's weight divisor. attn_score borrows
    attn_qo's divisor.

    No prefill regime splits attention work by token. Standard prefill runs every row at
    full TP. vLLM Neuron's DCP prefill projects Q/K/V for all S tokens at full TP, then
    gathers the query heads across the DCP group and attends them against the rank's
    1/DCP KV shard: (heads/TP x DCP) x S x (S/DCP) = the standard (heads/TP) x S x S.
    ``cap`` is kept for the call contract (the KV-cache divisor reads it).
    """
    wclass = "attn_qo" if cls == "attn_score" else cls
    return weight_divisor(
        wclass, cfg, regime, n_kv=n_kv, is_mla=is_mla)


# --- placement: process groups on the rank grid ---------------------------------------------
#
# Rank ids are assigned chip by chip (``neuroncores_per_chip / lnc`` logical ranks per chip,
# from the hardware file), so every process group has a physical shape: how many ranks, at what constant stride,
# spanning which chips. The same shape decides whether the runtime can route the group
# (vLLM Neuron ``neuron_parallel_state._trn2_group_shape_is_supported``) and which collective
# record prices it. This section is the only place rank sets are derived; feasibility and
# pricing both read it. ``hw.runtime_constraints`` (references/trn2_runtime_constraints.json)
# supplies the refused strides; without it every group is assumed
# routable and the span is unknown.

SPAN_ON_CHIP = "on_chip"                    # all ranks on one chip
SPAN_CONTIGUOUS = "contiguous"              # consecutive ranks over several chips
SPAN_ONE_RANK_PER_CHIP = "one_rank_per_chip"  # strided, one rank on each spanned chip
SPAN_CROSS_CHIP = "cross_chip"              # any other multi-chip shape


def constant_stride(ranks) -> Optional[int]:
    """The constant rank stride of a group, or None when it varies (1 for a single rank)."""
    ranks = list(ranks)
    if len(ranks) < 2:
        return 1
    stride = ranks[1] - ranks[0]
    for a, b in zip(ranks, ranks[1:]):
        if b - a != stride:
            return None
    return stride


def logical_cores_per_device(hw) -> Optional[int]:
    """Logical ranks per chip, ``neuroncores_per_chip / lnc``; None when the hardware file does not
    state its NeuronCores per chip."""
    cores, lnc = getattr(hw, "neuroncores_per_chip", None), getattr(hw, "lnc", None)
    if cores and lnc:
        return max(int(cores) // int(lnc), 1)
    return None


def refused_strides(hw) -> frozenset:
    """Cross-chip strides the runtime refuses at this LNC degree (empty => none known)."""
    constraints = getattr(hw, "runtime_constraints", None)
    if not constraints or not getattr(hw, "lnc", None):
        return frozenset()
    table = constraints.get("refused_rank_group_strides_by_lnc", {})
    return frozenset(table.get(str(int(hw.lnc)), ()))


def ranks_routable(ranks, hw) -> bool:
    """Mirror of vLLM Neuron's refused-stride rule: a group spanning more than one chip at a
    refused constant stride aborts at NEFF load. True without constraints, for one rank, for a
    varying stride, and for a group confined to one chip."""
    cores = logical_cores_per_device(hw)
    ordered = sorted(int(r) for r in ranks)
    # Without the chip geometry (neuroncores_per_chip, lnc) no group can be placed: the constraints
    # apply to nothing and every group is routable (the loader warned; constraints_summary says so).
    if cores is None or len(ordered) < 2:
        return True
    stride = constant_stride(ordered)
    if stride is None:
        return True
    if ordered[0] // cores == ordered[-1] // cores:
        return True
    return stride not in refused_strides(hw)


def refused_shape_warning(name, ranks, hw) -> Optional[str]:
    """The warning vLLM Neuron logs for a group whose shape the trn2 sweep measured as refused
    (``neuron_parallel_state._check_group_shapes``), None for a group it does not warn about.
    The planner carries it on the priced record (``runtime_warning``); only a swept group
    (attention DP, encoder DP) is refused outright, as vLLM raises for those."""
    ordered = sorted(int(r) for r in ranks)
    if ranks_routable(ordered, hw):
        return None
    lnc = int(getattr(hw, "lnc", 0) or 0)
    cores = logical_cores_per_device(hw)
    return (f"Process group {name!r} has the ranks {ordered} and a stride of {constant_stride(ordered)}: "
            f"measured on trn2 LNC2, groups of this shape aborted at first execution "
            f"(nccom-test, sizes 2/4/8, AG/RS/AR; the sweep behind vLLM Neuron's _REFUSED_STRIDES_BY_LNC "
            f"at LNC {lnc}, {cores} logical cores per device; working strides: 1, "
            f"{'4 or 16' if lnc == 2 else '8 or 32'}). vLLM Neuron logs a warning for this group and "
            "launches; it raises only for the attention-DP and encoder-DP groups.")


def span_class(ranks, hw) -> Optional[str]:
    """Physical span of a rank set (one of the SPAN_* constants), None without constraints."""
    cores = logical_cores_per_device(hw)
    ordered = sorted(int(r) for r in ranks)
    if cores is None or not ordered:
        return None
    chips = [r // cores for r in ordered]
    if chips[0] == chips[-1]:
        return SPAN_ON_CHIP
    if len(set(chips)) == len(chips):
        return SPAN_ONE_RANK_PER_CHIP
    if constant_stride(ordered) == 1:
        return SPAN_CONTIGUOUS
    return SPAN_CROSS_CHIP


# vLLM Neuron replaces the canonical 2-D mesh by this one when 64 ranks split into rows of 8: the
# EP-TP rows and EP columns of an expert grid of 8 partitions of 8 ranks
# (neuron_parallel_state._build_2d_mesh, vllm-neuron a7ac30a6), unless VLLM_NEURON_SWITCH_CC is
# set. Its TODO derives that switch from the instance type, so the planner applies the mesh on
# the trn2 torus only. Rows hold two chips' ranks, columns one rank on each of 8 chips.
TRN2_8X8_MESH = (
    (0, 1, 2, 3, 12, 13, 14, 15),
    (4, 5, 6, 7, 8, 9, 10, 11),
    (16, 17, 18, 19, 28, 29, 30, 31),
    (20, 21, 22, 23, 24, 25, 26, 27),
    (32, 33, 34, 35, 44, 45, 46, 47),
    (36, 37, 38, 39, 40, 41, 42, 43),
    (48, 49, 50, 51, 60, 61, 62, 63),
    (52, 53, 54, 55, 56, 57, 58, 59),
)
MESH_8X8_ROW, MESH_8X8_COLUMN = "trn2_8x8_row", "trn2_8x8_column"


def hw_topology(hw) -> str:
    """The hardware file's fabric label (``topology``: ``torus`` on trn2, ``switched`` on trn3), lower-cased;
    "" when absent. Every fabric-dependent rule reads it through here, so an absent label matches no fabric."""
    return str(getattr(hw, "topology", "") or "").lower() if hw is not None else ""


def uses_trn2_8x8_mesh(hw) -> bool:
    """True on the trn2 torus, where vLLM Neuron builds 64-rank, 8-wide 2-D meshes as
    ``TRN2_8X8_MESH``."""
    return hw_topology(hw) == "torus"


@dataclass(frozen=True)
class Group:
    """One process-group shape: role name, size, constant rank stride, and how many such
    groups the mesh runs concurrently (they share the chip-to-chip links). ``swept`` marks a
    group vLLM Neuron's parallel state RAISES for when its shape is refused (its
    ``_SWEPT_GROUP_NAMES``: the attention-DP and encoder-DP groups); for every other group it
    only logs a warning and launches. ``layout`` names a row or column of ``TRN2_8X8_MESH``, the
    ranks the group has on the trn2 torus."""

    name: str
    size: int
    stride: int = 1
    count: int = 1
    swept: bool = False
    layout: str = ""

    def ranks(self, first: int = 0) -> tuple:
        """Global ranks of the canonical group whose lowest rank is ``first``."""
        return tuple(first + i * self.stride for i in range(self.size))

    def members(self, hw) -> tuple:
        """The ranks of the group holding rank 0 on this hardware: a row or column of
        ``TRN2_8X8_MESH`` on the trn2 torus when ``layout`` names one, else the canonical group."""
        if self.layout and uses_trn2_8x8_mesh(hw):
            if self.layout == MESH_8X8_ROW:
                return TRN2_8X8_MESH[0]
            return tuple(row[0] for row in TRN2_8X8_MESH)
        return self.ranks()

    def rank_stride(self, hw) -> Optional[int]:
        """The group's constant rank stride on this hardware; None when it varies (the 8x8 mesh)."""
        return constant_stride(self.members(hw))

    def runtime_warning(self, hw) -> Optional[str]:
        """vLLM Neuron's warning for this group when the sweep measured its shape as refused
        (``neuron_parallel_state._check_group_shapes``), else None."""
        return refused_shape_warning(self.name, self.members(hw), hw)

    def span(self, hw) -> Optional[str]:
        return span_class(self.members(hw), hw)

    def routable(self, hw) -> bool:
        return ranks_routable(self.members(hw), hw)

    def as_dict(self) -> dict:
        out = {"process_group": self.name, "group_size": self.size,
               "group_rank_stride": self.stride}
        if self.layout:
            out["layout"] = self.layout
        return out


@dataclass(frozen=True)
class Mesh:
    """The rank grid of one serving instance: DP engines of TP consecutive ranks, plus the
    expert grid (``ep_degree`` EP partitions of ``ep_tp`` ranks; 0 when EP is off).

    Group shapes follow vLLM Neuron's ``neuron_parallel_state``: the engine TP group is
    contiguous, DP columns take one rank per engine (stride TP), component-TP supergroups are
    contiguous runs of whole engines, EP columns take one rank per partition (stride ep_tp).
    """

    TP: int
    DP: int = 1
    ep_degree: int = 0
    ep_tp: int = 0

    @classmethod
    def from_shard_config(cls, cfg: "ShardConfig") -> "Mesh":
        if cfg.ep_enabled:
            degree, ep_tp = cfg.ep_grid()
            return cls(TP=cfg.TP, DP=cfg.DP, ep_degree=degree, ep_tp=ep_tp)
        return cls(TP=cfg.TP, DP=cfg.DP)

    @property
    def world(self) -> int:
        return self.TP * self.DP

    def tp(self) -> Group:
        return Group("tp", self.TP, 1, count=self.DP)

    def dp_column(self, engines: int, swept: bool = False) -> Group:
        """A DP column over ``engines`` consecutive engines (one rank per engine, stride TP).
        ``engines == DP`` is vLLM's ``dp`` group. ``swept``: the attention-DP column, the one
        vLLM Neuron refuses to build at a refused stride (every other column only warns)."""
        name = "dp" if engines == self.DP else "component_dp"
        return Group(name, engines, self.TP, count=self.TP * max(self.DP // max(engines, 1), 1),
                     swept=swept)

    def component_tp(self, engines: int) -> Group:
        """The TP group widened over ``engines`` consecutive engines (contiguous ranks).
        ``engines == 1`` is the engine TP group and ``engines == DP`` the world."""
        if engines <= 1:
            return self.tp()
        if engines == self.DP:
            return self.world_group()
        return Group("component_tp", self.TP * engines, 1, count=max(self.DP // engines, 1))

    def world_group(self) -> Group:
        return Group("world", self.world, 1)

    def _mesh_8x8(self) -> bool:
        """The expert grid is 8 partitions of 8 ranks on 64 ranks (vLLM Neuron's 8x8 mesh case)."""
        return self.world == 64 and self.ep_degree == 8 and self.ep_tp == 8

    def ep(self) -> Group:
        """An EP column of the expert grid: one rank from each EP partition (stride ep_tp; a
        column of ``TRN2_8X8_MESH`` on the trn2 torus for 8 x 8 on 64 ranks)."""
        return Group("ep", max(self.ep_degree, 1), max(self.ep_tp, 1), count=max(self.ep_tp, 1),
                     layout=MESH_8X8_COLUMN if self._mesh_8x8() else "")

    def ep_tp_group(self) -> Group:
        """One EP partition's ranks (contiguous; a row of ``TRN2_8X8_MESH`` on the trn2 torus
        for 8 x 8 on 64 ranks)."""
        return Group("ep_tp", max(self.ep_tp, 1), 1, count=max(self.ep_degree, 1),
                     layout=MESH_8X8_ROW if self._mesh_8x8() else "")

    def ratio_group(self, ratio: int, target_dp: int = 1) -> Group:
        """The ranks that hold the same position in ``ratio`` adjacent sub-supergroups (the hierarchical
        narrowing ReduceScatter's group). A sub-supergroup is ``TP x target_dp`` consecutive ranks (the
        component-TP group of the narrowed layout), so the stride is that width: TP for a narrowing to DP 1,
        ``TP x target_dp`` otherwise (DP4 -> DP2 at TP4 scatters over ranks 0 and 8, stride 8). The world
        runs ``world / ratio`` such groups at once."""
        width = self.TP * max(target_dp, 1)
        return Group("component_dp_ratio", ratio, width,
                     count=max(self.TP * self.DP // max(ratio, 1), 1))

    def groups(self) -> dict:
        """Every role's group shape, for reports."""
        out = {"tp": self.tp(), "dp": self.dp_column(self.DP), "world": self.world_group()}
        if self.ep_degree:
            out["ep"] = self.ep()
            out["ep_tp"] = self.ep_tp_group()
        return out


# --- launch feasibility: exactly what vLLM Neuron's parallel state raises on --------------------
#
# vLLM Neuron checks every process group's shape against the trn2 sweep's refused strides
# (``neuron_parallel_state._check_group_shapes``) but RAISES only for the groups in its
# ``_SWEPT_GROUP_NAMES`` (attention DP, encoder DP); for every other group -- MLP DP and the
# other component-DP columns, the DP gather of an expert dispatch, EP columns, DCP groups -- it
# logs a warning and launches. The planner refuses two kinds of group at a refused stride: an
# attention-DP degree whose column (stride TP) vLLM Neuron raises for, and, by default, an MLP-DP
# degree whose column vLLM Neuron only warns about but which aborts at the first decode warmup on
# hardware (run-spec ``allow_refused_stride_mlp_dp: true`` prices it with the warning instead).
# Each refused degree leaves the sweep with its reason. Every other group at a refused stride is
# priced normally and its record carries vLLM Neuron's warning (``runtime_warning``). Without
# ``hw.runtime_constraints`` every group is routable and the reports say so.

# the component names whose DP group vLLM Neuron raises for (``_SWEPT_GROUP_NAMES``)
SWEPT_COMPONENTS = ("attention", "encoder")
# the component whose DP column vLLM Neuron only warns about but which aborts at the first decode
# warmup at a refused stride, so the planner refuses it unless the run-spec allows it
WARNED_ABORTING_COMPONENTS = ("ffn",)


def dp_column_infeasibility(hw, TP: int, degree: int, component: str = "attention",
                            refuse_warned: bool = True) -> Optional[str]:
    """Why ``component``'s DP column of ``degree`` engines at this TP cannot launch, or None.

    Refused: an attention-DP (or encoder-DP) column at a refused stride, the groups vLLM Neuron
    raises for; and, unless ``refuse_warned`` is False, an MLP-DP column at a refused stride, which
    vLLM Neuron only warns about but which aborts at the first decode warmup. Every column of the
    mesh has the same stride (TP) and chip span, so the first decides."""
    raises = component in SWEPT_COMPONENTS
    aborts = refuse_warned and component in WARNED_ABORTING_COMPONENTS
    if not (raises or aborts):
        return None
    if degree <= 1 or Mesh(TP=TP, DP=degree).dp_column(degree, swept=True).routable(hw):
        return None
    refused = ", ".join(str(v) for v in sorted(refused_strides(hw)))
    if raises:
        return (f"{component}-DP column stride {TP} ({degree} ranks across devices) is refused by the "
                f"Trn2 runtime at LNC{hw.lnc} (refused strides: {refused}); vLLM Neuron's parallel state "
                f"raises for this group")
    return (f"{'MLP' if component == 'ffn' else component}-DP column stride {TP} ({degree} ranks across "
            f"devices) is at a refused stride on the Trn2 runtime at LNC{hw.lnc} (refused strides: "
            f"{refused}); vLLM Neuron only warns for this group, but it aborts at the first decode "
            f"warmup on hardware (run-spec allow_refused_stride_mlp_dp lifts this)")


def refuses_warned_component_dp(bundle) -> bool:
    """Whether the planner refuses MLP-DP columns at a refused stride (default) rather than pricing
    them with vLLM Neuron's warning (run-spec ``allow_refused_stride_mlp_dp: true``)."""
    raw = getattr(bundle, "raw", None) or {}
    return not bool(raw.get("allow_refused_stride_mlp_dp", False))


def component_dp_infeasibility(bundle, TP: int, degree: int, component: str = "attention") -> Optional[str]:
    """Why ``component``'s component-DP group of ``degree`` at this TP cannot launch, or None
    (``dp_column_infeasibility``: attention DP, and MLP DP unless the run-spec allows it)."""
    return dp_column_infeasibility(bundle.hw, TP, degree, component,
                                   refuse_warned=refuses_warned_component_dp(bundle))


def constraints_summary(hw) -> dict:
    """What the reports print about the loaded runtime constraints."""
    constraints = getattr(hw, "runtime_constraints", None)
    if not constraints:
        return {"loaded": False,
                "note": ("No runtime_constraints loaded: every TP x DP mesh and component-DP degree is "
                         "assumed routable. Point the hardware JSON or run-spec at "
                         "references/trn2_runtime_constraints.json to filter Trn2 refused strides.")}
    cores = logical_cores_per_device(hw)
    return {"loaded": True,
            "applied": cores is not None,
            "source": constraints.get("source"),
            "lnc": getattr(hw, "lnc", None),
            "logical_cores_per_device": cores,
            "refused_dp_column_strides": sorted(refused_strides(hw)),
            **({} if cores is not None else {"note": (
                "The hardware file has no neuroncores_per_chip/lnc, so no rank group can be placed on chips: "
                "the constraints apply to nothing and every group is taken as routable.")}),
            "rule": ("The planner refuses what vLLM Neuron's parallel state raises on (an attention-DP or "
                     "encoder-DP group spanning more than one device at a refused constant stride; a DP "
                     "column has stride TP) and, by default, an MLP-DP column at a refused stride, which "
                     "vLLM Neuron only warns about but which aborts at the first decode warmup on hardware "
                     "(run-spec allow_refused_stride_mlp_dp restores pricing it). Every other group at a "
                     "refused stride (the DP gather of an expert dispatch, EP columns, DCP groups) is "
                     "priced and carries the same warning vLLM logs "
                     "(runtime_warning). A variable all-to-all is offered only on a group with a measured "
                     "all_to_all_v record for its exact shape (the runtime supports it irregularly); the "
                     "fixed-size form is not limited.")}
