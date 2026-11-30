"""Explicit execution routes for component-aware parallelism planning.

The component-DP contract in this file follows the vLLM Neuron ``neuron-staging``
implementation. A component DP size widens that component's TP group to
``TP * component_dp_size``. Decode tensors move between component DP gathered
states through the same ``_dp_transition`` state machine as vLLM Neuron.
The current framework also exposes one graph-wide DCP setting, so all attention
variants in a launchable route set must use the same context degree.

This module owns route identity, route feasibility, and route communication. The
cost engine still owns arithmetic and HBM calculations. Every collective a route issues
is priced on the process group that runs it (``planner.shard.Mesh`` / ``Group``: size,
constant rank stride, concurrent groups, span on the node) through
``entitlement_formulas.price_collective``, so a DP column, a DCP group and a TP group each
meet their own measured record (operation, group size, stride) when the hardware file carries
one and the analytical ring model otherwise; only a swept group (attention DP) at a refused
stride is never priced, every other group is priced and warned.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from collections import defaultdict
from typing import Dict, Iterable, Mapping, Optional, Tuple

from entitlement_formulas import ALL_GATHER_SLICE, NATIVE_ALL_TO_ALL, price_collective
from planner.expert_dispatch import (
    ALL_TO_ALL_REALIZATIONS,
    EP_ALL_GATHERS,
    EP_ALL_TO_ALLS,
    EP_REDUCE_SCATTERS,
    EXPERT_PARALLEL_ROUTES,
    EXPERT_ROUTES,
    FRAMEWORK,
    Dispatch,
    ExpertSettings,
    TP_ONLY,
    cell_dispatches,
    default_expert_settings,
    default_route,
    dispatch_shape,
    expert_routes,
    mlp_dp_policy,
    model_input_steps,
    plan_dispatch,
    restore_steps,
    sequence_parallel_stack,
)
from planner.segments import _attn_type_label, _ffn_label
from planner.shard import Group, Mesh, ShardConfig


LOCAL = "local"
DCP_PREFILL_Q_GATHER_PARTIAL_MERGE = "dcp_prefill_q_gather_partial_merge"
DCP_DECODE_Q_GATHER_LSE_MERGE = "dcp_decode_q_gather_lse_merge"
ATTENTION_DP_NONE = "none"
ATTENTION_DP_Q_ONLY_A2A = "attention_dp_q_only_a2a"
ATTENTION_DP_QKV_A2A = "attention_dp_qkv_a2a"

ATTENTION_DP_Q_ALL_TO_ALL = "attention_dp_q_all_to_all"
ATTENTION_DP_K_ALL_TO_ALL = "attention_dp_k_all_to_all"
ATTENTION_DP_V_ALL_TO_ALL = "attention_dp_v_all_to_all"
ATTENTION_DP_OUTPUT_ALL_TO_ALL = "attention_dp_output_all_to_all"
ATTENTION_DP_TRN2_ALL_GATHER_FALLBACK = "trn2_all_gather_then_local_slice"
ATTENTION_DP_NATIVE_ALL_TO_ALL = "native_all_to_all"
DCP_OUTPUT_ALL_TO_ALL = "all_to_all_output"
DCP_OUTPUT_REDUCE_SCATTER = "reduce_scatter_output"
COMPONENT_TP_ALL_REDUCE = "component_tp_all_reduce"
DP_TRANSITION_ALL_GATHER = "dp_transition_all_gather"
MLP_DP_OUTPUT_REDUCE_SCATTER = "mlp_dp_output_reduce_scatter"
VLLM_NEURON_LAYOUT_PRESERVING = "vllm_neuron_layout_preserving"
IDEAL_SINGLE_ALL_REDUCE = "ideal_single_all_reduce"

RouteKey = Tuple[str, str]
SUPPORTED_COMPONENTS = ("attention", "ffn", "lm_head")


def _attention_dp_size(routes: Mapping[RouteKey, ComponentRoute]) -> int:
    sizes = {
        route.component_dp_size
        for route in routes.values()
        if route.component == "attention"
    }
    return max(sizes) if sizes else 1


@dataclass(frozen=True)
class ComponentRoute:
    """One explicit algorithm and sharding choice for a component variant."""

    component: str
    variant: str
    phase: str
    context_degree: int = 1
    algorithm: str = LOCAL
    implementation_provenance: str = "planner-route-library-v2"
    component_dp_size: int = 1
    attention_dp_algorithm: str = ATTENTION_DP_NONE
    # MoE FFN routes only: the expert route (replicated | gather | all_to_all) whose dispatch
    # realizes this FFN's boundary (planner.expert_dispatch). Empty for every other route.
    expert_route: str = ""

    @classmethod
    def from_dict(cls, value: dict) -> "ComponentRoute":
        """Reconstruct the canonical route serialized in planner candidates."""
        return cls(
            component=value["component"],
            variant=value.get("component_variant") or "",
            phase=value.get("phase", "decode"),
            context_degree=value.get("context_degree", 1),
            algorithm=value.get("algorithm", LOCAL),
            implementation_provenance=value.get(
                "implementation_provenance",
                "planner-route-library-v2",
            ),
            component_dp_size=value.get("component_dp_size", 1),
            attention_dp_algorithm=value.get(
                "attention_dp_algorithm", ATTENTION_DP_NONE),
            expert_route=value.get("expert_route") or "",
        )

    @property
    def key(self) -> RouteKey:
        return self.component, self.variant

    @property
    def component_id(self) -> str:
        return f"{self.component}/{self.variant}" if self.variant else self.component

    @property
    def cache_layout(self) -> str:
        if self.component != "attention":
            return "not_applicable"
        return "replicated_tokens" if self.context_degree == 1 else "block_cyclic_tokens"

    @property
    def internal_collective_names(self) -> Tuple[str, ...]:
        names = []
        if self.component == "attention" and self.component_dp_size > 1:
            names.append(ATTENTION_DP_Q_ALL_TO_ALL)
            if self.attention_dp_algorithm == ATTENTION_DP_QKV_A2A:
                names.extend((
                    ATTENTION_DP_K_ALL_TO_ALL,
                    ATTENTION_DP_V_ALL_TO_ALL,
                ))
            names.append(ATTENTION_DP_OUTPUT_ALL_TO_ALL)
        if self.component in ("attention", "ffn"):
            names.append(COMPONENT_TP_ALL_REDUCE)
        if self.algorithm == LOCAL:
            return tuple(names)
        if self.component == "attention" and self.algorithm in (
                DCP_PREFILL_Q_GATHER_PARTIAL_MERGE,
                DCP_DECODE_Q_GATHER_LSE_MERGE):
            output_collective = (
                DCP_OUTPUT_ALL_TO_ALL
                if (
                    self.phase == "decode"
                    and self.context_degree >= 4
                    and self.component_dp_size == 1
                )
                else DCP_OUTPUT_REDUCE_SCATTER
            )
            names.extend(("all_gather_q", "all_gather_lse", output_collective))
            return tuple(names)
        raise ValueError(f"unknown route algorithm {self.algorithm!r}")

    @property
    def output_collective_names(self) -> Tuple[str, ...]:
        """Possible output operations; the next input layout picks the route."""
        if self.component not in ("attention", "ffn"):
            return ()
        names = [COMPONENT_TP_ALL_REDUCE]
        if self.component == "ffn" and self.component_dp_size > 1:
            names.append(MLP_DP_OUTPUT_REDUCE_SCATTER)
        return tuple(names)

    @property
    def expert_parallel_moe(self) -> bool:
        """An MoE FFN route whose experts shard over the expert grid (EP on): its boundary is the
        dispatch's (planner.expert_dispatch), and ``mlp_dp_size`` stays the framework's own setting."""
        return self.component == "ffn" and self.expert_route in EXPERT_PARALLEL_ROUTES

    @property
    def component_dp_widens(self) -> bool:
        """Whether component DP widens this route's TP group and rows (not for an expert-parallel
        MoE route, whose expert grid is fixed by the mesh)."""
        return self.component_dp_size > 1 and not self.expert_parallel_moe

    def effective_tp(self, common: ShardConfig) -> int:
        if self.expert_parallel_moe:
            return common.TP
        return common.TP * self.component_dp_size

    def effective_dp(self, common: ShardConfig) -> int:
        if self.expert_parallel_moe:
            return common.DP
        return common.DP // self.component_dp_size

    @property
    def framework_setting(self) -> Optional[str]:
        return {
            "attention": "attention_dp_size",
            "ffn": "mlp_dp_size",
        }.get(self.component)

    def shard_config(
        self,
        common: ShardConfig,
        cls: str = "",
        quantity: str = "",
    ) -> ShardConfig:
        """Return the route-local execution mesh for one segment class.

        Attention DP always keeps the KV cache on the common TP head layout. Q/O
        weights use the widened TP group. K/V weights use it only for the
        auto-detected Q+K+V A2A variant.
        """
        base = replace(common, CP=self.context_degree)
        if not self.component_dp_widens:
            return base
        if self.component == "attention":
            if quantity == "kv":
                return base
            if (
                cls == "attn_kv"
                and self.attention_dp_algorithm != ATTENTION_DP_QKV_A2A
            ):
                return base
        return replace(
            base,
            TP=self.effective_tp(common),
            DP=self.effective_dp(common),
        )

    def work_multiplier(self, cls: str, quantity: str = "") -> int:
        """Rows processed while a tensor is gathered at this component DP size.

        Q-only attention DP keeps the K/V projections on the common TP mesh and
        processes only the local batch. Q/O and Q+K+V routes process the gathered
        component batch, where the wider TP divisor cancels this multiplier.
        """
        if not self.component_dp_widens:
            return 1
        if quantity == "kv":
            return 1
        if (
            self.component == "attention"
            and cls == "attn_kv"
            and self.attention_dp_algorithm == ATTENTION_DP_Q_ONLY_A2A
        ):
            return 1
        return self.component_dp_size

    def effective_regime(self, default_regime: str) -> str:
        if self.phase == "prefill":
            return "prefill_dcp" if self.context_degree > 1 else "prefill"
        return default_regime

    def validate(self, common: ShardConfig) -> None:
        if self.component not in SUPPORTED_COMPONENTS:
            raise ValueError(
                f"unsupported component route {self.component_id!r}; expected one of "
                f"{SUPPORTED_COMPONENTS!r}")
        if self.phase not in ("prefill", "decode"):
            raise ValueError(f"route phase must be prefill or decode, got {self.phase!r}")
        if self.component_dp_size < 1 or common.DP % self.component_dp_size:
            raise ValueError(
                f"{self.component_id}: component DP {self.component_dp_size} must divide "
                f"common DP {common.DP}")
        if self.component_dp_size > 1 and self.phase != "decode":
            raise ValueError(
                f"{self.component_id}: vLLM Neuron component DP is enabled only "
                "on a DI decode consumer")
        if self.component == "lm_head" and self.component_dp_size != 1:
            raise ValueError(
                "lm_head: component DP is not supported by this planner")
        if self.expert_route:
            if self.component != "ffn":
                raise ValueError(
                    f"{self.component_id}: only an FFN route carries an expert route")
            if self.expert_route not in EXPERT_ROUTES:
                raise ValueError(
                    f"{self.component_id}: unknown expert route {self.expert_route!r}")
            if self.expert_parallel_moe != bool(common.ep_enabled):
                raise ValueError(
                    f"{self.component_id}: expert route {self.expert_route!r} needs a mesh "
                    f"with expert parallelism {'on' if self.expert_parallel_moe else 'off'}")
        if (
            self.component == "ffn"
            and self.component_dp_size > 1
            and common.ep_enabled
            and self.expert_route != "all_to_all"
        ):
            raise ValueError(
                f"{self.component_id}: mlp_dp_size > 1 is rejected with the "
                "static expert-parallel dispatch")
        if self.component != "attention" and self.context_degree != 1:
            raise ValueError(
                f"{self.component_id}: only attention can use context degree")
        if self.context_degree < 1 or common.TP % self.context_degree:
            raise ValueError(
                f"{self.component_id}: context degree {self.context_degree} must divide "
                f"common TP {common.TP}")
        expected = LOCAL
        if self.component == "attention" and self.context_degree > 1:
            expected = (
                DCP_PREFILL_Q_GATHER_PARTIAL_MERGE
                if self.phase == "prefill"
                else DCP_DECODE_Q_GATHER_LSE_MERGE)
        if self.algorithm != expected:
            raise ValueError(
                f"{self.component_id}: context degree {self.context_degree} requires "
                f"algorithm {expected!r}, got {self.algorithm!r}")
        if self.component != "attention":
            if self.attention_dp_algorithm != ATTENTION_DP_NONE:
                raise ValueError(
                    f"{self.component_id}: attention_dp_algorithm applies only "
                    "to attention")
        elif self.component_dp_size == 1:
            if self.attention_dp_algorithm != ATTENTION_DP_NONE:
                raise ValueError(
                    f"{self.component_id}: attention_dp_algorithm must be "
                    f"{ATTENTION_DP_NONE!r} when attention_dp_size is 1")
        elif self.attention_dp_algorithm not in (
            ATTENTION_DP_Q_ONLY_A2A,
            ATTENTION_DP_QKV_A2A,
        ):
            raise ValueError(
                f"{self.component_id}: attention_dp_size > 1 requires a "
                "documented attention-DP A2A variant")
        if (
            self.component == "attention"
            and self.context_degree > 1
            and self.component_dp_size > 1
        ):
            raise ValueError(
                f"{self.component_id}: combined DCP and attention DP uses the "
                "unfused PyTorch attention fallback and is excluded from the "
                "certified roofline sweep")

    def validate_arch(self, arch, common: ShardConfig) -> None:
        effective_tp = self.effective_tp(common)
        if self.component == "attention":
            group = attention_group(arch, self.variant)
            useful = useful_context_degree(common, group)
            if (
                self.context_degree > useful
                or useful % self.context_degree
            ):
                raise ValueError(
                    f"{self.component_id}: context degree {self.context_degree} exceeds "
                    f"the useful KV-replica degree {useful} for TP {common.TP}")
            if self.component_dp_size > 1 and group.mla is not None:
                raise ValueError(
                    f"{self.component_id}: the audited vLLM Neuron "
                    "attention_dp implementation does not define an MLA route")
            if group.n_q_heads % effective_tp:
                raise ValueError(
                    f"{self.component_id}: {group.n_q_heads} query heads are not "
                    f"divisible by effective TP {effective_tp}")
            kv_uses_attention_dp = (
                self.component_dp_size > 1
                and group.n_kv_heads > common.TP
                and group.n_kv_heads % effective_tp == 0
            )
            expected_attention_dp_algorithm = ATTENTION_DP_NONE
            if self.component_dp_size > 1:
                expected_attention_dp_algorithm = (
                    ATTENTION_DP_QKV_A2A
                    if kv_uses_attention_dp
                    else ATTENTION_DP_Q_ONLY_A2A
                )
            if self.attention_dp_algorithm != expected_attention_dp_algorithm:
                raise ValueError(
                    f"{self.component_id}: expected attention DP algorithm "
                    f"{expected_attention_dp_algorithm!r}, got "
                    f"{self.attention_dp_algorithm!r}")
            return
        if self.component == "ffn":
            groups = ffn_groups(arch, self.variant)
            routed = any(group.num_experts(arch) > 0 for group in groups)
            if routed and not self.expert_route and self.component_dp_size > 1:
                raise ValueError(
                    f"{self.component_id}: component DP for routed experts needs an expert "
                    "route (replicated, or all_to_all where the framework allows it)")
            if self.expert_route and not routed:
                raise ValueError(
                    f"{self.component_id}: an expert route needs routed experts")
            if not self.component_dp_widens:
                return
            for group in groups:
                width = group.dense_inter(arch)
                if width and width % effective_tp:
                    raise ValueError(
                        f"{self.component_id}: dense intermediate {width} is not "
                        f"divisible by effective TP {effective_tp}")
                if group.num_experts(arch) and group.moe_inter(arch) % effective_tp:
                    raise ValueError(
                        f"{self.component_id}: expert intermediate {group.moe_inter(arch)} "
                        f"is not divisible by effective TP {effective_tp}")
            return
        if self.variant:
            raise ValueError("lm_head route must not have a component variant")
        if arch.vocab_size % effective_tp:
            raise ValueError(
                f"lm_head: vocab size {arch.vocab_size} is not divisible by "
                f"effective TP {effective_tp}")

    def as_dict(self, common: Optional[ShardConfig] = None) -> dict:
        out = {
            "component_id": self.component_id,
            "component": self.component,
            "component_variant": self.variant or None,
            "phase": self.phase,
            "context_degree": self.context_degree,
            "component_dp_size": self.component_dp_size,
            "framework_setting": self.framework_setting,
            "framework_setting_value": (
                self.component_dp_size
                if self.framework_setting is not None
                else None
            ),
            "framework_context_setting": (
                "decode_context_parallel_size"
                if self.component == "attention"
                else None
            ),
            "framework_context_setting_value": (
                self.context_degree
                if self.component == "attention"
                else None
            ),
            "requires_disaggregated_decode": self.component_dp_size > 1,
            "algorithm": self.algorithm,
            "attention_dp_algorithm": self.attention_dp_algorithm,
            "expert_route": self.expert_route or None,
            "cache_layout": self.cache_layout,
            "projection_layouts": (
                "common_tp"
                if not self.component_dp_widens
                else "common_tp_x_component_dp"
            ),
            "boundary_layout": "vllm_neuron_component_dp_gathered_batch_state",
            "internal_collectives": list(self.internal_collective_names),
            "output_collective_selection": (
                "ordered_next_input_layout"
                if self.output_collective_names
                else None
            ),
            "possible_output_collectives": list(
                self.output_collective_names
            ),
            "implementation_provenance": self.implementation_provenance,
        }
        if common is not None:
            out.update({
                "common_tp": common.TP,
                "common_dp": common.DP,
                "effective_tp": self.effective_tp(common),
                "effective_dp": self.effective_dp(common),
            })
        return out


def normalize_routes(
    routes: Optional[
        Mapping[RouteKey, ComponentRoute] | Iterable[ComponentRoute]
    ],
    common: ShardConfig,
    phase: str,
    arch=None,
) -> Dict[RouteKey, ComponentRoute]:
    """Validate an optional route collection and return a key-indexed mapping."""
    if not routes:
        return {}
    values = routes.values() if isinstance(routes, Mapping) else routes
    out: Dict[RouteKey, ComponentRoute] = {}
    for route in values:
        route.validate(common)
        if route.phase != phase:
            raise ValueError(
                f"{route.component_id}: route phase {route.phase!r} does not match "
                f"cell phase {phase!r}")
        if arch is not None:
            route.validate_arch(arch, common)
        if route.key in out:
            raise ValueError(f"duplicate route for {route.component_id}")
        out[route.key] = route
    for component in ("attention", "ffn"):
        sizes = {
            route.component_dp_size
            for route in out.values()
            if route.component == component
        }
        if len(sizes) > 1:
            setting = (
                "attention_dp_size"
                if component == "attention"
                else "mlp_dp_size"
            )
            raise ValueError(
                f"vLLM Neuron exposes one global {setting}; routes cannot use "
                f"different values {sorted(sizes)} across {component} variants")
    names = {route.expert_route for route in out.values() if route.expert_route}
    if len(names) > 1:
        raise ValueError(
            "one serving instance runs one expert route (enable_expert_parallel and "
            f"all2all_backend are global); routes use {sorted(names)}")
    context_degrees = {
        route.context_degree
        for route in out.values()
        if route.component == "attention"
    }
    if (
        len(context_degrees) > 1
        and not (
            arch is not None
            and getattr(arch, "selective_attention_dcp", False)
        )
    ):
        raise ValueError(
            "vLLM exposes one graph-wide decode_context_parallel_size; "
            "attention variants cannot use different context degrees "
            f"{sorted(context_degrees)} in one launchable route set")
    return out


def attention_group(arch, variant: str):
    matches = [g for g in arch.attn_groups if _attn_type_label(g) == variant]
    if not matches:
        raise ValueError(
            f"attention variant {variant!r} maps to no architecture group")
    first = matches[0]
    geometry = (
        first.n_q_heads, first.n_kv_heads, first.head_dim,
        first.kv_seq_cap, first.mla,
    )
    if any((
            group.n_q_heads, group.n_kv_heads, group.head_dim,
            group.kv_seq_cap, group.mla,
    ) != geometry for group in matches[1:]):
        raise ValueError(
            f"attention variant {variant!r} has incompatible geometries; "
            "the architecture needs more specific variant labels")
    # Some architectures split dense and MoE layers into separate groups even
    # though their attention geometry is identical.  One component route covers
    # all occurrences of that attention variant.
    return replace(first, count=sum(group.count for group in matches))


def ffn_groups(arch, variant: str):
    matches = tuple(
        group for group in arch.attn_groups
        if _ffn_label(arch, group) == variant
    )
    if not matches:
        raise ValueError(f"FFN variant {variant!r} maps to no architecture group")
    return matches


def useful_context_degree(common: ShardConfig, group) -> int:
    """Maximum DCP degree that reclaims an existing KV replica."""
    if group.kv_seq_cap is not None:
        return 1
    kv_heads = 1 if group.mla is not None else max(group.n_kv_heads, 1)
    if common.TP < kv_heads or common.TP % kv_heads:
        return 1
    return max(common.TP // kv_heads, 1)


def attention_route_candidates(
    arch,
    common: ShardConfig,
    variant: str,
    phase: str,
    context_choices=(1, 2, 4, 8),
    component_dp_choices=(1, 2, 4, 8, 16),
) -> Tuple[ComponentRoute, ...]:
    """Generate valid local and DCP routes for one attention variant.

    DCP in both phases is limited to the existing KV-replication degree. vLLM Neuron has
    no separate prefill switch: a DCP launch setting runs DCP prefill as well.
    """
    group = attention_group(arch, variant)
    useful = useful_context_degree(common, group)
    contexts = [1]
    contexts.extend(
        degree for degree in context_choices
        if (
            degree > 1
            and degree <= useful
            and common.TP % degree == 0
            and useful % degree == 0
        )
    )
    dp_sizes = [1]
    if phase == "decode":
        dp_sizes = [
            degree for degree in component_dp_choices
            if degree >= 1 and common.DP % degree == 0
        ]

    out = []
    for component_dp_size in dp_sizes:
        for degree in contexts:
            algorithm = LOCAL if degree == 1 else (
                DCP_PREFILL_Q_GATHER_PARTIAL_MERGE
                if phase == "prefill"
                else DCP_DECODE_Q_GATHER_LSE_MERGE)
            provenance = "planner-route-library-v1"
            if degree > 1:
                provenance = "vllm-dcp-q-gather-lse-contract"
            attention_dp_algorithm = ATTENTION_DP_NONE
            if component_dp_size > 1:
                effective_tp = common.TP * component_dp_size
                attention_dp_algorithm = (
                    ATTENTION_DP_QKV_A2A
                    if (
                        group.mla is None
                        and group.n_kv_heads > common.TP
                        and group.n_kv_heads % effective_tp == 0
                    )
                    else ATTENTION_DP_Q_ONLY_A2A
                )
                provenance += (
                    "+vllm-neuron-neuron-staging-attention-dp-contract"
                )
            route = ComponentRoute(
                "attention", variant, phase,
                context_degree=degree,
                algorithm=algorithm,
                implementation_provenance=provenance,
                component_dp_size=component_dp_size,
                attention_dp_algorithm=attention_dp_algorithm,
            )
            try:
                route.validate(common)
                route.validate_arch(arch, common)
            except ValueError:
                continue
            out.append(route)
    return tuple(out)


def ffn_route_candidates(
    arch,
    common: ShardConfig,
    variant: str,
    phase: str,
    component_dp_choices=(1, 2, 4, 8, 16),
) -> Tuple[ComponentRoute, ...]:
    """Dense FFN routes (component DP when EP is off), or one route per expert route a routed-expert
    variant's mesh offers (component DP where the framework's MLP-DP policy lets it widen the
    experts)."""
    routed = any(group.num_experts(arch) > 0 for group in ffn_groups(arch, variant))
    out = []
    for name in expert_routes(common.ep_enabled) if routed else ("",):
        dp_sizes = [1]
        if phase == "decode" and (mlp_dp_policy(name) == "allowed" if name else not common.ep_enabled):
            dp_sizes = [
                degree for degree in component_dp_choices
                if degree >= 1 and common.DP % degree == 0
            ]
        for degree in dp_sizes:
            route = ComponentRoute(
                "ffn", variant, phase,
                component_dp_size=degree,
                implementation_provenance=(
                    f"vllm-neuron {name} expert route"
                    if name
                    else "planner-route-library-v1"
                    if degree == 1
                    else "vllm-neuron-neuron-staging-mlp-dp-contract"
                ),
                expert_route=name,
            )
            try:
                route.validate(common)
                route.validate_arch(arch, common)
            except ValueError:
                continue
            out.append(route)
    return tuple(out)


def lm_head_route_candidates(
    arch,
    common: ShardConfig,
    phase: str,
) -> Tuple[ComponentRoute, ...]:
    route = ComponentRoute("lm_head", "", phase)
    try:
        route.validate(common)
        route.validate_arch(arch, common)
    except ValueError:
        return ()
    return (route,)


def component_route_candidates(
    arch,
    common: ShardConfig,
    component: str,
    variant: str,
    phase: str,
    context_choices=(1, 2, 4, 8),
    component_dp_choices=(1, 2, 4, 8, 16),
) -> Tuple[ComponentRoute, ...]:
    if component == "attention":
        return attention_route_candidates(
            arch, common, variant, phase,
            context_choices=context_choices,
            component_dp_choices=component_dp_choices,
        )
    if component == "ffn":
        return ffn_route_candidates(
            arch, common, variant, phase,
            component_dp_choices=component_dp_choices,
        )
    if component == "lm_head":
        return lm_head_route_candidates(arch, common, phase)
    raise ValueError(f"unsupported component {component!r}")


def _query_width(group) -> int:
    if group.mla is not None:
        return group.n_q_heads * group.mla.qk_head_dim
    return group.n_q_heads * group.head_dim


def _output_width(group) -> int:
    if group.mla is not None:
        return group.n_q_heads * group.mla.v_head_dim
    return group.n_q_heads * group.head_dim


def attention_route_collectives(
    arch,
    hw,
    group,
    common: ShardConfig,
    route: ComponentRoute,
    seq_len: int,
    bs: int,
) -> Tuple[dict, ...]:
    """The collectives inside one Q-gather/LSE DCP route, as the runtime issues them.

    ``AllGather Q -> local attention -> AllGather LSE`` and the output merge: a ReduceScatter at
    DCP 2 and in the PyTorch fallback (prefill, attention DP), an AllToAll for the NKI kernel's
    ``auto`` route at DCP 4 and above (decode, no attention DP). Historical KV stays
    sequence-sharded and local. Message sizes use the local head slice: the TP x attention-DP
    group for decode, the full-TP head axis over all S tokens for DCP prefill (vLLM Neuron
    gathers Q by head, not by token). Every collective is priced
    on the DCP group's placement (``price_collective``); the estimate is deterministic and
    reports every term for later calibration.
    """
    if route.context_degree == 1:
        return ()
    degree = route.context_degree
    rows = float(bs)
    effective_tp = route.effective_tp(common)
    if route.phase == "prefill":
        rows = seq_len * bs
    rows *= route.component_dp_size
    q_local = rows * _query_width(group) / effective_tp * arch.dtype_bytes
    out_local = rows * _output_width(group) / effective_tp * arch.dtype_bytes
    # LSE is fp32 and is produced for all Q heads gathered within the DCP group.
    lse_partial = rows * group.n_q_heads / effective_tp * degree * 4
    out_full = out_local * degree
    nki_kernel = route.phase == "decode" and route.component_dp_size == 1
    use_output_alltoall = nki_kernel and degree >= 4

    # The DCP group: ``degree`` consecutive ranks inside the engine TP group.
    dcp = Group("dcp", degree, 1, count=max(common.TP // degree, 1) * common.DP)
    # the output merge's implementation is the kernel's route; the gathers keep their own labels
    merge_path = "nki_dcp_auto" if nki_kernel else "pytorch_dcp_fallback"
    entries = [
        ("all_gather_q", "all_gather", q_local * degree, {"local_bytes": q_local}, "dcp_q_gather"),
        ("all_gather_lse", "all_gather", lse_partial * degree, {"local_bytes": lse_partial},
         "dcp_lse_gather"),
    ]
    if use_output_alltoall:
        # the native AllToAll (a measured all_to_all record when the table has one for this group,
        # else the analytical pairwise model -- never the AllGather-and-slice proxy)
        entries.append((DCP_OUTPUT_ALL_TO_ALL, "all_to_all", out_full,
                        {"local_bytes": out_full, "proxy_when_unmeasured": False}, merge_path))
    else:
        entries.append((DCP_OUTPUT_REDUCE_SCATTER, "reduce_scatter", out_full, {}, merge_path))
    out = []
    for name, operation, message_bytes, kwargs, implementation_path in entries:
        priced = price_collective(hw, operation, dcp, message_bytes, **kwargs)
        out.append(_collective(
            route.component_id, name, message_bytes,
            "fp32" if name == "all_gather_lse" else f"{arch.dtype_bytes}-byte",
            degree, group.count, priced["seconds"], route.implementation_provenance,
            group=dcp, priced=priced, implementation_path=implementation_path))
    return tuple(out)


def _component_multiplicity(arch, route: ComponentRoute) -> int:
    if route.component == "attention":
        return attention_group(arch, route.variant).count
    if route.component == "ffn":
        return sum(group.count for group in ffn_groups(arch, route.variant))
    return 1


def _wire_bytes(operation_type: str, degree: int, message_bytes: float) -> float:
    if degree <= 1:
        return 0.0
    if operation_type in (COMPONENT_TP_ALL_REDUCE, "ep_combine_all_reduce"):
        return 2 * (degree - 1) / degree * message_bytes
    if operation_type == MLP_DP_OUTPUT_REDUCE_SCATTER:
        return (degree - 1) / degree * message_bytes
    if operation_type in (
        ATTENTION_DP_Q_ALL_TO_ALL,
        ATTENTION_DP_K_ALL_TO_ALL,
        ATTENTION_DP_V_ALL_TO_ALL,
        ATTENTION_DP_OUTPUT_ALL_TO_ALL,
    ):
        return (degree - 1) / degree * message_bytes
    if operation_type == DP_TRANSITION_ALL_GATHER:
        return (degree - 1) / degree * message_bytes
    # EP records carry the full (gathered / pre-scatter) tensor as message_bytes.
    if operation_type in EP_ALL_GATHERS or operation_type in EP_REDUCE_SCATTERS:
        return (degree - 1) / degree * message_bytes
    if operation_type in EP_ALL_TO_ALLS:
        return (degree - 1) / degree * message_bytes / degree
    return 0.0


def _collective(
    component_id: str,
    operation_type: str,
    message_bytes: float,
    dtype: str,
    group_size: int,
    count: int,
    seconds: float,
    provenance: str,
    group=None,
    priced=None,
    **extra,
) -> dict:
    """One collective record. ``group`` (a ``planner.shard.Group``) and ``priced`` (the
    ``price_collective`` result) make every record carry the same placement and pricing
    fields: process group, rank stride, concurrent groups, span, cost model, provisional."""
    row = {
        "component_id": component_id,
        "operation_type": operation_type,
        "message_bytes": message_bytes,
        "wire_bytes_per_rank": _wire_bytes(
            operation_type, group_size, message_bytes),
        "dtype": dtype,
        "group_size": group_size,
        "count": count,
        "critical_path_policy": "serialized",
        "provenance": provenance,
        "time_ms": seconds * count * 1e3,
    }
    if group is not None and not isinstance(group, int):
        row["process_group"] = group.name
        row["group_rank_stride"] = group.stride
        row["concurrent_groups"] = group.count
    if priced is not None:
        row["wire_bytes_per_rank"] = priced["wire_bytes_per_rank"]
        row["physical_collective"] = priced["physical_collective"]
        if priced.get("runtime_warning"):
            # the group's shape is one the trn2 sweep measured as refused; vLLM Neuron logs this
            # warning and launches (it raises only for the attention-DP and encoder-DP groups)
            row["runtime_warning"] = priced["runtime_warning"]
        # the stride on this hardware (None for the trn2 8x8 mesh's varying strides)
        row["group_rank_stride"] = priced.get("group_rank_stride", row.get("group_rank_stride"))
        row["span"] = priced.get("span")
        row["cost_model"] = priced.get("cost_model")
        row["provisional"] = bool(priced.get("provisional", False))
        for key in ("all_to_all_pricing", "all_to_all_v_pricing"):   # which record or proxy priced an all-to-all
            if key in priced:
                row[key] = priced[key]
    row.update(extra)
    return row


def _attention_dp_exchange(
    hw,
    degree: int,
    tensor_bytes: float,
    hardware_name: str,
    group=None,
) -> dict:
    """Price the physical collective used by vLLM Neuron for logical A2A.

    On Trn2 the Neuron implementation cannot use the cross-device Mesh
    AllToAll. ``functional/collectives/all_to_all.py`` therefore performs a
    ring AllGather of the full local input followed by a rank-local slice.
    Other targets use the native equal-split AllToAll (measured record, else the
    analytical pairwise model). ``group`` is the attention-DP column when known.
    """
    target = str(hardware_name or "").lower()
    trn2 = target.startswith("trn2")
    priced = price_collective(
        hw, "all_to_all", group if group is not None else degree, local_bytes=tensor_bytes,
        all_to_all_impl=ALL_GATHER_SLICE if trn2 else NATIVE_ALL_TO_ALL,
        proxy_when_unmeasured=False)
    fallback = priced["physical_collective"] == "all_gather"
    out = {
        "seconds": priced["seconds"],
        "wire_bytes_per_rank": priced["wire_bytes_per_rank"],
        "physical_collective": priced["physical_collective"],
        "local_postprocess": "slice" if fallback else None,
        "implementation_path": (ATTENTION_DP_TRN2_ALL_GATHER_FALLBACK if trn2
                                else ATTENTION_DP_NATIVE_ALL_TO_ALL),
        "result_bytes_per_rank_before_slice": (degree * tensor_bytes if fallback
                                               else tensor_bytes),
        "span": priced.get("span"),
        "cost_model": priced.get("cost_model"),
        "provisional": bool(priced.get("provisional", False)),
    }
    if group is not None and not isinstance(group, int):
        out["process_group"] = group.name
        out["group_rank_stride"] = group.stride
        out["concurrent_groups"] = group.count
    return out


def attention_dp_collectives(
    arch,
    hw,
    group,
    common: ShardConfig,
    route: ComponentRoute,
    bs: int,
    hardware_name: str,
) -> Tuple[dict, ...]:
    """Attention-DP logical exchanges using the target's physical implementation."""
    degree = route.component_dp_size
    if degree <= 1:
        return ()
    if route.phase != "decode":
        raise ValueError("vLLM Neuron attention DP is decode-only")

    rows = float(bs)
    count = _component_multiplicity(arch, route)
    q_bytes = (
        rows * _query_width(group) / common.TP * arch.dtype_bytes
    )
    output_bytes = (
        rows * _output_width(group) / common.TP * arch.dtype_bytes
    )
    dtype = f"{arch.dtype_bytes}-byte"
    # the attention-DP column: the one group vLLM Neuron refuses to build at a refused stride
    column = Mesh.from_shard_config(common).dp_column(degree, swept=True)
    q_exchange = _attention_dp_exchange(
        hw, degree, q_bytes, hardware_name, group=column)
    rows_out = [
        _collective(
            route.component_id,
            ATTENTION_DP_Q_ALL_TO_ALL,
            q_bytes,
            dtype,
            degree,
            count,
            q_exchange["seconds"],
            route.implementation_provenance,
            tensor_flow="few_heads_many_batches_to_many_heads_local_batch",
            logical_collective="all_to_all",
            **{
                key: value
                for key, value in q_exchange.items()
                if key != "seconds"
            },
        )
    ]
    if route.attention_dp_algorithm == ATTENTION_DP_QKV_A2A:
        kv_bytes = (
            rows
            * group.n_kv_heads
            * group.head_dim
            / common.TP
            * arch.dtype_bytes
        )
        for operation_type in (
            ATTENTION_DP_K_ALL_TO_ALL,
            ATTENTION_DP_V_ALL_TO_ALL,
        ):
            kv_exchange = _attention_dp_exchange(
                hw, degree, kv_bytes, hardware_name, group=column)
            rows_out.append(_collective(
                route.component_id,
                operation_type,
                kv_bytes,
                dtype,
                degree,
                count,
                kv_exchange["seconds"],
                route.implementation_provenance,
                tensor_flow="few_heads_many_batches_to_many_heads_local_batch",
                logical_collective="all_to_all",
                **{
                    key: value
                    for key, value in kv_exchange.items()
                    if key != "seconds"
                },
            ))
    output_exchange = _attention_dp_exchange(
        hw, degree, output_bytes, hardware_name, group=column)
    rows_out.append(_collective(
        route.component_id,
        ATTENTION_DP_OUTPUT_ALL_TO_ALL,
        output_bytes,
        dtype,
        degree,
        count,
        output_exchange["seconds"],
        route.implementation_provenance,
        tensor_flow="many_heads_local_batch_to_few_heads_many_batches",
        logical_collective="all_to_all",
        **{
            key: value
            for key, value in output_exchange.items()
            if key != "seconds"
        },
    ))
    return tuple(rows_out)


def component_output_collectives(
    arch,
    hw,
    common: ShardConfig,
    route: ComponentRoute,
    bs: int,
    target_dp_size: int,
    next_component_id: str,
    count: int = 1,
    next_is_moe_ffn: bool = False,
    next_route: Optional[ComponentRoute] = None,
    dispatches=None,
    attention_dp: Optional[int] = None,
    settings=None,
) -> Tuple[Tuple[dict, ...], int]:
    """Complete one component output into the next component's batch layout.

    The output reduction and the DP-layout transition cannot be costed
    independently.  In particular, the profiled Gemma4 MLP route folds a
    narrowing transition into ``ReduceScatter(component-DP) + AllReduce(TP)``,
    while a consumer at the same component-DP width keeps the gathered rows and
    uses one ``AllReduce(TP * component-DP)``.

    With expert parallelism across DP engines an MoE FFN's exit (and, for a dispatch that
    consumes sequence-parallel rows, the exit of the attention that feeds it) is realized by
    the dispatch's own records (``expert_dispatch_records``; see ``_ep_output_mode``). Only a
    widening transition into the next component's DP width may remain here.

    Returns the physical collectives and the fully reduced output layout's
    gathered-DP width.
    """
    if route.phase != "decode" or route.component not in ("attention", "ffn"):
        return (), route.component_dp_size
    if target_dp_size < 1 or common.DP % target_dp_size:
        raise ValueError(
            f"{route.component_id}: target component DP {target_dp_size} must "
            f"divide common DP {common.DP}"
        )

    local_message_bytes = float(bs) * arch.hidden_size * arch.dtype_bytes
    source_dp_size = route.component_dp_size if route.component_dp_widens else 1
    gathered_message_bytes = local_message_bytes * source_dp_size
    dtype = f"{arch.dtype_bytes}-byte"
    collective_policy = getattr(
        arch,
        "component_collective_policy",
        VLLM_NEURON_LAYOUT_PRESERVING,
    )

    mode = _ep_output_mode(arch, common, route, bs, next_is_moe_ffn, next_route,
                           dispatches, attention_dp, hw=hw, settings=settings)
    if mode in (EP_OUTPUT_NEXT_INPUT, EP_OWNS_ATTENTION_EXIT):
        return (), target_dp_size
    if mode == EP_OUTPUT_LOCAL:
        # The dispatch leaves the engine's own rows fully reduced in the local layout; the
        # framework then widens them into the next component's DP width.
        transition = _transition_collective(
            arch,
            hw,
            1,
            target_dp_size,
            bs,
            next_component_id,
            "expert_parallel_local_to_next_component_dp",
            count,
            tp=common.TP, dp=common.DP,
        )
        if transition is None:
            return (), 1
        transition["component_collective_policy"] = collective_policy
        return (transition,), target_dp_size

    # Every realization below is priced on the process group that runs it: the component TP
    # supergroup (``TP x width`` contiguous ranks over whole engines), the hierarchical
    # narrowing's ratio group (the same TP position in ``ratio`` adjacent supergroups, stride
    # TP) and the widening transition's DP column.
    mesh = Mesh.from_shard_config(common)

    if (
        collective_policy == IDEAL_SINGLE_ALL_REDUCE
        and source_dp_size != target_dp_size
    ):
        # Framework-ideal boundary:
        #
        # * widening source-DP -> target-DP places each source group's rows in
        #   disjoint slots and reduces once over TP * target-DP;
        # * narrowing source-DP -> target-DP reduces once over TP * source-DP,
        #   then keeps the target consumer's rank-local contiguous rows.
        #
        # Both cases replace a two-collective layout-preserving trajectory with
        # one super-group AllReduce. The framework must emit the slotted buffer
        # and the wider process group; the compiler cannot infer this fusion
        # from separately emitted collectives.
        collective_dp_size = max(source_dp_size, target_dp_size)
        collective_message_bytes = (
            local_message_bytes * collective_dp_size
        )
        supergroup = mesh.component_tp(collective_dp_size)
        collective_tp_size = supergroup.size
        priced = price_collective(hw, "all_reduce", supergroup, collective_message_bytes)
        all_reduce = _collective(
            route.component_id,
            COMPONENT_TP_ALL_REDUCE,
            collective_message_bytes,
            dtype,
            collective_tp_size,
            count,
            priced["seconds"],
            "planner-ideal-single-all-reduce-framework-route",
            group=supergroup,
            priced=priced,
            source_dp_size=source_dp_size,
            target_dp_size=target_dp_size,
            component_collective_policy=collective_policy,
            requires_framework_change=True,
            layout_route="slotted_supergroup_all_reduce",
            tensor_flow=(
                f"gathered_dp{source_dp_size}_partial_to_"
                f"gathered_dp{target_dp_size}_hidden"
            ),
        )
        if target_dp_size < source_dp_size:
            all_reduce.update({
                "local_postprocess": "slice",
                "result_dp_size_before_slice": source_dp_size,
                "result_dp_size_after_slice": target_dp_size,
                "layout_route": (
                    "flat_component_all_reduce_then_local_slice"
                ),
            })
        else:
            all_reduce.update({
                "local_preprocess": "place_rows_in_disjoint_slots",
                "result_dp_size_after_collective": target_dp_size,
                "layout_route": "slotted_component_all_reduce",
            })
        return (all_reduce,), target_dp_size

    if (
        collective_policy == VLLM_NEURON_LAYOUT_PRESERVING
        and route.component == "ffn"
        and source_dp_size > target_dp_size
    ):
        # Gemma4's MLP-DP decode route uses a two-dimensional reduction:
        #
        #   AllGather(component-DP rows) -> MLP
        #     -> ReduceScatter(source-DP / target-DP)
        #     -> AllReduce(TP * target-DP).
        #
        # The measured DP2 -> DP1 case is RS2 + AR8.  Generalizing by the layout
        # ratio preserves the same Cartesian reduction: RS2 + AR16 for DP4 ->
        # DP2, RS4 + AR8 for DP4 -> DP1, and so on.
        if source_dp_size % target_dp_size:
            raise ValueError(
                f"{route.component_id}: cannot hierarchically narrow component "
                f"DP {source_dp_size} to {target_dp_size}"
            )
        scatter_degree = source_dp_size // target_dp_size
        target_message_bytes = local_message_bytes * target_dp_size
        scatter_group = mesh.ratio_group(scatter_degree, target_dp_size)
        reduce_group = mesh.component_tp(target_dp_size)
        target_tp_size = reduce_group.size
        priced_scatter = price_collective(
            hw, "reduce_scatter", scatter_group, gathered_message_bytes)
        priced_reduce = price_collective(hw, "all_reduce", reduce_group, target_message_bytes)
        return (
            (
                _collective(
                    route.component_id,
                    MLP_DP_OUTPUT_REDUCE_SCATTER,
                    gathered_message_bytes,
                    dtype,
                    scatter_degree,
                    count,
                    priced_scatter["seconds"],
                    route.implementation_provenance,
                    group=scatter_group,
                    priced=priced_scatter,
                    source_dp_size=source_dp_size,
                    target_dp_size=target_dp_size,
                    component_collective_policy=collective_policy,
                    layout_route=(
                        "hierarchical_reduce_scatter_then_all_reduce"
                    ),
                    tensor_flow=(
                        f"gathered_dp{source_dp_size}_partial_to_"
                        f"gathered_dp{target_dp_size}_rows"
                    ),
                ),
                _collective(
                    route.component_id,
                    COMPONENT_TP_ALL_REDUCE,
                    target_message_bytes,
                    dtype,
                    target_tp_size,
                    count,
                    priced_reduce["seconds"],
                    route.implementation_provenance,
                    group=reduce_group,
                    priced=priced_reduce,
                    source_dp_size=source_dp_size,
                    target_dp_size=target_dp_size,
                    component_collective_policy=collective_policy,
                    layout_route=(
                        "hierarchical_reduce_scatter_then_all_reduce"
                    ),
                    tensor_flow=(
                        f"gathered_dp{target_dp_size}_partial_to_replicated_"
                        f"tp{target_tp_size}_hidden"
                    ),
                ),
            ),
            target_dp_size,
        )

    flat_group = mesh.component_tp(source_dp_size)
    priced_flat = price_collective(hw, "all_reduce", flat_group, gathered_message_bytes)
    all_reduce = _collective(
        route.component_id,
        COMPONENT_TP_ALL_REDUCE,
        gathered_message_bytes,
        dtype,
        flat_group.size,
        count,
        priced_flat["seconds"],
        route.implementation_provenance,
        group=flat_group,
        priced=priced_flat,
        source_dp_size=source_dp_size,
        target_dp_size=min(source_dp_size, target_dp_size),
        component_collective_policy=collective_policy,
        layout_route="flat_component_all_reduce",
        tensor_flow="component_partial_to_gathered_hidden",
    )
    rows = [all_reduce]

    if target_dp_size < source_dp_size:
        # Attention and non-profiled component routes retain the logical
        # super-group AllReduce followed by a rank-local contiguous slice.
        all_reduce.update({
            "local_postprocess": "slice",
            "result_dp_size_before_slice": source_dp_size,
            "result_dp_size_after_slice": target_dp_size,
            "layout_route": "flat_component_all_reduce_then_local_slice",
        })
        return tuple(rows), target_dp_size

    if target_dp_size > source_dp_size:
        transition = _transition_collective(
            arch,
            hw,
            source_dp_size,
            target_dp_size,
            bs,
            next_component_id,
            "previous_component_dp_to_next_component_dp",
            count,
            tp=common.TP, dp=common.DP,
        )
        if transition is not None:
            transition["component_collective_policy"] = collective_policy
            rows.append(transition)
        return tuple(rows), target_dp_size

    return tuple(rows), source_dp_size


def component_tp_collective(
    arch,
    hw,
    common: ShardConfig,
    route: ComponentRoute,
    seq_len: int,
    bs: int,
) -> Tuple[dict, ...]:
    """Compatibility view of a component followed by a local-DP consumer.

    End-to-end costing uses :func:`component_chain_collectives`, which supplies
    the actual next component layout.  This helper retains the historical
    isolated-route behavior for callers that inspect one route directly.
    """
    rows, _output_dp = component_output_collectives(
        arch,
        hw,
        common,
        route,
        bs,
        target_dp_size=1,
        next_component_id="local_consumer",
        count=_component_multiplicity(arch, route),
    )
    return rows


def framework_component_dp_config(
    routes: Mapping[RouteKey, ComponentRoute],
) -> dict:
    """Return the supported vLLM Neuron component-DP settings."""
    values = {
        "attention_dp_size": 1,
        "mlp_dp_size": 1,
    }
    for route in routes.values():
        setting = route.framework_setting
        if setting is None:
            continue
        previous = values[setting]
        if previous not in (1, route.component_dp_size):
            raise ValueError(
                f"conflicting {setting} values {previous} and "
                f"{route.component_dp_size}")
        values[setting] = route.component_dp_size
    return values


def framework_dcp_size(
    common: ShardConfig,
    routes: Mapping[RouteKey, ComponentRoute],
    selective_attention_dcp: bool = False,
) -> int:
    """Return the configured DCP size represented by the attention routes."""
    values = {
        route.context_degree
        for route in routes.values()
        if route.component == "attention"
    }
    if not values:
        # An empty route map is the global plan and therefore uses common.CP.
        # Once any component routes are supplied, build.cell() disables the
        # common DCP cost and requires attention DCP to be explicit.
        return common.CP if not routes else 1
    if len(values) > 1:
        if selective_attention_dcp:
            return max(values)
        raise ValueError(
            "conflicting decode_context_parallel_size values "
            f"{sorted(values)}")
    return next(iter(values))


def framework_parallelism_config(
    common: ShardConfig,
    routes: Mapping[RouteKey, ComponentRoute],
    selective_attention_dcp: bool = False,
    dispatches=None,
) -> dict:
    """Return the directly configurable vLLM Neuron parallelism settings. A routed FFN under
    expert parallelism is emitted as ``enable_expert_parallel`` plus the EP degree (and the all2all
    backend when its dispatch uses one), not as ``mlp_dp_size``. ``requires_disaggregated_decode_consumer``
    is true for a component-DP degree above 1 and for cross-DP expert parallelism
    (``ShardConfig.cross_dp_ep``, the expert-dispatch gate): the settings only the DI decode consumer launches."""
    component_dp = framework_component_dp_config(routes)
    dcp_size = framework_dcp_size(
        common, routes, selective_attention_dcp)
    dcp_by_variant = {
        route.variant: route.context_degree
        for route in routes.values()
        if route.component == "attention"
    }
    expert_parallel = expert_parallel_framework_config(common, dispatches)
    return {
        **{
            key: value
            for key, value in expert_parallel.items()
            if key != "neuron_config"
        },
        "tensor_parallel_size": common.TP,
        "data_parallel_size": common.DP,
        "decode_context_parallel_size": dcp_size,
        "decode_context_parallel_scope": (
            "model_selective_attention_variants"
            if selective_attention_dcp and len(set(dcp_by_variant.values())) > 1
            else "graph_wide"
        ),
        "decode_context_parallel_by_attention_variant": dcp_by_variant,
        "neuron_config": {**component_dp, **expert_parallel["neuron_config"]},
        "requires_disaggregated_decode_consumer": (
            any(value > 1 for value in component_dp.values()) or bool(common.cross_dp_ep)
        ),
        "runtime_constraints": {
            "cp_kv_cache_interleave_size": (
                "must_equal_block_size" if dcp_size > 1 else "not_required"
            ),
            "speculative_decoding": (
                "unsupported_with_dcp" if dcp_size > 1 else "not_constrained"
            ),
        },
    }


def _transition_collective(
    arch,
    hw,
    current_dp: int,
    target_dp: int,
    bs: int,
    component_id: str,
    transition: str,
    count: int,
    tp: int = 1,
    dp: Optional[int] = None,
) -> Optional[dict]:
    """Model the communication branch of vLLM Neuron ``_dp_transition``: keep the engine's
    rows and AllGather them over the target DP column, whose ranks sit ``tp`` apart (one rank
    per engine), on the cell's real ``dp`` engines so the record counts every concurrent
    column. Without ``tp`` the gather is priced on a contiguous group."""
    if target_dp <= current_dp:
        return None
    local_bytes = float(bs) * arch.hidden_size * arch.dtype_bytes
    column = Mesh(TP=max(int(tp), 1), DP=max(int(dp or target_dp), target_dp, 1)).dp_column(target_dp)
    priced = price_collective(hw, "all_gather", column, local_bytes * target_dp,
                              local_bytes=local_bytes)
    return _collective(
        component_id,
        DP_TRANSITION_ALL_GATHER,
        local_bytes * target_dp,
        f"{arch.dtype_bytes}-byte",
        target_dp,
        count,
        priced["seconds"],
        "vllm-neuron-neuron-staging-_dp_transition",
        group=column,
        priced=priced,
        local_shard_bytes=local_bytes,
        current_dp_size=current_dp,
        target_dp_size=target_dp,
        transition=transition,
        tensor_flow="slice_to_local_then_target_group_all_gather",
    )


def component_input_dp(route: ComponentRoute) -> int:
    """Gathered-DP width required by one component's input tensor.

    The LM head consumes the backbone's local DP1 output layout. An expert-parallel MoE route's
    input is the engine's rows: its dispatch gathers them.
    """
    if route.component == "lm_head":
        return 1
    if not route.component_dp_widens:
        return 1
    return route.component_dp_size


def component_intrinsic_collectives(
    arch,
    hw,
    common: ShardConfig,
    route: ComponentRoute,
    seq_len: int,
    bs: int,
    hardware_name: str = "trn2",
) -> Tuple[dict, ...]:
    """Collectives internal to a component, excluding its output completion.

    The final output reduction is deliberately omitted because its physical
    route depends on the next component's required activation layout.
    """
    rows = []
    if route.component == "attention":
        group = attention_group(arch, route.variant)
        rows.extend(attention_route_collectives(
            arch, hw, group, common, route, seq_len, bs))
        rows.extend(attention_dp_collectives(
            arch, hw, group, common, route, bs, hardware_name))
    return tuple(rows)


def source_transition_collectives(
    arch,
    hw,
    target_route: ComponentRoute,
    bs: int,
    common=None,
) -> Tuple[dict, ...]:
    """Transition the local model input into the first component layout. ``common`` (the
    cell's shard config) gives the DP column its real rank stride (TP); without it the gather
    is priced on a contiguous group."""
    target_dp = component_input_dp(target_route)
    row = _transition_collective(
        arch,
        hw,
        1,
        target_dp,
        bs,
        target_route.component_id,
        "model_input_dp_to_first_component_dp",
        1,
        tp=(common.TP if common is not None else 1),
        dp=(common.DP if common is not None else None),
    )
    return () if row is None else (row,)

def component_boundary_collectives(
    arch,
    hw,
    common: ShardConfig,
    previous_route: ComponentRoute,
    next_route: ComponentRoute,
    bs: int,
    dispatches=None,
    settings=None,
) -> Tuple[dict, ...]:
    """Complete one component and produce the next component's input layout."""
    rows, _output_dp = component_output_collectives(
        arch,
        hw,
        common,
        previous_route,
        bs,
        target_dp_size=component_input_dp(next_route),
        next_component_id=next_route.component_id,
        count=1,
        next_is_moe_ffn=_route_has_routed_experts(arch, next_route),
        next_route=next_route,
        dispatches=dispatches,
        settings=settings,
        attention_dp=(previous_route.component_dp_size
                      if previous_route.component == "attention" else None),
    )
    return rows


def _ordered_component_instances(
    arch,
    routes: Mapping[RouteKey, ComponentRoute],
) -> Tuple[dict, ...]:
    """Expand compressed architecture groups into the actual decode order."""
    out = []
    for layer_index, (_group_index, group) in enumerate(
        arch.ordered_layer_groups()
    ):
        attention_key = ("attention", _attn_type_label(group))
        attention_route = routes.get(attention_key)
        out.append({
            "instance_id": f"layers.{layer_index}.attention",
            "layer_index": layer_index,
            "component_id": (
                attention_route.component_id
                if attention_route is not None
                else f"attention/{attention_key[1]}"
            ),
            "component_dp_size": (
                attention_route.component_dp_size
                if attention_route is not None
                else 1
            ),
            "route": attention_route,
        })

        if group.dense_inter(arch) <= 0 and group.num_experts(arch) <= 0:
            continue
        ffn_key = ("ffn", _ffn_label(arch, group))
        ffn_route = routes.get(ffn_key)
        out.append({
            "instance_id": f"layers.{layer_index}.ffn",
            "layer_index": layer_index,
            "moe_ffn": group.num_experts(arch) > 0,
            "variant": ffn_key[1],
            "component_id": (
                ffn_route.component_id
                if ffn_route is not None
                else f"ffn/{ffn_key[1]}"
            ),
            "component_dp_size": (
                component_input_dp(ffn_route)
                if ffn_route is not None
                else 1
            ),
            "route": ffn_route,
        })
    lm_head_route = routes.get(("lm_head", ""))
    out.append({
        "instance_id": "lm_head",
        "layer_index": None,
        "component_id": (
            lm_head_route.component_id
            if lm_head_route is not None
            else "lm_head"
        ),
        "component_dp_size": 1,
        "route": lm_head_route,
    })
    return tuple(out)


def _freeze_collective_value(value):
    if isinstance(value, dict):
        return tuple(sorted(
            (key, _freeze_collective_value(item))
            for key, item in value.items()
        ))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_collective_value(item) for item in value)
    return value


def _coalesce_collectives(rows) -> Tuple[dict, ...]:
    """Combine identical per-instance rows while retaining execution counts."""
    out = []
    positions = {}
    for row in rows:
        key = tuple(sorted(
            (
                field,
                _freeze_collective_value(value),
            )
            for field, value in row.items()
            if field not in ("count", "time_ms")
        ))
        position = positions.get(key)
        if position is None:
            positions[key] = len(out)
            out.append(dict(row))
            continue
        out[position]["count"] += row["count"]
        out[position]["time_ms"] += row["time_ms"]
    return tuple(out)


def component_chain_collectives(
    arch,
    hw,
    common: ShardConfig,
    routes: Mapping[RouteKey, ComponentRoute],
    bs: int,
    dispatches=None,
    settings=None,
) -> Tuple[Tuple[dict, ...], Tuple[dict, ...]]:
    """Stitch component output reductions through the ordered decode graph.

    Missing routes represent the common TP/DP1 implementation whose AllReduce
    remains in the global communication term.  Explicit routes replace that
    reduction and are completed directly into the next component's input
    layout.  Equal adjacent component-DP widths therefore retain the gathered
    activation and pay no boundary AllGather. A sequence-parallel stack (an
    all-to-all dispatch) hands the first layer sequence-parallel rows; that gather
    is priced with the dispatch (``expert_dispatch_records``).
    """
    instances = _ordered_component_instances(arch, routes)
    if not instances:
        return (), ()

    sp_stack = sequence_parallel_stack(dispatches or {}, "decode")
    attention_dp = _attention_dp_size(routes)
    rows = []
    layout_path = []
    current_dp = 1  # The model input boundary uses the local DP1 layout.

    first = instances[0]
    first_dp = first["component_dp_size"]
    if not sp_stack:
        initial = _transition_collective(
            arch,
            hw,
            current_dp,
            first_dp,
            bs,
            first["component_id"],
            "model_input_dp_to_first_component_dp",
            1,
            tp=common.TP, dp=common.DP,
        )
        if initial is not None:
            rows.append(initial)
    current_dp = first_dp

    for index, instance in enumerate(instances):
        input_dp = instance["component_dp_size"]
        if current_dp != input_dp:
            raise AssertionError(
                f"layout stitch entered {instance['instance_id']} at DP "
                f"{current_dp}, expected DP {input_dp}"
            )

        next_instance = (
            instances[index + 1]
            if index + 1 < len(instances)
            else None
        )
        next_dp = (
            next_instance["component_dp_size"]
            if next_instance is not None
            else 1
        )
        next_component_id = (
            next_instance["component_id"]
            if next_instance is not None
            else "model_output"
        )

        route = instance["route"]
        completion_rows = []
        if route is None:
            # The implicit component's common TP AllReduce leaves a fully
            # reduced DP1 activation.  Only an upward layout transition needs
            # an explicit route row here.
            implicit_mode = None
            if instance.get("moe_ffn"):
                implicit_mode = _ep_output_mode(
                    arch, common, ComponentRoute("ffn", instance["variant"], "decode"),
                    bs, dispatches=dispatches, attention_dp=attention_dp, hw=hw,
                    settings=settings)
            if implicit_mode == EP_OUTPUT_NEXT_INPUT:
                output_dp = next_dp
            else:
                transition = _transition_collective(
                    arch,
                    hw,
                    input_dp,
                    next_dp,
                    bs,
                    next_component_id,
                    "implicit_component_dp_to_next_component_dp",
                    1,
                    tp=common.TP, dp=common.DP,
                )
                if transition is not None:
                    completion_rows.append(transition)
                output_dp = next_dp if next_dp > input_dp else input_dp
        else:
            completion, output_dp = component_output_collectives(
                arch,
                hw,
                common,
                route,
                bs,
                target_dp_size=next_dp,
                next_component_id=next_component_id,
                count=1,
                next_is_moe_ffn=bool(
                    next_instance is not None and next_instance.get("moe_ffn")),
                next_route=(next_instance or {}).get("route"),
                dispatches=dispatches,
                attention_dp=attention_dp,
                settings=settings,
            )
            completion_rows.extend(completion)

        rows.extend(completion_rows)
        layout_path.append({
            "instance_id": instance["instance_id"],
            "layer_index": instance["layer_index"],
            "component_id": instance["component_id"],
            "explicit_route": route is not None,
            "input_dp_size": input_dp,
            "next_input_dp_size": next_dp,
            "output_dp_size": output_dp,
            "completion_operations": [
                row["operation_type"] for row in completion_rows
            ],
            "next_component_id": next_component_id,
            "completion_ms": sum(row.get("time_ms", 0.0) for row in completion_rows),
            "completion_records": [
                {"operation": row["operation_type"], "group_size": row.get("group_size"),
                 "process_group": row.get("process_group"), "span": row.get("span"),
                 "cost_model": row.get("cost_model"), "time_ms": row.get("time_ms", 0.0)}
                for row in completion_rows
            ],
        })
        current_dp = output_dp

    return _coalesce_collectives(rows), tuple(layout_path)


def component_dp_transitions(
    arch,
    hw,
    routes: Mapping[RouteKey, ComponentRoute],
    bs: int,
    common: Optional[ShardConfig] = None,
) -> Tuple[dict, ...]:
    """Compatibility view containing only stitched AllGather transitions."""
    if common is None:
        config = framework_component_dp_config(routes)
        maximum_dp = max(config.values())
        common = ShardConfig(TP=1, DP=maximum_dp)
    rows, _layout_path = component_chain_collectives(
        arch, hw, common, routes, bs)
    return tuple(
        row for row in rows
        if row["operation_type"] == DP_TRANSITION_ALL_GATHER
    )


def _base_tp_collective_replaced_ms(
    arch,
    hw,
    common: ShardConfig,
    route: ComponentRoute,
    bs: int,
) -> float:
    if route.phase != "decode" or route.component not in ("attention", "ffn"):
        return 0.0
    message_bytes = float(bs) * arch.hidden_size * arch.dtype_bytes
    return (
        _component_multiplicity(arch, route)
        * price_collective(hw, "all_reduce", Mesh.from_shard_config(common).tp(),
                           message_bytes)["seconds"]
        * 1e3
    )


def priced_collectives(
    hw,
    common: ShardConfig,
    collectives,
) -> Tuple[dict, ...]:
    """Return coalesced collective rows used by route selection and final scoring."""
    return _coalesce_collectives(
        dict(row) for row in collectives
    )


def _implicit_tp_collectives(
    arch,
    hw,
    common: ShardConfig,
    routes: Mapping[RouteKey, ComponentRoute],
    seq_len: int,
    bs: int,
    phase: str,
) -> list:
    """AllReduce rows still owned by the common TP path."""
    if common.TP <= 1:
        return []

    tokens = seq_len * bs if phase == "prefill" else bs
    message_bytes = float(tokens) * arch.hidden_size * arch.dtype_bytes
    # the same contiguous-group price the common TP term carries (comm_total_ms); the mesh's TP group
    # gives the record its process group, rank stride, concurrent groups and span like every other row
    tp_group = Mesh.from_shard_config(common).tp()
    priced = price_collective(hw, "all_reduce", tp_group, message_bytes)
    seconds = priced["seconds"]
    counts = defaultdict(int)
    for group in arch.attn_groups:
        attention_key = ("attention", _attn_type_label(group))
        if attention_key not in routes:
            counts[attention_key] += group.count
        if group.dense_inter(arch) > 0 or group.num_experts(arch) > 0:
            ffn_key = ("ffn", _ffn_label(arch, group))
            if ffn_key not in routes:
                counts[ffn_key] += group.count

    return [
        _collective(
            f"{component}/{variant}",
            COMPONENT_TP_ALL_REDUCE,
            message_bytes,
            f"{arch.dtype_bytes}-byte",
            tp_group.size,
            count,
            seconds,
            "global_tensor_parallel",
            group=tp_group,
            priced=priced,
            physical_collective="all_reduce",
            layout_route="common_tp_all_reduce",
        )
        for (component, variant), count in counts.items()
    ]


def _implicit_dcp_collectives(
    arch,
    hw,
    common: ShardConfig,
    seq_len: int,
    bs: int,
    phase: str,
    expected_ms: float,
) -> list:
    """Detailed rows for the graph-wide DCP term in ``comm_total_ms``."""
    if common.CP <= 1 or expected_ms <= 0:
        return []
    algorithm = (
        DCP_PREFILL_Q_GATHER_PARTIAL_MERGE
        if phase == "prefill"
        else DCP_DECODE_Q_GATHER_LSE_MERGE
    )
    rows = []
    for group in arch.attn_groups:
        route = ComponentRoute(
            component="attention",
            variant=_attn_type_label(group),
            phase=phase,
            context_degree=common.CP,
            algorithm=algorithm,
            implementation_provenance="global_dcp",
        )
        rows.extend(attention_route_collectives(
            arch,
            hw,
            group,
            common,
            route,
            seq_len,
            bs,
        ))
    return rows


def _drop_dispatch_replaced_tp_rows(arch, routes, phase: str, rows: list, dispatches) -> list:
    """The implicit common-TP rows without the AllReduces an expert dispatch stands in for
    (``MoeDispatch.replaces``): the FFN exit of its MoE layers and, for the sequence-parallel
    and all-to-all forms, the attention exit of the same layers. A component an explicit decode
    route owns has no implicit row and keeps its own exit (``expert_dispatch_records``)."""
    routes = routes or {}
    removed = defaultdict(int)
    for variant, dispatch in (dispatches or {}).items():
        groups = [
            group for group in arch.attn_groups
            if group.num_experts(arch) > 0 and _ffn_label(arch, group) == variant
        ]
        for replaced in dispatch.replaces:
            if replaced["component"] == "ffn":
                if phase == "prefill" or ("ffn", variant) not in routes:
                    removed[f"ffn/{variant}"] += sum(group.count for group in groups)
                continue
            for group in groups:
                label = _attn_type_label(group)
                if ("attention", label) not in routes:
                    removed[f"attention/{label}"] += group.count
    out = []
    for row in rows:
        drop = (removed.get(row["component_id"], 0)
                if row.get("layout_route") == "common_tp_all_reduce" else 0)
        if not drop:
            out.append(row)
            continue
        keep = row["count"] - drop
        if keep > 0:
            out.append({**row, "count": keep,
                        "time_ms": row["time_ms"] * keep / row["count"]})
    return out


def execution_collectives(
    arch,
    hw,
    common: ShardConfig,
    routes: Mapping[RouteKey, ComponentRoute],
    seq_len: int,
    bs: int,
    phase: str,
    common_comm: dict,
    route_comm: dict,
    expected_ms: float,
    ep_comm: dict,
    dispatches: dict,
) -> Tuple[dict, ...]:
    """Canonical collective inventory for the already-priced cell.

    This expands only the communication terms the cost model itself selected.
    Artifact writers consume these rows directly; they do not re-price or
    reconstruct collectives from a serialized candidate. ``expected_ms`` is
    the cell's total communication time, which the inventory must reconcile
    with. The expert dispatch's records (``ep_comm``, ``expert_dispatch_records``)
    join the inventory and the common-TP AllReduces each dispatch stands in for
    leave it (``_drop_dispatch_replaced_tp_rows``).
    """
    rows = _implicit_tp_collectives(
        arch, hw, common, routes, seq_len, bs, phase)
    rows.extend(_implicit_dcp_collectives(
        arch,
        hw,
        common,
        seq_len,
        bs,
        phase,
        common_comm["cp"],
    ))
    rows.extend(dict(row) for row in route_comm["collectives"])
    rows = _drop_dispatch_replaced_tp_rows(arch, routes, phase, rows, dispatches)
    rows.extend(dict(row) for row in ep_comm["collectives"])

    actual_ms = sum(row["time_ms"] for row in rows)
    tolerance_ms = max(1e-9, expected_ms * 1e-9)
    if abs(actual_ms - expected_ms) > tolerance_ms:
        raise AssertionError(
            "collective inventory does not reconcile with cell communication: "
            f"inventory={actual_ms} ms expected={expected_ms} ms"
        )
    return tuple(rows)


def route_communication(
    arch,
    hw,
    common: ShardConfig,
    routes: Mapping[RouteKey, ComponentRoute],
    seq_len: int,
    bs: int,
    hardware_name: str = "trn2",
    dispatches=None,
    settings=None,
) -> dict:
    """Return collectives from one layout-aware ordered component stitch. The expert dispatch's
    own records are ``expert_dispatch_records``; the stitcher leaves the exits a dispatch owns to
    it (``_ep_output_mode``)."""
    collectives = []
    replaced_common_tp_ms = 0.0
    for route in routes.values():
        collectives.extend(component_intrinsic_collectives(
            arch,
            hw,
            common,
            route,
            seq_len,
            bs,
            hardware_name,
        ))
        replaced_common_tp_ms += _base_tp_collective_replaced_ms(
            arch, hw, common, route, bs)

    chain_collectives, layout_path = component_chain_collectives(
        arch, hw, common, routes, bs, dispatches=dispatches, settings=settings)
    collectives.extend(chain_collectives)
    collectives = list(priced_collectives(hw, common, collectives))
    by_component = defaultdict(float)
    for row in collectives:
        by_component[row["component_id"]] += row["time_ms"]

    return {
        "total_ms": sum(row["time_ms"] for row in collectives),
        "by_component_ms": dict(by_component),
        "collectives": collectives,
        "layout_path": list(layout_path),
        "stitching_algorithm": "ordered_activation_layout_state_machine",
        "component_collective_policy": getattr(
            arch,
            "component_collective_policy",
            VLLM_NEURON_LAYOUT_PRESERVING,
        ),
        "replaced_common_tp_ms": replaced_common_tp_ms,
        "framework_component_dp": framework_component_dp_config(routes),
        "framework_parallelism": framework_parallelism_config(
            common,
            routes,
            selective_attention_dcp=getattr(
                arch, "selective_attention_dcp", False),
            dispatches=dispatches,
        ),
    }


# =============================================================================================
# EP records: the expert dispatch over the component machinery above (hand-written step lists,
# priced as collective records)
# =============================================================================================


def _route_has_routed_experts(arch, route: ComponentRoute) -> bool:
    if route.component != "ffn":
        return False
    return any(group.num_experts(arch) > 0 for group in ffn_groups(arch, route.variant))


def _dispatch_active(dispatches, variant: str) -> bool:
    """Whether this MoE variant's dispatch issues collectives of its own in this cell."""
    d = (dispatches or {}).get(variant)
    return d is not None and bool(d.steps)


def _ffn_realization(arch, common: ShardConfig, ffn_route: Optional[ComponentRoute], variant: str,
                     bs: int, attention_dp: int, dispatches=None, settings=None, hw=None) -> Optional[str]:
    """The decode dispatch realization an MoE FFN variant runs in this cell (None when dense)."""
    d = (dispatches or {}).get(variant)
    if d is not None:
        return d.realization
    groups = [g for g in ffn_groups(arch, variant) if g.num_experts(arch) > 0]
    if not groups:
        return None
    name = (ffn_route.expert_route if ffn_route is not None and ffn_route.expert_route
            else default_route(common.ep_enabled))
    mlp_dp = ffn_route.component_dp_size if ffn_route is not None else 1
    shape = dispatch_shape(arch, common, groups[0], bs, 1, "decode", attention_dp, mlp_dp)
    return plan_dispatch(name, shape, variant=variant, layers=1,
                         settings=settings or default_expert_settings(), hw=hw).realization


EP_OUTPUT_LOCAL = "dispatch_completes_local_rows"
EP_OUTPUT_NEXT_INPUT = "dispatch_restores_next_input"
EP_OWNS_ATTENTION_EXIT = "dispatch_owns_attention_exit"


def _ep_output_mode(
    arch,
    common: ShardConfig,
    route: ComponentRoute,
    bs: int,
    next_is_moe_ffn: bool = False,
    next_route: Optional[ComponentRoute] = None,
    dispatches=None,
    attention_dp: Optional[int] = None,
    hw=None,
    settings=None,
) -> Optional[str]:
    """How an expert dispatch completes this route's decode output.

    ``None``: the stitcher completes it. ``EP_OUTPUT_LOCAL``: an MoE FFN whose dispatch leaves
    the engine's rows complete (the gather forms); only a widening into the next input
    remains. ``EP_OUTPUT_NEXT_INPUT``: an all-to-all dispatch whose restore AllGather lands
    straight in the next component's input (priced with the dispatch).
    ``EP_OWNS_ATTENTION_EXIT``: an attention feeding an MoE FFN whose dispatch consumes
    sequence-parallel rows, so the dispatch's ReduceScatter replaces the attention's AllReduce.
    """
    if route.phase != "decode":
        return None
    active_variant = None
    if route.component == "ffn":
        if not _route_has_routed_experts(arch, route):
            return None
        active_variant = route.variant
    elif route.component == "attention" and next_is_moe_ffn:
        active_variant = next_route.variant if next_route is not None else None
        if active_variant is None:
            moe_variants = [
                _ffn_label(arch, g) for g in arch.attn_groups if g.num_experts(arch) > 0]
            active_variant = moe_variants[0] if moe_variants else None
    if active_variant is None:
        return None
    if not common.cross_dp_ep and dispatches is not None and not _dispatch_active(dispatches, active_variant):
        return None        # EP inside one engine with nothing dispatched (the gather route: tp_only)
    if route.component == "ffn":
        adp = route.component_dp_size if attention_dp is None else attention_dp
        realization = _ffn_realization(arch, common, route, route.variant, bs, adp, dispatches,
                                       settings, hw)
        if realization in (None, Dispatch.REPLICATED.value, TP_ONLY):
            return None       # the stitcher completes the FFN exit
        if realization in ALL_TO_ALL_REALIZATIONS:
            return EP_OUTPUT_NEXT_INPUT
        return EP_OUTPUT_LOCAL
    realization = _ffn_realization(arch, common, next_route, active_variant, bs,
                                   route.component_dp_size, dispatches, settings, hw)
    if realization == Dispatch.SEQUENCE_PARALLEL_GATHER.value or realization in ALL_TO_ALL_REALIZATIONS:
        return EP_OWNS_ATTENTION_EXIT
    return None


def _step_records(component_id, steps, count, provenance, hw, **extra):
    """One ``_collective`` record per step (``planner.expert_dispatch.Collective``): the step's
    operation, group and bytes, priced on its group."""
    for step in steps:
        priced = step.price(hw)
        yield _collective(
            component_id,
            step.name,
            step.message_bytes,
            step.dtype,
            step.group.size,
            count,
            priced["seconds"],
            provenance,
            group=step.group,
            priced=priced,
            local_shard_bytes=step.local_bytes,
            result_layout=step.result_layout,
            **extra,
        )


def expert_parallel_framework_config(common: ShardConfig, dispatches=None) -> dict:
    """The vLLM Neuron expert-parallel launch settings for one mesh: ``--enable-expert-parallel``,
    ``neuron_config.ep_degree`` (always set: neuron_worker.resolve_ep_degree turns an unset degree
    into TP*DP) and ``neuron_config.all2all_backend`` when the dispatch uses it."""
    records = list((dispatches or {}).values())
    dispatch = None
    if records:
        first = records[0]
        dispatch = {
            "expert_route": first.route,
            "realization": first.realization,
            # the routed load the expert ranks were priced at (result.json's operating point carries it)
            "expert_load": first.load.as_dict() if first.load is not None else None,
            "all2all_backend": FRAMEWORK["all2all_backend"][first.route],
            "launchable": all(d.launch["launchable"] for d in records),
            "launch_blockers": [blocker for d in records for blocker in d.launch["blockers"]],
        }
    if not common.ep_enabled:
        out = {
            "enable_expert_parallel": False,
            "expert_parallel_degree": None,
            "expert_tensor_parallel_size": None,
            "cross_dp_expert_parallel": False,
            "cli_flags": [],
            "neuron_config": {},
        }
        if dispatch is not None:
            out["moe_dispatch"] = dispatch
        return out
    degree, ep_tp = common.ep_grid()
    neuron_config = {"ep_degree": degree}
    if dispatch is not None and dispatch["all2all_backend"]:
        neuron_config["all2all_backend"] = dispatch["all2all_backend"]
    out = {
        "enable_expert_parallel": True,
        "expert_parallel_degree": degree,
        "expert_tensor_parallel_size": ep_tp,
        "cross_dp_expert_parallel": common.cross_dp_ep,
        "cli_flags": ["--enable-expert-parallel"],
        "neuron_config": neuron_config,
    }
    if dispatch is not None:
        out["moe_dispatch"] = dispatch
    return out


def _moe_layer_successors(arch) -> Dict[str, Dict[str, int]]:
    """Per MoE FFN variant: how many of its layers feed an attention vs the LM head."""
    order = list(arch.ordered_layer_groups())
    out: Dict[str, Dict[str, int]] = defaultdict(lambda: {"attention": 0, "lm_head": 0})
    for index, (_gi, group) in enumerate(order):
        if group.num_experts(arch) <= 0:
            continue
        variant = _ffn_label(arch, group)
        out[variant]["attention" if index + 1 < len(order) else "lm_head"] += 1
    return out


def expert_dispatch_records(
    arch,
    hw,
    common: ShardConfig,
    routes: Optional[Mapping[RouteKey, ComponentRoute]],
    seq_len: int,
    bs: int,
    phase: str,
    dispatches=None,
    settings: Optional[ExpertSettings] = None,
) -> dict:
    """The expert dispatch's collectives of one cell as ``_collective`` records of the MoE FFN
    component (``ffn/<variant>``), one row per step with the layer count as ``count``: each
    variant's dispatch steps, and for an all-to-all realization the restore into the next
    consumer's input and the first layer's gather from the sequence-parallel model input.

    A dispatch replaces TP AllReduces of the common TP term (the FFN exit, and for the
    sequence-parallel forms the attention exit); ``replaced_common_tp_ms`` subtracts those still
    charged there (an explicit decode route already removed its own exit).
    """
    routes = routes or {}
    prefill = phase == "prefill"
    empty = {"pattern": "none", "collectives": [], "total_ms": 0.0, "by_component_ms": {},
             "replaced_common_tp_ms": 0.0}
    moe_groups = [g for g in arch.attn_groups if g.num_experts(arch) > 0]
    if not moe_groups:
        return empty
    records_by_variant = dispatches if dispatches is not None else cell_dispatches(
        arch, hw, common, routes, seq_len, bs, phase, settings)
    if not any(d.steps for d in records_by_variant.values()):
        return {**empty, "pattern": TP_ONLY if common.ep_enabled else "replicated"}

    adp = _attention_dp_size(routes)
    rows_per_engine = seq_len * bs if prefill else bs
    records = []
    replaced_s = 0.0
    patterns = set()
    successors = _moe_layer_successors(arch)
    sp_stack = sequence_parallel_stack(records_by_variant, phase)
    mesh = Mesh.from_shard_config(common)
    first_moe_variant = None
    for _gi, group in arch.ordered_layer_groups():
        if group.num_experts(arch) > 0:
            first_moe_variant = _ffn_label(arch, group)
            break
    for variant, d in records_by_variant.items():
        patterns.add(d.pattern)
        provenance = f"vllm-neuron {d.route} expert route"
        labels = dict(expert_route=d.route, realization=d.realization,
                      dispatch_rows=d.load.tokens if d.load is not None else common.DP * rows_per_engine)
        for step in d.steps:
            records.extend(_step_records(
                f"ffn/{variant}", (step,), int(round(d.layers * step.count_per_layer)), provenance, hw,
                logical_collective=step.operation, **labels, **dict(step.extra)))
        if d.realization in ALL_TO_ALL_REALIZATIONS and not prefill and d.output_lands_in_next_input:
            counts = successors.get(variant, {"attention": 0, "lm_head": 0})
            for consumer in ("attention", "lm_head"):
                if counts[consumer]:
                    records.extend(_step_records(
                        f"ffn/{variant}", restore_steps(d.shape, adp, to_head=consumer == "lm_head"),
                        counts[consumer], provenance, hw, logical_collective="all_gather",
                        restore_consumer=consumer, **labels))
            if sp_stack and variant == first_moe_variant:
                records.extend(_step_records(
                    f"ffn/{variant}", model_input_steps(d.shape, adp), 1, provenance, hw,
                    logical_collective="all_gather", **labels))
        groups_of_variant = [g for g in moe_groups if _ffn_label(arch, g) == variant]
        count = sum(g.count for g in groups_of_variant)
        for replaced in d.replaces:
            if replaced["component"] == "ffn":
                owner = None if prefill else routes.get(("ffn", variant))
                seconds = price_collective(
                    hw, "all_reduce", mesh.tp(), replaced["message_bytes"])["seconds"]
                if owner is None:
                    replaced_s += count * seconds
            else:
                for g in groups_of_variant:
                    owner = routes.get(("attention", _attn_type_label(g)))
                    if owner is None:
                        replaced_s += g.count * price_collective(
                            hw, "all_reduce", mesh.tp(),
                            float(rows_per_engine) * arch.hidden_size * arch.dtype_bytes,
                        )["seconds"]

    collectives = list(_coalesce_collectives(records))
    by_component = defaultdict(float)
    for row in collectives:
        by_component[row["component_id"]] += row["time_ms"]
    return {
        "pattern": "+".join(sorted(patterns)),
        "collectives": collectives,
        "total_ms": sum(row["time_ms"] for row in collectives),
        "by_component_ms": dict(by_component),
        "replaced_common_tp_ms": replaced_s * 1e3,
    }
