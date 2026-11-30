"""Activation-HBM contracts shared by the planner and Hardware Entitlement.

The model floor uses a graph cut around each collective-delimited component. Internal
operator interfaces may stay fused/resident, while each unique external component input
is read once and each external output is written once. ``per_operator`` is an explicit
alternative decomposition: it replaces those graph-cut bytes with every operator
interface and is useful for eager/decomposed execution or Floor(D)-style experiments.

Both policies are built from the same ordered architecture and shape helpers so the
planner's component records and Hardware Entitlement's operator rows cannot drift.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Tuple

from planner.expert_dispatch import ALL_TO_ALL_REALIZATIONS
from planner.segments import _attn_type_label, _ffn_label
from planner.shard import (
    ShardConfig,
    activation_row_divisor,
    activation_width_divisor,
    cp_g,
    expert_dispatch_rows,
    routed_expert_activation_multiplier,
)


COMPONENT_BOUNDARY = "component_boundary"
PER_OPERATOR = "per_operator"
ACTIVATION_IO_POLICIES = (COMPONENT_BOUNDARY, PER_OPERATOR)

ATTN_OPS = ("q_proj", "k_proj", "v_proj", "o_proj")
MLA_ATTN_OPS = ("q_a_proj", "q_b_proj", "kv_a_proj", "kv_b_proj", "o_proj")
MLP_OPS = ("gate_proj", "up_proj", "down_proj")
MOE_PREFIX = "moe_"


@dataclass
class ActivationTraffic:
    """Per-device HBM traffic owned by one compressed component record."""

    input_bytes: float = 0.0
    output_bytes: float = 0.0

    @property
    def total_bytes(self) -> float:
        return self.input_bytes + self.output_bytes

    def add(self, input_bytes: float, output_bytes: float) -> None:
        self.input_bytes += input_bytes
        self.output_bytes += output_bytes


@dataclass(frozen=True)
class BoundaryTensor:
    """One local tensor view crossing a component's registered HBM boundary."""

    tensor_id: str
    elements: float
    storage_bytes: float
    shape_role: str

    @property
    def hbm_bytes(self) -> float:
        return self.elements * self.storage_bytes

    def as_dict(self) -> dict:
        return {
            "tensor_id": self.tensor_id,
            "elements": self.elements,
            "storage_bytes": self.storage_bytes,
            "hbm_bytes": self.hbm_bytes,
            "shape_role": self.shape_role,
        }


@dataclass(frozen=True)
class ActivationInstance:
    """Activation traffic for one ordered component invocation."""

    instance_id: str
    component: str
    variant: str
    boundary_role: str
    input_bytes: float
    output_bytes: float
    inputs: Tuple[BoundaryTensor, ...] = ()
    outputs: Tuple[BoundaryTensor, ...] = ()

    @property
    def total_bytes(self) -> float:
        return self.input_bytes + self.output_bytes

    def as_dict(self) -> dict:
        return {
            "component_id": self.instance_id,
            "component": self.component,
            "variant": self.variant or None,
            "boundary_role": self.boundary_role,
            "component_input_hbm_bytes": self.input_bytes,
            "component_output_hbm_bytes": self.output_bytes,
            "component_activation_hbm_bytes": self.total_bytes,
            "inputs": [tensor.as_dict() for tensor in self.inputs],
            "outputs": [tensor.as_dict() for tensor in self.outputs],
        }


@dataclass(frozen=True)
class ActivationRecord:
    """Cost-equivalent activation instances compressed for the roofline engine."""

    component: str
    variant: str
    boundary_role: str
    instances: Tuple[ActivationInstance, ...]

    @property
    def multiplicity(self) -> int:
        return len(self.instances)

    @property
    def instance_ids(self) -> Tuple[str, ...]:
        return tuple(instance.instance_id for instance in self.instances)

    @property
    def input_bytes(self) -> float:
        return sum(instance.input_bytes for instance in self.instances)

    @property
    def output_bytes(self) -> float:
        return sum(instance.output_bytes for instance in self.instances)


def validate_policy(policy: str) -> str:
    policy = str(policy)
    if policy not in ACTIVATION_IO_POLICIES:
        raise ValueError(
            "activation_io_policy must be one of %r, got %r"
            % (ACTIVATION_IO_POLICIES, policy))
    return policy


def group_of_layer(arch, layer: int):
    """Return the ordered ``(group_index, AttnGroup)`` for one layer."""

    if layer < 0:
        raise IndexError(layer)
    for i, pair in enumerate(arch.ordered_layer_groups()):
        if i == layer:
            return pair
    raise IndexError(layer)


def local_tokens(g, cfg: ShardConfig, op) -> float:
    if not op.is_prefill:
        return float(op.bs)
    return op.n_tok / cp_g(
        cfg, op.regime, g.kv_seq_cap, g.n_kv_heads, g.mla is not None)


def act_io_elems(op_name, arch, g, cfg: ShardConfig, regime: str, inter=None):
    """Per-token input/output elements for one local operator invocation.

    The semantic axis of each width is declared here; ``planner.shard`` is the
    single owner of every TP/CP/EP divisor. Attention heads use TP/CP under DCP
    prefill, K/V stop at their head replication ceiling, and routed experts use
    their local expert-TP degree.
    """

    H = arch.hidden_size
    base = op_name[len(MOE_PREFIX):] if op_name.startswith(MOE_PREFIX) else op_name
    routed = op_name.startswith(MOE_PREFIX) and base != "router"
    if inter is None:
        inter = (g.moe_inter(arch)
                 if routed
                 else g.dense_inter(arch))
    I = inter

    def local(width, axis="replicated", n_heads=0):
        return width / activation_width_divisor(
            axis, cfg, regime, n_heads=n_heads)

    q_heads = local(
        g.n_q_heads * (g.mla.qk_head_dim if g.mla is not None else g.head_dim),
        "heads", g.n_q_heads)
    v_heads = local(
        g.n_q_heads * (g.mla.v_head_dim if g.mla is not None else g.head_dim),
        "heads", g.n_q_heads)
    mla_kv_b_heads = local(
        g.n_q_heads * (
            g.mla.qk_nope_head_dim + g.mla.v_head_dim
            if g.mla is not None else g.head_dim),
        "heads", g.n_q_heads)
    kv_heads = local(
        g.n_kv_heads * g.head_dim, "heads", g.n_kv_heads)
    mlp_axis = "expert_tensor_parallel" if routed else "tensor_parallel"
    local_inter = local(I, mlp_axis)
    local_vocab = local(arch.vocab_size, "vocab")

    if g.mla is not None:
        m = g.mla
        table = {
            "q_a_proj": (H, m.q_lora_rank),
            "q_b_proj": (m.q_lora_rank, q_heads),
            "kv_a_proj": (H, m.kv_cache_dim),
            "kv_b_proj": (m.kv_lora_rank, mla_kv_b_heads),
            "o_proj": (v_heads, H),
            # K/V cache reads are owned by the KV term. The activation interface records
            # the query input and attention output so per-op mode does not charge them twice.
            "sdpa": (q_heads, v_heads),
            "gate_proj": (H, local_inter),
            "up_proj": (H, local_inter),
            "down_proj": (local_inter, H),
            "lm_head": (H, local_vocab),
            "router": (H, g.num_experts(arch)),
        }
        return table[base]

    table = {
        "q_proj": (H, q_heads),
        "k_proj": (H, kv_heads),
        "v_proj": (H, kv_heads),
        "o_proj": (q_heads, H),
        "gate_proj": (H, local_inter),
        "up_proj": (H, local_inter),
        "down_proj": (local_inter, H),
        "sdpa": (q_heads, q_heads),
        "lm_head": (H, local_vocab),
        "router": (H, g.num_experts(arch)),
    }
    return table[base]


def operator_activation_bytes(op_name, arch, g, cfg: ShardConfig, op, plan=None):
    """Per-device ``(input_bytes, output_bytes)`` for one layer's operator row. ``plan`` (the
    layer's ``planner.expert_dispatch.MoeDispatch``) gives the expert and router operators its
    rows and busiest-partition charge, as in the FLOP path."""

    base = op_name[len(MOE_PREFIX):] if op_name.startswith(MOE_PREFIX) else op_name
    tokens = (float(op.lm_head_tokens) if base == "lm_head"
              else local_tokens(g, cfg, op))
    multiplier = 1.0

    if op_name.startswith(MOE_PREFIX) and base != "router":
        multiplier = routed_expert_activation_multiplier(
            cfg, g.experts_per_tok(arch),
            None if plan is None else plan.rows("routed_experts"))
        if plan is not None and plan.load is not None:
            multiplier *= plan.load.flop_charge
    elif op_name.startswith(MOE_PREFIX) and base == "router":
        # the decode router runs inside the fused MoE kernel on the cross-DP gathered rows
        multiplier = (plan.rows("router") if plan is not None
                      else float(expert_dispatch_rows("router", cfg, op.regime)))

    a_in, a_out = act_io_elems(op_name, arch, g, cfg, op.regime)
    scale = arch.dtype_bytes * tokens * multiplier
    return a_in * scale, a_out * scale


def _dedupe_tensors(tensors) -> Tuple[BoundaryTensor, ...]:
    by_id = {}
    for tensor in tensors:
        previous = by_id.setdefault(tensor.tensor_id, tensor)
        if previous != tensor:
            raise ValueError(
                "boundary tensor %r has inconsistent local views" % tensor.tensor_id)
    return tuple(by_id.values())


def _instance(instance_id, component, variant, role, inputs, outputs):
    inputs = _dedupe_tensors(inputs)
    outputs = _dedupe_tensors(outputs)
    return ActivationInstance(
        instance_id=instance_id,
        component=component,
        variant=variant,
        boundary_role=role,
        input_bytes=sum(tensor.hbm_bytes for tensor in inputs),
        output_bytes=sum(tensor.hbm_bytes for tensor in outputs),
        inputs=inputs,
        outputs=outputs,
    )


def _activation_tensor(
        tensor_id, rows, width, arch, cfg, regime,
        row_layout, width_axis, shape_role):
    return BoundaryTensor(
        tensor_id=tensor_id,
        elements=(
            rows
            / activation_row_divisor(row_layout, cfg, regime)
            * width
            / activation_width_divisor(width_axis, cfg, regime)
        ),
        storage_bytes=arch.dtype_bytes,
        shape_role=shape_role,
    )


def _hidden_tensor(
        tensor_id, rows, arch, cfg, regime, row_layout,
        shape_role="hidden"):
    return _activation_tensor(
        tensor_id=tensor_id,
        rows=rows,
        width=arch.hidden_size,
        arch=arch,
        cfg=cfg,
        regime=regime,
        row_layout=row_layout,
        width_axis="hidden",
        shape_role=shape_role,
    )


def _route_execution(component, variant, cfg, op, routes):
    route = (routes or {}).get((component, variant))
    if route is None:
        return cfg, op.regime, 1
    # an expert-parallel MoE route does not widen the rows (its expert grid is the mesh): its body rows
    # come from the dispatch record (_moe_body_rows), so component_dp_size here would charge DP x rows
    # twice; attention-DP / MLP-DP routes widen as before
    return (
        route.shard_config(cfg),
        route.effective_regime(op.regime),
        route.work_multiplier(""),
    )


def _scaled_operating_point(op, multiplier, regime=None):
    return type(op)(
        S=op.S,
        bs=op.bs * multiplier,
        regime=op.regime if regime is None else regime,
        sampled_tokens=(
            op.sampled_tokens * multiplier
            if op.sampled_tokens
            else 0
        ),
    )


def _moe_body_rows(plan, ffn_cfg, ffn_regime, dense_mlp: bool) -> float:
    """Rows the FFN body of a MoE layer reads/writes per engine row: the dispatch record's, else the
    gather fallback. A parallel dense MLP (``dense+moe``) runs on the engine's own rows: a slice of
    the gathered rows under the gather forms, a second tensor next to the received rows under
    all-to-all."""
    rows = (float(plan.activation_rows) if plan is not None
            else float(expert_dispatch_rows("routed_experts", ffn_cfg, ffn_regime)))
    if not dense_mlp:
        return rows
    if plan is not None and plan.realization in ALL_TO_ALL_REALIZATIONS:
        return rows + 1.0
    return max(rows, 1.0)


def _component_boundary_instances(arch, cfg: ShardConfig, op, routes=None, dispatches=None):
    """Build the ordered body-only component graph cut before compression.

    Attention and FFN bodies read the row layout supplied by the framework and
    write one pre-collective partial. Standard prefill uses the familiar
    AllGather/body/ReduceScatter bracket. Decode component DP instead keeps a
    gathered-batch state and closes each sharded projection with the component
    TP-group AllReduce. Inter-component ``_dp_transition`` collectives are priced
    by ``planner.routes`` rather than hidden inside this activation floor. The
    lm_head reads sampled final-hidden rows and materializes its local logit shard.
    """

    instances: List[ActivationInstance] = []
    ordered = list(arch.ordered_layer_groups())
    if not ordered:
        return instances

    rows = float(op.n_tok)

    for layer, (_gi, g) in enumerate(ordered):
        attention_variant = _attn_type_label(g)
        attention_cfg, attention_regime, attention_rows = _route_execution(
            "attention", attention_variant, cfg, op, routes)
        attention_input = _hidden_tensor(
            "layer.%d.attention.input" % layer,
            rows * attention_rows, arch, attention_cfg, attention_regime,
            "attention_body", "component_input")
        attention_output = _hidden_tensor(
            "layer.%d.attention.partial" % layer,
            rows * attention_rows, arch, attention_cfg, attention_regime,
            "attention_body", "component_output")
        instances.append(_instance(
            "layer.%d.attention" % layer,
            "attention",
            attention_variant,
            "body",
            [attention_input],
            [attention_output],
        ))

        if g.dense_inter(arch) > 0 or g.num_experts(arch) > 0:
            ffn_variant = _ffn_label(arch, g)
            ffn_cfg, ffn_regime, ffn_rows = _route_execution(
                "ffn", ffn_variant, cfg, op, routes)
            if g.num_experts(arch) > 0:
                # the MoE body reads the rows its dispatch delivers and writes their partial
                ffn_rows = ffn_rows * _moe_body_rows(
                    (dispatches or {}).get(ffn_variant), ffn_cfg, ffn_regime, g.dense_inter(arch) > 0)
            ffn_input = _hidden_tensor(
                "layer.%d.ffn.input" % layer,
                rows * ffn_rows, arch, ffn_cfg, ffn_regime,
                "ffn_body", "component_input")
            ffn_output = _hidden_tensor(
                "layer.%d.ffn.partial" % layer,
                rows * ffn_rows, arch, ffn_cfg, ffn_regime,
                "ffn_body", "component_output")
            instances.append(_instance(
                "layer.%d.ffn" % layer,
                "ffn",
                ffn_variant,
                "body",
                [ffn_input],
                [ffn_output],
            ))

    lm_cfg, lm_regime, lm_rows = _route_execution(
        "lm_head", "", cfg, op, routes)
    sampled_rows = float(op.lm_head_tokens) * lm_rows
    head_inputs = [
        _hidden_tensor(
            "final.hidden.sampled",
            sampled_rows,
            arch,
            lm_cfg,
            lm_regime,
            "sampled",
            "sampled_final_hidden")
    ]
    logits = _activation_tensor(
        tensor_id="lm_head.local_logits",
        rows=sampled_rows,
        width=arch.vocab_size,
        arch=arch,
        cfg=lm_cfg,
        regime=lm_regime,
        row_layout="sampled",
        width_axis="vocab",
        shape_role="local_logits",
    )
    instances.append(_instance(
        "lm_head",
        "lm_head",
        "",
        "final",
        head_inputs,
        [logits],
    ))
    return instances


def _per_operator_instances(arch, cfg: ShardConfig, op, routes=None, dispatches=None):
    instances: List[ActivationInstance] = []
    ordered = list(arch.ordered_layer_groups())
    for layer, (_gi, g) in enumerate(ordered):
        attention_variant = _attn_type_label(g)
        attention_cfg, attention_regime, attention_rows = _route_execution(
            "attention", attention_variant, cfg, op, routes)
        attention_op = _scaled_operating_point(
            op, attention_rows, attention_regime)
        attn_in = 0.0
        attn_out = 0.0
        attn_ops = MLA_ATTN_OPS if g.mla is not None else ATTN_OPS
        for op_name in attn_ops:
            if (op_name == "v_proj" and arch.attention_k_eq_v
                    and g.kv_seq_cap is None and g.mla is None):
                continue
            a_in, a_out = operator_activation_bytes(
                op_name, arch, g, attention_cfg, attention_op)
            attn_in += a_in
            attn_out += a_out
        a_in, a_out = operator_activation_bytes(
            "sdpa", arch, g, attention_cfg, attention_op)
        attn_in += a_in
        attn_out += a_out
        instances.append(ActivationInstance(
            instance_id="layer.%d.attention" % layer,
            component="attention",
            variant=attention_variant,
            boundary_role="operator_interfaces",
            input_bytes=attn_in,
            output_bytes=attn_out,
        ))

        ffn_in = 0.0
        ffn_out = 0.0
        ffn_variant = _ffn_label(arch, g)
        ffn_cfg, ffn_regime, ffn_rows = _route_execution(
            "ffn", ffn_variant, cfg, op, routes)
        ffn_op = _scaled_operating_point(op, ffn_rows, ffn_regime)
        if g.dense_inter(arch) > 0:
            for op_name in MLP_OPS:
                a_in, a_out = operator_activation_bytes(
                    op_name, arch, g, ffn_cfg, ffn_op)
                ffn_in += a_in
                ffn_out += a_out
        if g.num_experts(arch) > 0:
            plan = (dispatches or {}).get(ffn_variant)
            for op_name in MLP_OPS:
                a_in, a_out = operator_activation_bytes(
                    MOE_PREFIX + op_name, arch, g, ffn_cfg, ffn_op, plan)
                ffn_in += a_in
                ffn_out += a_out
            a_in, a_out = operator_activation_bytes(
                MOE_PREFIX + "router", arch, g, ffn_cfg, ffn_op, plan)
            ffn_in += a_in
            ffn_out += a_out
        if ffn_in or ffn_out:
            instances.append(ActivationInstance(
                instance_id="layer.%d.ffn" % layer,
                component="ffn",
                variant=ffn_variant,
                boundary_role="operator_interfaces",
                input_bytes=ffn_in,
                output_bytes=ffn_out,
            ))

    if ordered:
        _gi, last = ordered[-1]
        lm_cfg, lm_regime, lm_rows = _route_execution(
            "lm_head", "", cfg, op, routes)
        lm_op = _scaled_operating_point(op, lm_rows, lm_regime)
        a_in, a_out = operator_activation_bytes(
            "lm_head", arch, last, lm_cfg, lm_op)
        instances.append(ActivationInstance(
            instance_id="lm_head",
            component="lm_head",
            variant="",
            boundary_role="operator_interfaces",
            input_bytes=a_in,
            output_bytes=a_out,
        ))
    return instances


def activation_instances(arch, cfg: ShardConfig, op, policy=None, routes=None,
                         dispatches=None):
    """Return exact ordered component invocations under the selected HBM policy."""

    policy = validate_policy(policy or getattr(
        arch, "activation_io_policy", COMPONENT_BOUNDARY))
    if policy == COMPONENT_BOUNDARY:
        return _component_boundary_instances(arch, cfg, op, routes, dispatches)
    return _per_operator_instances(arch, cfg, op, routes, dispatches)


def activation_records(arch, cfg: ShardConfig, op, policy=None, routes=None,
                       dispatches=None):
    """Compress only instances with equal component, variant, role, and byte geometry."""

    grouped = {}
    order = []
    for instance in activation_instances(arch, cfg, op, policy, routes, dispatches):
        key = (
            instance.component,
            instance.variant,
            instance.boundary_role,
            instance.input_bytes,
            instance.output_bytes,
        )
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(instance)
    return [
        ActivationRecord(
            component=key[0],
            variant=key[1],
            boundary_role=key[2],
            instances=tuple(grouped[key]),
        )
        for key in order
    ]


def activation_traffic(arch, cfg: ShardConfig, op, policy=None, routes=None):
    """Return reporting totals keyed by the pre-existing component/variant axis."""

    out: Dict[Tuple[str, str], ActivationTraffic] = defaultdict(ActivationTraffic)
    for instance in activation_instances(arch, cfg, op, policy, routes):
        out[(instance.component, instance.variant)].add(
            instance.input_bytes, instance.output_bytes)
    return dict(out)
