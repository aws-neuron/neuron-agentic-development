"""Section 3 -- per-device totals + cost model.

per_device_totals(segments, cfg, regime, op, meta) -> {component: Triple}
  Combines §1 segments x §2 divisors x operating point (S, bs). One uniform per-segment form,
  eval factors gated by quantity (§3.1 "what scales what"). Sums into semantic-component
  reporting totals, each a (weight_bytes, kv_bytes, activation_bytes, flops) Triple.

step_time(component_totals, hw, comm_ms) -> StepCost
  Applies one roofline max((weight+kv+component activation)/BW, flop/TE) to every supplied
  cost record, then serializes the records and adds communication.
  ``apply_activation_records`` attaches the ordered component-body activation records and
  recompresses cost-equivalent instances. Reporting then clubs those already-costed records
  by ``(component, variant)`` without applying a second roofline maximum.

meta : {attn_type_label -> (n_kv, is_mla)} so the divisor layer can apply the KV ceiling /
       cp_g per attention-type without cost.py importing arch internals.
"""

from __future__ import annotations

import functools
import math
from collections import defaultdict
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

from entitlement_formulas import active_attention_pairs
from planner.segments import Segment
from planner import shard

if TYPE_CHECKING:  # routes imports this module; the names are only used in annotations
    from planner.routes import ComponentRoute, RouteKey
from planner.shard import ShardConfig, Regime


CERTIFIED_ENGINE_SCOPE = ("te", "hbm")


@dataclass(frozen=True)
class ComponentRecordKey:
    """Identity for one cost-equivalent set of serialized component instances."""

    component: str
    variant: str = ""
    qualifier: str = ""


def load_seconds(hbm_bytes: float, kv_bytes: float, hw) -> float:
    """The HBM time of ``hbm_bytes``, of which ``kv_bytes`` are KV-cache reads: each byte class at
    the bandwidth it achieves (run-spec ``mbu`` for weights and activations, ``mbu_kv`` for the KV
    cache; 1.0, the default, is the bound). The one place the HBM bound is formed."""
    bw = hw.hbm_bw_bytes_per_s
    mbu = getattr(hw, "hbm_utilization", 1.0)
    mbu_kv = getattr(hw, "kv_hbm_utilization", 1.0)
    if mbu == mbu_kv:
        return hbm_bytes / (bw * mbu)
    return (hbm_bytes - kv_bytes) / (bw * mbu) + kv_bytes / (bw * mbu_kv)


def kv_time_weight(hw) -> float:
    """What a KV byte costs in time against a weight or activation byte: mbu / mbu_kv (1.0 at the bound)."""
    return getattr(hw, "hbm_utilization", 1.0) / getattr(hw, "kv_hbm_utilization", 1.0)


def hbm_binding(weight_bytes: float, kv_bytes: float, activation_bytes: float, kv_weight: float = 1.0) -> str:
    """The HBM sub-term that explains most of a load time: the byte classes ranked by their time at the
    bandwidth each achieves (``kv_weight`` is ``kv_time_weight``); weight, then kv, then activation on ties."""
    return max(("weight_load", weight_bytes), ("kv_load", kv_bytes * kv_weight),
               ("activation_load", activation_bytes), key=lambda item: item[1])[0]


@dataclass
class Triple:
    # weight_bytes are the weight bytes READ per step. They equal the resident bytes except for a
    # routed-expert block, which reads only its active local experts; weight_resident_bytes holds
    # the resident bytes then (None => equal to the read).
    weight_bytes: float = 0.0
    kv_bytes: float = 0.0
    activation_input_bytes: float = 0.0
    activation_output_bytes: float = 0.0
    flops: float = 0.0
    layers: int = 0                # multiplicity (layer count) for this (component, type)
    instance_ids: Tuple[str, ...] = ()
    weight_resident_bytes: Optional[float] = None
    # the routed-expert part of ``weight_bytes`` (the busiest rank's active local experts)
    routed_expert_read_bytes: float = 0.0

    @property
    def resident_weight_bytes(self) -> float:
        return self.weight_bytes if self.weight_resident_bytes is None \
            else self.weight_resident_bytes

    def __iadd__(self, o: "Triple") -> "Triple":
        if self.weight_resident_bytes is not None or o.weight_resident_bytes is not None:
            self.weight_resident_bytes = self.resident_weight_bytes + o.resident_weight_bytes
        self.weight_bytes += o.weight_bytes
        self.kv_bytes += o.kv_bytes
        self.activation_input_bytes += o.activation_input_bytes
        self.activation_output_bytes += o.activation_output_bytes
        self.flops += o.flops
        self.layers += o.layers
        self.instance_ids += o.instance_ids
        self.routed_expert_read_bytes += o.routed_expert_read_bytes
        return self

    @property
    def activation_bytes(self) -> float:
        return self.activation_input_bytes + self.activation_output_bytes

    @property
    def hbm_bytes(self) -> float:
        return self.weight_bytes + self.kv_bytes + self.activation_bytes

    @property
    def ai(self) -> float:
        """Arithmetic intensity: FLOPs / mandatory HBM bytes -- the roofline
        x-axis for this triple. A property (derived from the triple's own fields), so it is
        defined once here in §3 and consumed, never recomputed, downstream."""
        return self.flops / self.hbm_bytes if self.hbm_bytes else 0.0

    def times(self, hw) -> dict:
        """load_ms (mandatory HBM / BW), flop_ms (FLOPs / TE peak), and max (§3.2)."""
        load_ms = load_seconds(self.hbm_bytes, self.kv_bytes, hw) * 1e3
        flop_ms = self.flops / hw.te_peak_flops * 1e3
        return {"load_ms": load_ms, "flop_ms": flop_ms, "time_ms": max(load_ms, flop_ms),
                "per_layer_ms": max(load_ms, flop_ms) / self.layers if self.layers else 0.0,
                "ai": self.ai,
                "bound": hbm_binding(self.weight_bytes, self.kv_bytes, self.activation_bytes, kv_time_weight(hw))
                if load_ms >= flop_ms else "flop"}


@dataclass
class OperatingPoint:
    S: int
    bs: int
    regime: Regime = "decode"           # decode | prefill | prefill_dcp
    sampled_tokens: int = 0             # lm_head positions; 0 => derive (one per sequence = bs)

    @property
    def is_prefill(self) -> bool:
        return self.regime in ("prefill", "prefill_dcp")

    @property
    def n_tok(self) -> int:
        return self.S * self.bs if self.is_prefill else self.bs

    @property
    def lm_head_tokens(self) -> int:
        if self.sampled_tokens:
            return self.sampled_tokens
        # lm_head projects only the SAMPLED positions (a real stack index_selects the
        # sampling positions before the logit projection -- vllm-neuron gemma4 model.py):
        #   prefill -> the last position per sequence only = bs;
        #   decode  -> every decoded position = n_tok (q_len*bs; q_len=1 today, >1 for MTP).
        return self.bs if self.is_prefill else self.n_tok


def eff_ctx(cap: Optional[int], S: int) -> int:
    """Canonical §3 derived quantity: tokens a segment caches/attends over. cap None => full S."""
    return S if cap is None else min(S, cap)


def _meta_for(seg: Segment, meta: Dict[str, Tuple[int, bool]]) -> Tuple[int, bool]:
    return meta.get(seg.layer_type, (0, False))


def per_type_totals(
    weight_segs: List[Segment],
    kv_segs: List[Segment],
    flop_segs: List[Segment],
    cfg: ShardConfig,
    op: OperatingPoint,
    meta: Dict[str, Tuple[int, bool]],
    dtype_bytes: int,
    weight_dtype_bytes: Optional[float] = None,
    vocab_table_effective_dtype_bytes: Optional[float] = None,
    routes: Optional[Dict[RouteKey, ComponentRoute]] = None,
    dispatches: Optional[dict] = None,
    expert_weight_dtype_bytes: Optional[float] = None,
    embed_read_bytes: Optional[float] = None,
) -> Dict[Tuple[str, str], Triple]:
    """§3.1 step 2: per-device work keyed by (component, layer_type) -- e.g.
    ('attention','sliding'), ('attention','global'), ('ffn','dense'), ('lm_head',''). This is
    the finest aggregation the design defines; per-component (step 3) is a roll-up of it
    (`roll_up_components`). Also records `layers` (multiplicity) per key for per-layer views.
    ``dispatches``: the ``planner.expert_dispatch.MoeDispatch`` of each MoE FFN variant (rows,
    busiest-partition charge, expert weight read fraction). ``embed_read_bytes``: the unsharded
    vocab-table bytes the step reads when they differ from the resident table (an untied model:
    ``entitlement_formulas.embed_read_bytes``); None => the resident table."""
    out: Dict[Tuple[str, str], Triple] = defaultdict(Triple)
    layers: Dict[Tuple[str, str], int] = defaultdict(int)
    plans = dispatches or {}

    def K(s):
        return (s.component, s.layer_type)

    def execution(s):
        route = (routes or {}).get(K(s))
        if route is None:
            return cfg, op.regime, 1
        return (
            route.shard_config(cfg, s.cls, s.quantity),
            route.effective_regime(op.regime),
            route.work_multiplier(s.cls, s.quantity),
        )

    for s in weight_segs:
        n_kv, is_mla = _meta_for(s, meta)
        seg_cfg, regime, _work_multiplier = execution(s)
        d = shard.weight_divisor(
            s.cls, seg_cfg, regime, n_kv=n_kv, is_mla=is_mla)
        common_w_bytes = dtype_bytes if weight_dtype_bytes is None else weight_dtype_bytes
        w_bytes = (vocab_table_effective_dtype_bytes
                   if s.cls == "embed" and vocab_table_effective_dtype_bytes is not None
                   else common_w_bytes)
        if s.cls == "routed_experts" and expert_weight_dtype_bytes is not None:
            # the routed experts' own served precision (MXFP4 experts under bf16 dense weights)
            w_bytes = expert_weight_dtype_bytes
        resident = s.multiplicity * s.unit * w_bytes / d
        read = resident
        if s.cls == "embed" and embed_read_bytes is not None:
            # an untied model streams its lm_head table and gathers one embedding row per input
            # token; both tables stay resident
            read = s.multiplicity * embed_read_bytes / d
        plan = plans.get(s.layer_type) if s.component == "ffn" else None
        if s.cls == "routed_experts" and plan is not None and plan.load is not None:
            read = resident * plan.load.weight_read_fraction
        triple = out[K(s)]
        if read != resident or triple.weight_resident_bytes is not None:
            triple.weight_resident_bytes = triple.resident_weight_bytes + resident
        triple.weight_bytes += read
        if s.cls == "routed_experts":
            triple.routed_expert_read_bytes += read
        layers[K(s)] = max(layers[K(s)], s.multiplicity)

    for s in kv_segs:
        n_kv, is_mla = _meta_for(s, meta)
        seg_cfg, regime, _work_multiplier = execution(s)
        d = shard.kv_cache_divisor(
            seg_cfg, regime, s.cap, n_kv, is_mla)
        out[K(s)].kv_bytes += s.multiplicity * s.unit / d * eff_ctx(s.cap, op.S) * op.bs
        layers[K(s)] = max(layers[K(s)], s.multiplicity)

    for s in flop_segs:
        n_kv, is_mla = _meta_for(s, meta)
        seg_cfg, regime, work_multiplier = execution(s)
        d = shard.flop_divisor(
            s.cls, seg_cfg, regime, cap=s.cap, n_kv=n_kv, is_mla=is_mla)
        # the dispatch record's rows per engine row, and the busiest partition's routed charge
        plan = plans.get(s.layer_type) if s.component == "ffn" else None
        charge = 1.0
        if plan is not None and s.cls in ("routed_experts", "router"):
            work_multiplier *= plan.rows(s.cls)
            if s.cls == "routed_experts" and plan.load is not None:
                charge = plan.load.flop_charge
        else:
            work_multiplier *= shard.expert_dispatch_rows(s.cls, seg_cfg, regime)
        if s.ctx_scaled:
            # Attention score/value contractions scale with ACTIVE causal pairs.
            # A dense ``S * eff_ctx`` rectangle includes masked future positions
            # during prefill and is not mandatory semantic work.
            positions = (
                active_attention_pairs(op.S, s.cap) * op.bs
                if op.is_prefill
                else eff_ctx(s.cap, op.S) * op.bs
            )
            val = (
                s.multiplicity * s.unit / d
                * positions * work_multiplier
            )
        else:
            tokens = op.lm_head_tokens if s.sampled_only else op.n_tok
            val = (
                s.multiplicity * s.unit / d
                * tokens * work_multiplier
            )
        out[K(s)].flops += val * charge
        layers[K(s)] = max(layers[K(s)], s.multiplicity)

    for k in out:
        out[k].layers = layers[k]
    return dict(out)


def apply_activation_records(per_type, activation_records):
    """Attach activation HBM after expanding each base type to cost-equivalent records.

    The segment engine intentionally compresses identical layers. Split the base
    TE/weight/KV work evenly over represented component-body instances, then recompress
    only records with equal activation geometry. The generic split remains useful for
    architectures whose instances of one model variant have different body layouts.
    """

    by_base = defaultdict(list)
    for record in activation_records:
        by_base[(record.component, record.variant)].append(record)

    missing = set(by_base) - set(per_type)
    if missing:
        raise ValueError(
            "activation records have no base TE/HBM component work: %r"
            % sorted(missing))

    out = {}
    for base_key, triple in per_type.items():
        records = by_base.get(base_key)
        if not records:
            out[ComponentRecordKey(*base_key)] = triple
            continue
        if triple.activation_bytes:
            raise ValueError(
                "%r already contains activation bytes before record expansion"
                % (base_key,))

        expected = triple.layers or 1
        represented = sum(record.multiplicity for record in records)
        if represented != expected:
            raise ValueError(
                "%r has %d segment instances but %d activation instances"
                % (base_key, expected, represented))

        role_counts = defaultdict(int)
        for record in records:
            role_counts[record.boundary_role] += 1
        role_seen = defaultdict(int)
        split_required = len(records) > 1
        for record in records:
            role_seen[record.boundary_role] += 1
            qualifier = ""
            if split_required:
                qualifier = record.boundary_role
                if role_counts[record.boundary_role] > 1:
                    qualifier += ".%d" % role_seen[record.boundary_role]
            fraction = record.multiplicity / expected
            key = ComponentRecordKey(
                component=record.component,
                variant=record.variant,
                qualifier=qualifier,
            )
            out[key] = Triple(
                weight_bytes=triple.weight_bytes * fraction,
                kv_bytes=triple.kv_bytes * fraction,
                activation_input_bytes=record.input_bytes,
                activation_output_bytes=record.output_bytes,
                flops=triple.flops * fraction,
                layers=record.multiplicity,
                instance_ids=record.instance_ids,
                weight_resident_bytes=(
                    None if triple.weight_resident_bytes is None
                    else triple.weight_resident_bytes * fraction),
                routed_expert_read_bytes=triple.routed_expert_read_bytes * fraction,
            )
    return out


def _component_key_parts(key):
    if isinstance(key, ComponentRecordKey):
        return key.component, key.variant, key.qualifier
    if isinstance(key, tuple):
        if len(key) == 2:
            return key[0], key[1], ""
        if len(key) == 3:
            return key
    return key, "", ""


def roll_up_components(per_type: Dict[Tuple[str, str], Triple]) -> Dict[str, Triple]:
    """Sum per-(component, variant) triples for aggregate byte/FLOP reporting.

    This roll-up is deliberately not used for latency: applying a roofline after variants have
    been combined can hide a compute-bound variant under a memory-bound one. ``step_time`` costs
    the unrolled records first. Component names remain opaque here so new components require no
    cost-model change.
    """
    out: Dict[str, Triple] = defaultdict(Triple)
    for key, t in per_type.items():
        comp, _variant, _qualifier = _component_key_parts(key)
        out[comp] += t
    return dict(out)


def per_device_totals(weight_segs, kv_segs, flop_segs, cfg, op, meta, dtype_bytes,
                      weight_dtype_bytes=None, vocab_table_effective_dtype_bytes=None,
                      routes=None):
    """Per-device aggregate work per component. Not a latency composition."""
    return roll_up_components(
        per_type_totals(weight_segs, kv_segs, flop_segs, cfg, op, meta, dtype_bytes,
                        weight_dtype_bytes, vocab_table_effective_dtype_bytes, routes))


# --- §3.2 cost model -----------------------------------------------------------

@dataclass
class ComponentCost:
    component: str
    variant: str
    load_ms: float
    flop_ms: float
    weight_bytes: float
    kv_bytes: float
    activation_input_bytes: float = 0.0
    activation_output_bytes: float = 0.0
    flops: float = 0.0
    layers: int = 0
    qualifier: str = ""
    instance_ids: Tuple[str, ...] = ()
    source_records: Tuple["ComponentCost", ...] = ()
    resident_weight_bytes: Optional[float] = None
    kv_weight: float = 1.0           # a KV byte's time against a weight byte (``kv_time_weight``)

    @classmethod
    def summarize(cls, records):
        """Roll one component variant up after every source record has been costed."""

        records = tuple(records)
        if not records:
            raise ValueError("a component summary needs at least one cost record")
        identities = {
            (record.component, record.variant)
            for record in records
        }
        if len(identities) != 1:
            raise ValueError(
                "component summaries cannot mix component variants: %r"
                % sorted(identities))

        def total(field):
            return sum(getattr(record, field) for record in records)

        return cls(
            component=records[0].component,
            variant=records[0].variant,
            load_ms=total("load_ms"),
            flop_ms=total("flop_ms"),
            weight_bytes=total("weight_bytes"),
            kv_bytes=total("kv_bytes"),
            activation_input_bytes=total("activation_input_bytes"),
            activation_output_bytes=total("activation_output_bytes"),
            flops=total("flops"),
            layers=total("layers"),
            instance_ids=tuple(
                instance_id
                for record in records
                for instance_id in record.instance_ids
            ),
            source_records=records,
            resident_weight_bytes=sum(record.resident_bytes for record in records),
            kv_weight=records[0].kv_weight,
        )

    @property
    def resident_bytes(self) -> float:
        """Resident (capacity) weight bytes; equal to the read bytes unless a kernel reads
        only part of the resident weights."""
        return self.weight_bytes if self.resident_weight_bytes is None \
            else self.resident_weight_bytes

    @property
    def name(self) -> str:
        """Stable record identity. The cost model treats both fields as opaque labels."""
        name = f"{self.component}/{self.variant}" if self.variant else self.component
        return f"{name}@{self.qualifier}" if self.qualifier else name

    @property
    def time_ms(self) -> float:
        if self.source_records:
            return sum(record.time_ms for record in self.source_records)
        return max(self.load_ms, self.flop_ms)

    @property
    def activation_bytes(self) -> float:
        return self.activation_input_bytes + self.activation_output_bytes

    @property
    def hbm_bytes(self) -> float:
        return self.weight_bytes + self.kv_bytes + self.activation_bytes

    @property
    def ai(self) -> float:
        """Arithmetic intensity for this component: FLOPs / mandatory HBM bytes."""
        return self.flops / self.hbm_bytes if self.hbm_bytes else 0.0

    @property
    def binding_engine(self) -> str:
        if self.source_records:
            engines = {
                record.binding_engine for record in self.source_records
            }
            return next(iter(engines)) if len(engines) == 1 else "mixed"
        return "te" if self.flop_ms > self.load_ms else "hbm"

    @property
    def binding(self) -> str:
        if self.source_records:
            bindings = {record.binding for record in self.source_records}
            return next(iter(bindings)) if len(bindings) == 1 else "mixed"
        # Load vs flop; the byte source with the most time is diagnostic within a binding HBM term.
        if self.flop_ms > self.load_ms:
            return "flop"
        return hbm_binding(self.weight_bytes, self.kv_bytes, self.activation_bytes, self.kv_weight)

    def as_dict(self) -> dict:
        """Serializable component record shared by the planner and Hardware Entitlement."""
        cost_records = self.source_records or (self,)
        return {
            "component_id": self.name,
            "component": self.component,
            "variant": self.variant or None,
            "boundary_role": self.qualifier or None,
            "multiplicity": self.layers,
            "instance_ids": list(self.instance_ids),
            "cost_record_count": len(cost_records),
            "cost_records": [record.name for record in cost_records],
            "flops": self.flops,
            "weight_bytes": self.weight_bytes,
            "resident_weight_bytes": self.resident_bytes,
            "kv_bytes": self.kv_bytes,
            "component_input_hbm_bytes": self.activation_input_bytes,
            "component_output_hbm_bytes": self.activation_output_bytes,
            "component_activation_hbm_bytes": self.activation_bytes,
            "mandatory_hbm_bytes": self.hbm_bytes,
            # Backward-compatible alias used by current report consumers.
            "hbm_bytes": self.hbm_bytes,
            "te_ms": self.flop_ms,
            "hbm_ms": self.load_ms,
            "floor_ms": self.time_ms,
            "floor_policy": (
                "sum_cost_record_floors"
                if self.source_records
                else "single_cost_record_max"),
            "per_instance_ms": self.time_ms / self.layers if self.layers else self.time_ms,
            "arith_intensity": self.ai,
            "binding_engine": self.binding_engine,
            "binding": self.binding,
        }


@dataclass
class StepCost:
    components: List[ComponentCost]
    comm_ms: float
    activation_io_policy: str = None

    @property
    def component_floor_ms(self) -> float:
        return sum(c.time_ms for c in self.components)

    @property
    def step_ms(self) -> float:
        return self.component_floor_ms + self.comm_ms

    def component_summaries(self) -> List[ComponentCost]:
        """Club costed boundary roles into one reported row per component variant."""

        grouped = {}
        order = []
        for component in self.components:
            key = (component.component, component.variant)
            if key not in grouped:
                grouped[key] = []
                order.append(key)
            grouped[key].append(component)
        return [
            ComponentCost.summarize(grouped[key])
            for key in order
        ]

    def grouped_components(self) -> dict:
        """Roll reported variants up by semantic component for step-level display."""
        out = {}
        bindings = defaultdict(set)
        records = defaultdict(list)
        for c in self.component_summaries():
            g = out.setdefault(c.component, {
                "time_ms": 0.0,
                "load_ms": 0.0,
                "flop_ms": 0.0,
                "weight_bytes": 0.0,
                "kv_bytes": 0.0,
                "activation_input_bytes": 0.0,
                "activation_output_bytes": 0.0,
                "flops": 0.0,
            })
            g["time_ms"] += c.time_ms
            g["load_ms"] += c.load_ms
            g["flop_ms"] += c.flop_ms
            g["weight_bytes"] += c.weight_bytes
            g["kv_bytes"] += c.kv_bytes
            g["activation_input_bytes"] += c.activation_input_bytes
            g["activation_output_bytes"] += c.activation_output_bytes
            g["flops"] += c.flops
            bindings[c.component].add(c.binding)
            records[c.component].append(c.name)

        for name, g in out.items():
            g["activation_bytes"] = (
                g["activation_input_bytes"] + g["activation_output_bytes"])
            denom = g["weight_bytes"] + g["kv_bytes"] + g["activation_bytes"]
            g["ai"] = g["flops"] / denom if denom else 0.0
            g["binding"] = (next(iter(bindings[name]))
                            if len(bindings[name]) == 1 else "mixed")
            g["records"] = records[name]
        return out

    def _binding(self, grouped) -> str:
        if not grouped:
            raise ValueError("step binding requires at least one TE/HBM component")
        best_name, best = max(grouped.items(), key=lambda item: item[1]["time_ms"])
        return f"{best_name}:{best['binding']}"

    @property
    def binding(self) -> str:
        """The semantic TE/HBM component contributing the most serialized floor time."""
        return self._binding(self.grouped_components())

    def component_composition(self) -> dict:
        summaries = self.component_summaries()
        te_ms = sum(c.flop_ms for c in self.components)
        hbm_ms = sum(c.load_ms for c in self.components)
        return {
            "engine_scope": list(CERTIFIED_ENGINE_SCOPE),
            "within_component_policy": "ideal_overlap_max",
            "between_component_policy": "serialized_sum",
            "collectives_included": False,
            "activation_io_policy": self.activation_io_policy,
            "component_count": sum(c.layers if c.layers else 1 for c in self.components),
            "component_record_count": len(summaries),
            "cost_record_count": len(self.components),
            "reported_record_policy": "component_variant_after_costing",
            "engine_totals_ms": {"te": te_ms, "hbm": hbm_ms},
            "global_engine_floor_ms": max(te_ms, hbm_ms),
            "component_floor_ms": self.component_floor_ms,
        }

    def as_dict(self) -> dict:
        grouped = self.grouped_components()
        return {
            "step_ms": self.step_ms,
            "comm_ms": self.comm_ms,
            "binding": self._binding(grouped),
            "components": grouped,
        }


def step_time(
    component_totals,
    hw,
    comm_ms: float,
    activation_io_policy=None,
) -> StepCost:
    """Apply the roofline to every supplied component record, then serialize.

    Keys may be ``(component, variant)`` records from :func:`per_type_totals`, or bare
    component names for callers that only have one record per component. No component or
    variant name is hard-coded here.
    """
    te = hw.te_peak_flops
    comps = []
    for key, t in component_totals.items():
        component, variant, qualifier = _component_key_parts(key)
        load_ms = load_seconds(t.hbm_bytes, t.kv_bytes, hw) * 1e3
        flop_ms = t.flops / te * 1e3
        comps.append(ComponentCost(
            component=str(component),
            variant=str(variant),
            load_ms=load_ms,
            flop_ms=flop_ms,
            weight_bytes=t.weight_bytes,
            kv_bytes=t.kv_bytes,
            activation_input_bytes=t.activation_input_bytes,
            activation_output_bytes=t.activation_output_bytes,
            flops=t.flops,
            layers=t.layers,
            qualifier=str(qualifier),
            instance_ids=t.instance_ids,
            resident_weight_bytes=t.weight_resident_bytes,
            kv_weight=kv_time_weight(hw),
        ))
    return StepCost(
        comps, comm_ms,
        activation_io_policy=activation_io_policy)


# =============================================================================================
# Routing statistics and the expert roofline (MoE)
# =============================================================================================
#
# Active experts per step: the union of every token's top-k experts in the step. Under uniform routing
# (the balanced case: every partition carries an equal share of the tokens) the roofline charges a
# partition's mean routed (token, expert) pairs and reads the weights of each expected active local
# expert once, in closed form; the busiest-partition term exists only under a measured routing
# histogram (the traffic section below), where the step waits for the hot experts' partition.


def active_fraction(tokens: float, top_k: int, experts: int) -> float:
    """Expected fraction of experts active in a step of ``tokens`` tokens: each expert is picked
    by a token with probability ``top_k / experts``, so ``P(inactive) = (1 - top_k / experts) ** tokens``."""
    if tokens <= 0 or experts <= 0 or top_k <= 0:
        return 0.0
    p = min(float(top_k) / experts, 1.0)
    return 1.0 - (1.0 - p) ** tokens


# Within this share of the cap the busiest partition is taken to have every local expert active.
SATURATED_ACTIVE_TOLERANCE = 1e-4


@dataclass(frozen=True)
class ExpertLoad:
    """One MoE layer's routing on one of ``partitions`` expert partitions: the routed (token, expert)
    pairs and the active local experts it charges. Under uniform routing every partition carries the
    mean (``expert_load``); under a measured histogram the charged partition is the expected busiest
    one (``traffic_expert_load``); ``balanced`` charges the mean partition instead (prefill under uniform
    routing, and the hardware-entitlement floor). ``idle_partitions`` (the expected number of partitions no
    token routes to in a layer) and ``partition_duty`` (the mean partition's pairs over the charged
    partition's: the share of the expert phase an average rank is busy) describe the pool's sparseness; they
    change no price."""

    tokens: int
    top_k: int
    experts: int
    partitions: int
    local_experts: int
    mean_pairs: float
    max_pairs: float
    cap: float
    mean_active: float
    max_active: float
    balanced: bool = False
    method: str = ""
    idle_partitions: float = 0.0

    @property
    def charged_pairs(self) -> float:
        """The routed pairs of the charged partition: the rows its experts receive."""
        return self.mean_pairs if self.balanced else self.max_pairs

    @property
    def active_local_experts(self) -> float:
        return self.mean_active if self.balanced else self.max_active

    @property
    def flop_charge(self) -> float:
        """The charged routed pairs over the balanced mean: scales the balanced routed FLOPs. Every expert rank is
        priced at its routed pairs on every realization (the entitlement); a kernel that computes more pairs than it
        is routed (today's all-expert decode kernel) is not priced here."""
        return self.charged_pairs / self.mean_pairs if self.mean_pairs > 0 else 1.0

    @property
    def weight_read_fraction(self) -> float:
        """The share of the local expert bytes the charged partition reads (its active experts)."""
        return self.active_local_experts / self.local_experts if self.local_experts else 1.0

    @property
    def skew_factor(self) -> float:
        """The charged partition's routed pairs over the even share: 1 for balanced routing, the histogram's
        derived factor per expert degree, the run-spec's scalar, cap / mean for the worst case."""
        return self.charged_pairs / self.mean_pairs if self.mean_pairs > 0 else 1.0

    @property
    def partition_duty(self) -> float:
        """The mean partition's routed pairs over the charged partition's (1 / ``skew_factor``): the share of
        the expert phase an average expert rank is busy; the rest it waits at the combine."""
        return self.mean_pairs / self.charged_pairs if self.charged_pairs > 0 else 1.0

    def as_dict(self) -> dict:
        return {"tokens": self.tokens, "local_experts": self.local_experts,
                "mean_pairs": self.mean_pairs, "expected_max_pairs": self.max_pairs, "cap": self.cap,
                "charged_pairs": self.charged_pairs,
                "flop_charge": self.flop_charge, "skew_factor": self.skew_factor,
                "active_local_experts": self.active_local_experts,
                "expert_weight_read_fraction": self.weight_read_fraction,
                "expected_idle_partitions": self.idle_partitions, "partition_duty": self.partition_duty,
                "balanced": self.balanced, "method": self.method}


def expert_load(tokens: int, top_k: int, experts: int, ep_degree: int, balanced: bool = False) -> ExpertLoad:
    """One of ``ep_degree`` partitions under uniform routing: the balanced mean, ``tokens * top_k / ep_degree``
    routed pairs (at most ``tokens * min(top_k, local_experts)``) and ``local_experts * (1 - (1 - top_k /
    experts)^tokens)`` expected active local experts. Every partition carries the same load, so the expert
    degrees of a mesh tie under the gather forms and the exact-tie rule picks the larger degree (whole
    experts); the busiest-partition term exists only under a measured histogram (``traffic_expert_load``)."""
    P = max(int(ep_degree), 1)
    E, k, T = int(experts), int(top_k), int(tokens)
    EL = max(E // P, 1)
    cap = float(T * min(k, EL))
    pairs = min(cap, T * k / P) if T > 0 else 0.0
    active = min(float(EL), EL * active_fraction(T, k, E), cap) if T > 0 else 0.0
    # a partition idles when none of its E_L experts is in any of the T tokens' picks (independent draws)
    idle = P * (1.0 - k / E) ** (EL * T) if T > 0 else float(P)
    return ExpertLoad(T, k, E, P, EL, pairs, pairs, cap, active, active, balanced,
                      "uniform_mean" if T > 0 else "empty", idle_partitions=idle)


# --- routing traffic ----------------------------------------------------------------------------
#
# The closed forms above take every expert as equally likely (q_e = k / E): the best case. Measured
# routing is skewed: in every layer a few hot experts draw several times their share, so the partition
# holding them is the busiest. With per-expert selection probabilities q_e (sum = k) a token picks
# expert e with probability q_e, so a partition's routed pairs over T tokens are a sum of independent
# Bernoulli(q_e) draws (T per expert it holds) and each of its experts is active with probability
# 1 - (1 - q_e)^T; the step pays the expected busiest partition of every layer (the expected maximum
# over independent partitions, a sampling term the uniform forms do not carry: they charge the mean, so
# a skewed histogram sits above the uniform charge at every batch). Different experts are hot in different layers, so the histograms
# are kept per layer and the per-layer busiest loads are averaged, never the histograms. Experts sit
# on partitions in contiguous blocks of E / P (vLLM Neuron's num_local_experts ranges).

EXACT_BINOMIAL_TRIALS = 4096         # exact binomial CDFs up to this many trials, the normal approximation above
EXACT_POISSON_BINOMIAL_TERMS = 128   # exact Poisson-binomial CDFs up to this many Bernoulli terms
_WINDOW_SIGMAS = 8.0                 # the expected maximum is summed where the busiest partition's CDF moves


@dataclass(frozen=True)
class ExpertTraffic:
    """Per-expert selection probabilities of one MoE model, one row per layer: ``rows[l][e]`` is the
    chance a token of layer ``l`` picks expert ``e`` (each row sums to ``top_k``); a single row is the
    model-wide histogram, applied to every layer. ``source`` names the histogram (``uniform`` when
    none), ``tokens`` the tokens it was measured on."""

    experts: int
    top_k: int
    rows: Tuple[Tuple[float, ...], ...]
    source: str = "uniform"
    tokens: int = 0

    @property
    def uniform(self) -> bool:
        """No histogram, or a flat one: uniform routing, priced by the closed forms."""
        if self.source == "uniform":
            return True
        q = float(self.top_k) / self.experts if self.experts else 0.0
        return all(abs(v - q) <= 1e-12 for row in self.rows for v in row)

    @property
    def layers(self) -> int:
        return len(self.rows)

    @property
    def probabilities(self) -> Tuple[float, ...]:
        """The model-wide selection probabilities (mean over layers)."""
        if not self.rows:
            return ()
        return tuple(sum(col) / len(self.rows) for col in zip(*self.rows))

    @property
    def hottest_share(self) -> float:
        """The hottest expert's share of a layer's assignments, averaged over layers (1 / E uniform)."""
        return (sum(max(row) for row in self.rows) / len(self.rows) / self.top_k) if self.rows else 0.0

    def as_dict(self) -> dict:
        return {"source": self.source, "experts": self.experts, "top_k": self.top_k,
                "tokens": self.tokens, "layers": self.layers, "hottest_share": self.hottest_share,
                "max_over_mean": self.hottest_share * self.experts if self.rows else 1.0}


def uniform_traffic(experts: int, top_k: int) -> ExpertTraffic:
    E, k = int(experts), int(top_k)
    return ExpertTraffic(E, k, (tuple([float(k) / E] * E),) if E else ())


def traffic_from_counts(counts: Sequence, top_k: int, source: str) -> ExpertTraffic:
    """Selection probabilities from assignment counts: one row of counts per layer, or one flat row, the
    model-wide histogram applied to every layer (it under-states the per-layer skew: different experts
    are hot in different layers). A token adds ``top_k`` assignments, so ``tokens = sum(row) / top_k``."""
    rows_in = list(counts)
    if rows_in and not isinstance(rows_in[0], (list, tuple)):
        rows_in = [rows_in]
    if not rows_in or not rows_in[0] or any(len(r) != len(rows_in[0]) for r in rows_in):
        raise ValueError("expert traffic counts must be a non-empty row (or equal-length rows) of numbers")
    k, rows, tokens = int(top_k), [], 0.0
    for row in rows_in:
        vals = [float(c) for c in row]
        if any(v < 0 for v in vals) or sum(vals) <= 0:
            raise ValueError("expert traffic counts must be non-negative and not all zero")
        total = sum(vals)
        rows.append(tuple(min(v * k / total, 1.0) for v in vals))
        tokens += total / k
    return ExpertTraffic(len(rows[0]), k, tuple(rows), source, int(round(tokens / len(rows))))


def expert_traffic_from_spec(spec, base_dir: Optional[str] = None) -> ExpertTraffic:
    """The run-spec's ``expert_traffic``: a path to a histogram JSON (``per_layer_counts``, one row per
    MoE layer, or a flat ``counts`` row for every layer, with ``top_k``; the planner's routing-statistics
    files) or an object ``{"path" | "counts" | "per_layer_counts", "top_k"}``. Inline counts need the
    object form, which carries ``top_k``; a bare list is rejected. A relative path is resolved against
    ``base_dir`` (the run-spec's directory) and refused without one, so every parser of a run-spec
    resolves it the same way. A ``top_k`` given in both the object and the file must agree."""
    import json
    import os
    if isinstance(spec, (list, tuple)):
        raise ValueError("expert_traffic: inline counts need the object form {\"counts\": [...], \"top_k\": k}")
    spec_top_k = spec.get("top_k") if isinstance(spec, dict) else None
    spec_path = spec["path"] if isinstance(spec, dict) and "path" in spec else (spec if isinstance(spec, str) else None)
    data, label = spec, "inline"
    if spec_path is not None:
        path = str(spec_path)
        if not os.path.isabs(path):
            if base_dir is None:
                raise ValueError(f"expert_traffic path {path!r} is relative to the run-spec: pass the "
                                 "run-spec directory as base_dir")
            path = os.path.join(base_dir, path)
        with open(path) as fh:
            data = json.load(fh)
        label = os.path.basename(path)
        if isinstance(data, dict) and data.get("phase"):
            label = f"{label} ({data['phase']})"
    if isinstance(data, list):
        counts, top_k = data, spec_top_k
    elif isinstance(data, dict):
        top_k = data.get("top_k", spec_top_k)
        if spec_top_k is not None and top_k != spec_top_k:
            raise ValueError(f"expert_traffic: the histogram's top_k {top_k} differs from the run-spec's {spec_top_k}")
        if "per_layer_counts" in data:
            counts = data["per_layer_counts"]
            if not counts or any(len(r) != len(counts[0]) for r in counts):
                raise ValueError("expert_traffic per_layer_counts must be a non-empty list of equal-length rows")
        elif "counts" in data:
            counts = data["counts"]
        else:
            raise ValueError("expert_traffic needs 'counts' or 'per_layer_counts'")
        width = len(counts[0]) if counts and isinstance(counts[0], (list, tuple)) else len(counts)
        if data.get("experts") not in (None, width):
            raise ValueError(f"expert_traffic: 'experts' is {data.get('experts')} but {width} counts were given")
    else:
        raise ValueError("run-spec 'expert_traffic' must be a path or an object")
    if top_k is None:
        raise ValueError("expert_traffic needs 'top_k' (in the histogram or in the run-spec object)")
    return traffic_from_counts(counts, int(top_k), label)


def expert_traffic_for_experts(traffic: ExpertTraffic, experts: int, top_k: int) -> ExpertTraffic:
    """``traffic`` checked against the expert layer it prices: the experts and top-k must match (the layer count is
    checked once against the model at run-spec load, ``expert_traffic_for_model``)."""
    if traffic.source == "uniform":
        return traffic
    if traffic.experts != int(experts) or traffic.top_k != int(top_k):
        raise ValueError(f"expert_traffic describes {traffic.experts} experts with top-{traffic.top_k}; "
                         f"the model has {experts} experts with top-{top_k}")
    return traffic


def expert_traffic_for_model(traffic: ExpertTraffic, experts: int, top_k: int, moe_layers: int) -> ExpertTraffic:
    """``traffic`` checked against the model it prices: the experts and top-k must match, and the rows
    must be one (applied to every layer) or one per MoE layer."""
    if traffic.source == "uniform":
        return traffic
    expert_traffic_for_experts(traffic, experts, top_k)
    if traffic.layers not in (1, int(moe_layers)):
        raise ValueError(f"expert_traffic has {traffic.layers} rows; the model has {moe_layers} MoE layers "
                         "(one row per MoE layer, or one row for every layer)")
    return traffic


def _normal_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _binomial_cdf_window(n: int, p: float, lo: int, hi: int) -> List[float]:
    """``F(m)`` of ``Binomial(n, p)`` for ``m = lo .. hi``: the exact PMF sum (log space) up to
    ``EXACT_BINOMIAL_TRIALS`` trials, the continuity-corrected normal approximation above."""
    if p <= 0.0:
        return [1.0] * (hi - lo + 1)
    if p >= 1.0:
        return [1.0 if m >= n else 0.0 for m in range(lo, hi + 1)]
    if n > EXACT_BINOMIAL_TRIALS:
        mu, sd = n * p, math.sqrt(n * p * (1.0 - p))
        return [_normal_cdf((m + 0.5 - mu) / sd) for m in range(lo, hi + 1)]
    log_p, log_q, lg_n = math.log(p), math.log1p(-p), math.lgamma(n + 1)
    total, out = 0.0, []
    for m in range(hi + 1):
        if m <= n:
            total += math.exp(lg_n - math.lgamma(m + 1) - math.lgamma(n - m + 1) + m * log_p + (n - m) * log_q)
        if m >= lo:
            out.append(min(total, 1.0))
    return out


def _poisson_binomial_cdf_window(probs: Sequence[float], copies: int, lo: int, hi: int) -> List[float]:
    """``F(m)`` of a sum of independent Bernoulli draws, ``copies`` of each of ``probs``, for
    ``m = lo .. hi``: a binomial when the probabilities are equal, else the exact recursion up to
    ``EXACT_POISSON_BINOMIAL_TERMS`` terms, the continuity-corrected normal approximation above."""
    probs = [min(float(p), 1.0) for p in probs if p > 0.0]
    if not probs:
        return [1.0] * (hi - lo + 1)
    if max(probs) - min(probs) <= 1e-12:
        return _binomial_cdf_window(len(probs) * copies, probs[0], lo, hi)
    if len(probs) * copies > EXACT_POISSON_BINOMIAL_TERMS:
        mu = copies * sum(probs)
        sd = math.sqrt(copies * sum(p * (1.0 - p) for p in probs)) or 1e-12
        return [_normal_cdf((m + 0.5 - mu) / sd) for m in range(lo, hi + 1)]
    pmf = [1.0]
    for p in probs * copies:
        nxt = [0.0] * (len(pmf) + 1)
        for i, v in enumerate(pmf):
            nxt[i] += v * (1.0 - p)
            nxt[i + 1] += v * p
        pmf = nxt
    total, out = 0.0, []
    for m in range(hi + 1):
        total += pmf[m] if m < len(pmf) else 0.0
        if m >= lo:
            out.append(min(total, 1.0))
    return out


def _expected_max(means: Sequence[float], sds: Sequence[float], cap: int, cdf_window) -> float:
    """``E[max_r X_r]`` over independent partitions given their means, standard deviations and
    ``cdf_window(r, lo, hi)`` -> ``F_r(m)`` for ``m = lo .. hi``: ``sum over m of 1 - prod_r F_r(m)``, the
    expected maximum over independent partitions, summed where the busiest partition's CDF moves
    (every term below the window is 1; a partition that cannot reach the window counts as 1)."""
    if not means or cap <= 0:
        return 0.0
    lo = max(0, min(cap, math.floor(max(mu - _WINDOW_SIGMAS * sd for mu, sd in zip(means, sds)))))
    hi = min(cap, math.ceil(max(mu + _WINDOW_SIGMAS * sd for mu, sd in zip(means, sds))))
    windows = [cdf_window(r, lo, hi) for r, (mu, sd) in enumerate(zip(means, sds)) if mu + _WINDOW_SIGMAS * sd >= lo]
    expected = float(lo)
    for i in range(hi - lo):
        prod = 1.0
        for w in windows:
            prod *= w[i]
        expected += 1.0 - prod
    return expected


def _layer_load(tokens: int, traffic: ExpertTraffic, partitions: int, layer: int, busiest: bool) -> dict:
    """One layer's partitions under ``traffic``: the mean routed pairs and active experts of each, and
    when ``busiest`` the expected maxima over the partitions (pairs: ``T`` independent picks of each of
    the partition's experts; active experts: the Poisson-binomial of its experts' activation
    probabilities)."""
    T, P, E, k = int(tokens), max(int(partitions), 1), traffic.experts, traffic.top_k
    EL, q_row = max(E // P, 1), traffic.rows[layer]
    picks, active_probs = [[] for _ in range(P)], [[] for _ in range(P)]
    for e, q in enumerate(q_row):
        r = min(e // EL, P - 1)                    # contiguous blocks, as vLLM Neuron places the experts
        picks[r].append(min(q, 1.0))
        active_probs[r].append(1.0 - (1.0 - min(q, 1.0)) ** T)
    pairs = [T * sum(qs) for qs in picks]
    active = [sum(ps) for ps in active_probs]
    out = {"pairs": tuple(pairs), "active": tuple(active),
           "busiest_pairs_partition": max(range(P), key=lambda r: (pairs[r], -r)),
           "busiest_active_partition": max(range(P), key=lambda r: (active[r], -r)),
           # the expected number of partitions none of the T tokens routes to
           "idle": sum(math.prod(1.0 - p for p in ps) for ps in active_probs)}
    if busiest:
        out["expected_max_pairs"] = _expected_max(
            pairs, [math.sqrt(T * sum(q * (1.0 - q) for q in qs)) for qs in picks], T * min(k, EL),
            lambda r, lo, hi: _poisson_binomial_cdf_window(picks[r], T, lo, hi))
        out["expected_max_active"] = _expected_max(
            active, [math.sqrt(sum(p * (1.0 - p) for p in ps)) for ps in active_probs], EL,
            lambda r, lo, hi: _poisson_binomial_cdf_window(active_probs[r], 1, lo, hi))
    return out


@functools.lru_cache(maxsize=4096)
def traffic_partition_load(tokens: int, traffic: ExpertTraffic, ep_degree: int, busiest: bool = True) -> dict:
    """Per layer, the routed pairs and active experts of every partition for ``tokens`` tokens of
    ``traffic`` (``_layer_load``); ``busiest_pairs`` / ``busiest_active`` average each layer's expected
    maximum over the partitions over the layers (each layer pays its own busiest partition),
    ``mean_active`` the mean partition's active experts."""
    P = max(int(ep_degree), 1)
    per_layer = [_layer_load(tokens, traffic, P, layer, busiest) for layer in range(traffic.layers)]
    L = max(len(per_layer), 1)
    out = {"per_layer": tuple(per_layer), "mean_active": sum(sum(s["active"]) / P for s in per_layer) / L,
           "idle_partitions": sum(s["idle"] for s in per_layer) / L}
    if busiest:
        out["busiest_pairs"] = sum(s["expected_max_pairs"] for s in per_layer) / L
        out["busiest_active"] = sum(s["expected_max_active"] for s in per_layer) / L
    return out


def traffic_expert_load(tokens: int, traffic: ExpertTraffic, ep_degree: int, balanced: bool = False) -> ExpertLoad:
    """``expert_load`` for measured traffic: each layer's expected busiest partition averaged over the
    layers, with the uniform forms' floors (``ceil(k / P)`` pairs and active
    experts: one token's picks) and caps; the mean partition when ``balanced``."""
    P = max(int(ep_degree), 1)
    E, k, T = traffic.experts, traffic.top_k, int(tokens)
    EL = max(E // P, 1)
    cap = float(T * min(k, EL))
    method = f"traffic:{traffic.source}"
    if T <= 0:
        return ExpertLoad(T, k, E, P, EL, 0.0, 0.0, cap, 0.0, 0.0, balanced, "empty", idle_partitions=float(P))
    mean_pairs = T * k / P
    stats = traffic_partition_load(T, traffic, P, not balanced)
    if balanced:
        return ExpertLoad(T, k, E, P, EL, mean_pairs, mean_pairs, cap, stats["mean_active"], stats["mean_active"],
                          balanced, method, idle_partitions=stats["idle_partitions"])
    one_token = float(-(-min(k, E) // P))
    max_pairs = min(cap, max(stats["busiest_pairs"], mean_pairs, min(cap, one_token)))
    cap_active = float(min(EL, T * min(k, EL)))
    max_active = min(max(stats["busiest_active"], stats["mean_active"], min(cap_active, one_token)), cap_active)
    if cap_active - max_active <= SATURATED_ACTIVE_TOLERANCE * cap_active:
        max_active = cap_active
    return ExpertLoad(T, k, E, P, EL, mean_pairs, max_pairs, cap, stats["mean_active"], max_active, balanced, method,
                      idle_partitions=stats["idle_partitions"])


@dataclass(frozen=True)
class TrafficCase:
    """A routing case stated without a histogram: ``worst`` (every layer's busiest partition at the cap: the
    hottest expert in every token's top-k), ``skew`` (the busiest partition carries ``skew`` times the even
    share) or ``random`` (every expert equally likely; each step waits for the busiest partition of its draw,
    the expected maximum the histogram path prices for a flat histogram)."""

    kind: str
    skew: float = 1.0
    uniform: bool = False

    def __post_init__(self):
        if self.kind not in ("worst", "skew", "random"):
            raise ValueError(f"expert_traffic case must be 'worst', 'skew' or 'random', got {self.kind!r}")
        if self.kind == "skew" and (isinstance(self.skew, bool) or not isinstance(self.skew, (int, float)) or self.skew < 1):
            raise ValueError(f"expert_traffic skew must be a number >= 1 (the busiest partition over the even share), got {self.skew!r}")


def case_expert_load(tokens: int, top_k: int, experts: int, ep_degree: int, case: TrafficCase,
                     balanced: bool = False) -> ExpertLoad:
    """The expert load under a stated case: ``worst`` puts the busiest partition at the cap (every local expert
    active), ``skew`` at ``skew`` times the even share (capped), ``random`` at the expected busiest partition of a
    uniform draw (the histogram path on the flat histogram, ``traffic_expert_load``); ``balanced`` charges the
    mean as for a histogram. ``worst`` and ``skew`` state only the busiest partition, so their idle partitions
    keep the uniform expectation."""
    even = expert_load(tokens, top_k, experts, ep_degree, balanced)
    if balanced or tokens <= 0:
        return even
    if case.kind == "random":
        flat = replace(uniform_traffic(experts, top_k), source="random")
        return replace(traffic_expert_load(tokens, flat, ep_degree), method="random")
    cap_active = float(min(even.local_experts, even.cap))
    if case.kind == "worst":
        pairs, active = even.cap, cap_active
    else:
        pairs, active = min(even.cap, case.skew * even.mean_pairs), min(cap_active, case.skew * even.mean_active)
    return replace(even, max_pairs=pairs, max_active=active,
                   method="worst" if case.kind == "worst" else f"skew:{case.skew:g}")


def expert_load_for(tokens: int, top_k: int, experts: int, ep_degree: int, balanced: bool = False,
                    traffic=None) -> ExpertLoad:
    """The expert load of a layer under the run-spec's traffic: the stated case (``TrafficCase``), the measured
    histogram (``ExpertTraffic``, which must describe the same experts and top-k) or the uniform closed form. It is
    the routed load whatever the dispatch realization or ``expert_dispatch_policy``: the entitlement every expert
    rank is priced at."""
    if isinstance(traffic, TrafficCase):
        return case_expert_load(tokens, top_k, experts, ep_degree, traffic, balanced)
    if traffic is None or traffic.uniform:
        return expert_load(tokens, top_k, experts, ep_degree, balanced)
    expert_traffic_for_experts(traffic, experts, top_k)     # the layer count was checked at run-spec load
    return traffic_expert_load(tokens, traffic, ep_degree, balanced)
