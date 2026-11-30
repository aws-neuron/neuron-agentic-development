"""Parallelism-planner engine (see ../../references/design.md).

Three-layer pipeline, one concern per module:
  segments -- §1 aggregation: build per-class Segment lists (weights / KV / FLOPs).
  shard    -- §2 sharding: weight/kv_cache/flop divisor per (class, type) key -- the single owner;
              the placement model (Mesh, Group, span classes, routability) and the §4 launch filter
              (refused cross-device rank-group strides from runtime_constraints).
  cost     -- §3 totals + cost: per_device_totals -> component triples; step_time -> roofline+serialize.
  expert_dispatch -- §3 the MoE boundary: dispatch realizations as step lists, their gates and
              the per-cell dispatch record.
  build    -- wiring: run-spec -> (Arch, HW, segments, meta) and a one-call per-cell entitlement.
  plan     -- §4 global grid x bucket sweep + selection (single-node colocated).
  component_plan -- DI decode component-route sweep, stitching, and comparison.
  prefill_plan -- DI prefill-server (kv_producer) sweep, selection and launch settings.

``python -m planner`` is the single public dispatcher: run-spec ``serving=colocated`` selects
the global planner and ``serving=disaggregated`` plans both DI roles (planner.prefill_plan for the
prefill server, the component-aware planner for the decode server).

Reuses Arch/AttnGroup/MLAParams/arch_from_hf/HW/comm_total_ms from entitlement_formulas.py
(one parse of the model config -- shared with the meta-device oracle). Orthogonal concerns
(oracle validation, speculative decoding, figures) plug in on top of these layers; see §4.
"""
