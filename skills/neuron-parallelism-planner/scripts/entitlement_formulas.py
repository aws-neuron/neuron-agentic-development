"""Model + hardware primitives shared by the planner engine and the oracle validator.

This module is the single source of truth for:
  - the parsed model (`Arch`/`AttnGroup`/`MLAParams`) and `arch_from_hf` / `load_runspec`;
  - the hardware constants (`HW`, `load_hardware`);
  - the raw per-model accounting the `planner/` segments build on (`weights_attn`,
    `attn_qo_params`, `attn_kv_params`, `_mlp_block_params`, the per-token FLOP terms);
  - the analytic totals the oracle is diffed against (`weights_total`, `flops_per_token`,
    `kv_bytes_total`) and the oracle-driven weight corrections (`corrected_weight_bytes`,
    `embed_table_bytes`, `phantom_global_vproj_bytes`);
  - the topology-aware communication model (`comm_total_ms` and its per-strategy terms).

Sharding, per-device cost, the roofline step time, and config selection live in the
`planner/` package (segments -> shard -> cost -> plan); they import the primitives above so
there is one parse of each model and no drift between the engine and the oracle.
"""

import bisect
import hashlib
import json
import math
import os
import re
import warnings
from dataclasses import dataclass, field
from typing import List, Optional


GIB = 1024**3
# Default: vLLM Neuron's determine_available_memory contract (neuron_worker._compute_kv_budget):
#   total_budget = HBM * gpu_memory_utilization
#   kv_budget    = min(total_budget - params/buffers, total_budget * KV_GMU_BUDGET_CAP_FRACTION)
VLLM_NEURON_MEMORY_POLICY = "vllm_neuron_kv_budget"
# The older vLLM Neuron contract: HBM - params/buffers - a fixed headroom. Kept for stacks that
# still use it; selected by an explicit reserved_hbm_gib / --reserved-headroom-gib.
VLLM_NEURON_FIXED_HEADROOM_MEMORY_POLICY = "vllm_neuron_fixed_headroom"
LEGACY_USABLE_FRACTION_MEMORY_POLICY = "legacy_usable_fraction"
MEMORY_BUDGET_POLICIES = (
    VLLM_NEURON_MEMORY_POLICY,
    VLLM_NEURON_FIXED_HEADROOM_MEMORY_POLICY,
    LEGACY_USABLE_FRACTION_MEMORY_POLICY,
)
VLLM_NEURON_DEFAULT_GPU_MEMORY_UTILIZATION = 0.9   # vLLM gpu_memory_utilization default
VLLM_NEURON_DEFAULT_KV_CAP_FRACTION = 0.30         # VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION default
VLLM_NEURON_DEFAULT_HEADROOM_BYTES = 4 * GIB
VLLM_NEURON_DEFAULT_MIN_KV_BUDGET_BYTES = 1 * GIB  # VLLM_NEURON_MIN_KV_BUDGET_GIB default


@dataclass
class MLAParams:
    """Multi-head Latent Attention projection ranks.

    MLA replaces the standard Q/K/V/O projections with a low-rank factorization and
    caches a single compressed *latent* per token instead of per-KV-head K/V:

      Q:  hidden -> q_a_proj (rank q_lora_rank) -> q_b_proj (n_heads * qk_head_dim)
      KV: hidden -> kv_a_proj (kv_lora_rank + qk_rope_head_dim) -> kv_b_proj
          (n_heads * (qk_nope_head_dim + v_head_dim))
      O:  (n_heads * v_head_dim) -> hidden

    The KV cache holds ONLY the kv_a output -- the compressed latent plus the shared
    RoPE key -- so cached bytes/token/layer = (kv_lora_rank + qk_rope_head_dim), NOT
    2 * n_kv_heads * head_dim. qk_head_dim = qk_nope_head_dim + qk_rope_head_dim.
    """
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def kv_cache_dim(self) -> int:
        """Latent KV-cache width per token per layer (the kv_a_proj output)."""
        return self.kv_lora_rank + self.qk_rope_head_dim


@dataclass
class AttnGroup:
    """A set of identical attention layers (e.g. all the sliding-window layers).

    kv_seq_cap caps how many tokens each layer keeps in its KV cache: the
    sliding-window size for sliding layers, or None (= full context) for global
    layers. This is what makes long-context KV correct for mixed-attention models.

    `mla` is set for Multi-head Latent Attention layers; when present the standard GQA
    head_dim/n_kv_heads byte+FLOP formulas are bypassed in favor of the low-rank MLA path.

    FFN model: each group's feed-forward is the SUM of two independent, PARALLEL paths,
    EITHER of which may be absent:
      - an ALWAYS-ON dense MLP of size `dense_intermediate` (run for every token), and
      - `mlp_num_experts` routed experts of size `moe_intermediate`, `mlp_experts_per_tok`
        active per token.
    The dense path is NOT replaced by the expert path -- they coexist and are summed.
    Set `dense_intermediate=0` for a layer with no always-on MLP; set `mlp_num_experts=0`
    for a pure-dense layer (Granite/Llama). gemma4-A4B sets BOTH (dense MLP and routed MoE
    in parallel). The two intermediates are kept separate.

    SHARED EXPERTS ARE FOLDED INTO `dense_intermediate`: a shared expert is, in every
    reference implementation, just one always-on dense MLP run on every token and added to
    the routed output (no routing, no separate cost). So `arch_from_hf` adds the shared
    width into `dense_intermediate`; there is no shared-expert concept downstream.
    `*_intermediate=None` falls back to the Arch-level `intermediate_size`.
    """
    count: int
    n_q_heads: int
    n_kv_heads: int
    head_dim: int
    kv_seq_cap: Optional[int]  # None => caches the full sequence
    mla: Optional[MLAParams] = None
    # Always-on dense MLP path (incl. folded shared experts). None => a.intermediate_size;
    # 0 => no always-on MLP.
    dense_intermediate: Optional[int] = None
    # Routed-expert path size. None => a.intermediate_size (used when experts present).
    moe_intermediate: Optional[int] = None
    mlp_num_experts: int = 0        # routed experts (0 => no MoE path)
    mlp_experts_per_tok: int = 0    # active routed experts per token

    def dense_inter(self, a: "Arch") -> int:
        return a.intermediate_size if self.dense_intermediate is None else self.dense_intermediate

    def moe_inter(self, a: "Arch") -> int:
        return a.intermediate_size if self.moe_intermediate is None else self.moe_intermediate

    def num_experts(self, a: "Arch") -> int:
        return self.mlp_num_experts

    def experts_per_tok(self, a: "Arch") -> int:
        return self.mlp_experts_per_tok


@dataclass
class Arch:
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    num_experts: int
    experts_per_tok: int
    dtype_bytes: int
    attn_groups: List[AttnGroup]
    tie_embeddings: bool = True
    max_context: Optional[int] = None  # max_position_embeddings (text config); None if absent
    # V aliases K on full-context (global) groups: no v_proj in the checkpoint. Drives the
    # phantom-global-v_proj weight correction and the oracle's v_proj omission.
    attention_k_eq_v: bool = False
    # Bytes per cached K/V element. The KV cache is often served at a lower precision than
    # the weights (e.g. fp8 KV with bf16 weights), so it is tracked separately. None falls
    # back to dtype_bytes (KV cached at the model dtype).
    kv_dtype_bytes: Optional[int] = None
    # WEIGHT element bytes, when the served weights are a different precision from the
    # model dtype -- e.g. an FP8 checkpoint served FP8-native is 1 byte/param while
    # activations stay BF16 (2). None => weights at the model dtype. This is a serving
    # choice (run-spec `weight_dtype_bytes`), not a model-config fact, so it never touches
    # the pristine HF config. Decode is weight-HBM-bound, so halving this roughly halves
    # the decode floor; it must be modeled IN the engine, not applied as a factor outside it.
    weight_dtype_bytes: Optional[float] = None
    # Optional served precision for a SEPARATE, untied lm_head. Most models either tie the
    # table or serve every weight at ``w_elem_bytes``. Some quantized checkpoints explicitly
    # exclude an untied lm_head; that exception must be declared rather than inferred from
    # the model dtype. A tied model cannot assign a different precision to the same object.
    lm_head_dtype_bytes: Optional[float] = None
    # Optional served precision of the ROUTED EXPERT weights (run-spec ``expert_weight_dtype_bytes``,
    # e.g. 0.5 for MXFP4 experts under bf16 dense weights); None => the common weight precision.
    expert_weight_dtype_bytes: Optional[float] = None
    # Ordered layer -> attn_groups index map. ``attn_groups`` intentionally compresses
    # identical layer variants for weight/FLOP accounting, so its list order alone cannot
    # represent an interleaved hybrid schedule such as Gemma's five sliding layers followed
    # by one global layer. Component boundaries and the structural oracle use this map.
    # ``None`` preserves the historical contiguous group-by-group order for directly
    # constructed Arch fixtures.
    layer_group_indices: Optional[List[int]] = None
    # Framework capability: one configured DCP size may be applied selectively by the model
    # implementation (for example Gemma4 global attention only) while other attention
    # variants stay local. False preserves the generic graph-wide vLLM Neuron contract.
    selective_attention_dcp: bool = False
    # Activation-HBM decomposition contract. Component-boundary traffic is the model-floor
    # default; per_operator is an explicit decomposition/Floor(D)-style alternative that
    # replaces the graph-cut bytes with every operator interface.
    activation_io_policy: str = "component_boundary"
    # Component-output collective contract. ``vllm_neuron_layout_preserving`` follows the
    # currently observed framework route at a narrowing MLP-DP boundary
    # (ReduceScatter(component-DP ratio) + AllReduce(target TP)). ``ideal_single_all_reduce``
    # permits a framework-level slotted super-group AllReduce across either a widening or
    # narrowing boundary, followed by a rank-local slice when the consumer needs fewer rows.
    component_collective_policy: str = "vllm_neuron_layout_preserving"
    # How the serving stack shards K/V heads across TP ranks. ``even`` (default) is vLLM's
    # QKVParallelLinear rule: TP <= n_kv needs n_kv % TP == 0 (whole heads per rank), TP > n_kv
    # needs TP % n_kv == 0 (each head replicated TP/n_kv times). ``padded`` admits any TP, for
    # stacks that pad or replicate KV heads up to the TP degree (NxDI-style); the padding cost is
    # not modelled.
    kv_head_sharding: str = "even"
    # Some model configs describe additional framework-owned KV/index caches
    # that cannot be reconstructed from the generic GQA/MLA fields above.
    # When set, the vLLM memory adapter must report an analytical fallback
    # instead of claiming that its block structure is framework-exact.
    custom_kv_cache_spec_reason: Optional[str] = None

    @property
    def num_layers(self) -> int:
        return sum(g.count for g in self.attn_groups)

    def ordered_layer_groups(self):
        """Yield ``(group_index, group)`` in model execution order.

        The explicit map is validated here so every order-sensitive consumer fails at the
        same boundary. Older hand-built Arch objects omit it and retain contiguous
        group-by-group behavior.
        """
        if self.layer_group_indices is None:
            for gi, g in enumerate(self.attn_groups):
                for _ in range(g.count):
                    yield gi, g
            return
        if len(self.layer_group_indices) != self.num_layers:
            raise ValueError(
                "layer_group_indices has %d entries, expected %d layers"
                % (len(self.layer_group_indices), self.num_layers))
        counts = [0] * len(self.attn_groups)
        for gi in self.layer_group_indices:
            if gi < 0 or gi >= len(self.attn_groups):
                raise ValueError(
                    "layer_group_indices contains invalid group index %r for %d groups"
                    % (gi, len(self.attn_groups)))
            counts[gi] += 1
        expected = [g.count for g in self.attn_groups]
        if counts != expected:
            raise ValueError(
                "layer_group_indices multiplicities %r do not match attn_groups counts %r"
                % (counts, expected))
        for gi in self.layer_group_indices:
            yield gi, self.attn_groups[gi]

    @property
    def kv_elem_bytes(self) -> int:
        """Bytes per cached K/V element: kv_dtype_bytes if set, else the model dtype."""
        return self.kv_dtype_bytes if self.kv_dtype_bytes is not None else self.dtype_bytes

    @property
    def w_elem_bytes(self) -> float:
        """Bytes per WEIGHT element: weight_dtype_bytes if set, else the model dtype."""
        return (self.weight_dtype_bytes if self.weight_dtype_bytes is not None
                else self.dtype_bytes)

    @property
    def lm_head_elem_bytes(self) -> float:
        """Bytes per untied lm_head element: explicit override, else served weight bytes."""
        return (self.lm_head_dtype_bytes
                if self.lm_head_dtype_bytes is not None else self.w_elem_bytes)

    @property
    def expert_elem_bytes(self) -> float:
        """Bytes per ROUTED EXPERT weight element: explicit override, else served weight bytes."""
        return (self.expert_weight_dtype_bytes
                if self.expert_weight_dtype_bytes is not None else self.w_elem_bytes)

    @property
    def vocab_table_effective_elem_bytes(self) -> float:
        """Average bytes/parameter for the planner's aggregate vocab-table segment.

        Tied models own one table at the common weight precision. Untied models own an
        embedding at the common precision plus an lm_head that may declare another precision;
        their aggregate segment has twice the parameters, so its effective size is the mean.
        """
        if self.tie_embeddings:
            return self.w_elem_bytes
        return (self.w_elem_bytes + self.lm_head_elem_bytes) / 2


@dataclass
class HW:
    # Dense BF16 tensor-engine ceiling PER LOGICAL NeuronCore. The hardware JSON owns the
    # LNC geometry: an LNC2 file aggregates two physical NeuronCores, while an LNC1 file
    # describes one.
    te_peak_flops: float
    # HBM bandwidth available to one LOGICAL NeuronCore/rank. This is a share of the device
    # HBM subsystem, not an independently owned per-physical-core DMA rate.
    hbm_bw_bytes_per_s: float
    # Collective-axis contracts. These are not per-physical-core rates and must not be
    # multiplied by ``lnc``. They remain analytical collective inputs rather than part of the
    # certified TE/HBM component floor.
    link_bw_within_node_bytes_per_s: float
    link_bw_cross_node_bytes_per_s: Optional[float]
    # Number of LOGICAL NeuronCores/ranks exposed by the instance.
    cores_per_node: int
    # Optional geometry cross-check. When supplied, ``cores_per_node * lnc`` must equal this
    # value. It prevents changing only the LNC label on a constants file without rescaling
    # its per-rank TE/HBM values and rank count.
    physical_cores_per_node: Optional[int] = None
    # Logical cores ONE server role may use (None = the whole node). Single-node disaggregated
    # serving gives the prefill and the decode server half the node each; the node itself
    # (``cores_per_node``) still bounds collective placement.
    server_cores: Optional[int] = None
    # When set, each server role is ONE vLLM server spanning exactly ``server_cores``
    # (TP x DP = server_cores); replicas come only from its --data-parallel-size.
    one_server_per_role: bool = False
    # Achieved fractions of the HBM bandwidth (run-spec ``mbu`` for weight and activation bytes,
    # ``mbu_kv`` for KV-cache bytes), applied where the HBM bound is formed (planner.cost.load_seconds).
    # 1.0 is the bound; below it the result is an estimate. The tensor-engine counterpart ``mfu``
    # scales ``te_peak_flops`` once in ``apply_runspec_knobs``, next to the fp8 multiplier.
    hbm_utilization: float = 1.0
    kv_hbm_utilization: float = 1.0
    # HBM capacity PER LOGICAL NeuronCore, in bytes. Generation-specific:
    # trn1 = 16 GiB; trn2 LNC2 = 24 GiB; trn3 LNC1/LNC2 = 18/36 GiB.
    # This is the per-device memory budget the sweep's fit / max-feasible-batch
    # filters charge against. Defaults to 16 GiB to keep older flat configs valid.
    hbm_capacity_bytes_per_core: float = 16 * 1024**3
    # Logical-NeuronCore configuration: how many PHYSICAL NeuronCores are fused into
    # one logical core. The planner supports LNC1 and LNC2 when the JSON supplies values
    # already normalized to that logical rank. ``cores_per_node`` likewise reflects the
    # logical rank count. Link fields are topology contracts and are deliberately not
    # multiplied by LNC. None denotes a non-Trainium fabric such as switched NVL72.
    lnc: Optional[int] = None
    # Interconnect topology. "torus" (TPU pod / Trainium rack): rings map natively to mesh
    # axes, so all-reduce/all-gather/reduce-scatter are bandwidth-optimal along an axis.
    # "switched" (NVL72 NVSwitch / fat-tree Clos): ~full bisection and ~uniform pairwise
    # latency, so a non-ring collective is also cheap.
    # Most collectives in the global cost model are rings. A target with native Attention-DP
    # AllToAll consults this field through ``pairwise_alltoall_s``. Trn2 instead follows
    # vLLM Neuron's AllGather-plus-local-slice fallback and uses the ring calibration.
    topology: str = "torus"
    # Bisection bandwidth available to a collective that cannot ride a single ring. If None we
    # derive it: switched -> within-node BW; torus -> cross-node BW.
    bisection_bw_bytes_per_s: Optional[float] = None
    # Latency floor charged once per collective (dispatch/sync), in seconds. The calibrated
    # ring terms use a per-HOP latency constant instead (COLLECTIVE_PER_HOP_LATENCY_S); this
    # field is retained for the PP p2p term and backward-compatible hardware JSONs.
    collective_latency_s: float = 0.0
    # Legacy percentage-based memory budget. It is retained only for explicitly requested
    # sensitivity/backward-compatibility runs. The default policy mirrors vLLM Neuron's
    # determine_available_memory contract instead.
    usable_fraction: float = 0.90
    # vLLM Neuron computes the KV budget from one logical core's HBM share scaled by
    # gpu_memory_utilization, minus actual model parameter/buffer bytes, and caps it at
    # KV_GMU_BUDGET_CAP_FRACTION of the scaled share (the remainder is the compile-time
    # non-KV footprint: activations, scratch, outputs). The capacity path therefore never
    # subtracts activation or workspace estimates a second time.
    memory_budget_policy: str = VLLM_NEURON_MEMORY_POLICY
    gpu_memory_utilization: float = VLLM_NEURON_DEFAULT_GPU_MEMORY_UTILIZATION
    kv_gmu_budget_cap_fraction: float = VLLM_NEURON_DEFAULT_KV_CAP_FRACTION
    # Fixed headroom, used only by VLLM_NEURON_FIXED_HEADROOM_MEMORY_POLICY.
    reserved_hbm_bytes_per_core: float = VLLM_NEURON_DEFAULT_HEADROOM_BYTES
    minimum_kv_budget_bytes_per_core: float = (
        VLLM_NEURON_DEFAULT_MIN_KV_BUDGET_BYTES
    )
    # Optional measured collective latency curves. The standard Trn2 constants leave this
    # unset and retain the analytical ring model. An experiment-specific hardware JSON may
    # point at a calibration table; load_hardware resolves and validates it.
    collective_calibration: Optional[dict] = None
    # Optional RUNTIME collective-routing constraints (not hardware ceilings): the refused
    # cross-device rank-group strides per LNC degree. The Neuron runtime aborts at NEFF load
    # when a collective's rank group spans devices at a refused stride. None => every mesh is
    # assumed routable. Set it from the hardware JSON ("runtime_constraints": relative path or
    # object) or the run-spec (same key; run-spec wins). See planner/shard.py.
    runtime_constraints: Optional[dict] = None
    # NeuronCores per chip, the one chip-geometry key (AWS Neuron architecture docs: "Every Trainium2
    # chip contains eight NeuronCore-V3 cores"; "A Trainium3 device contains eight NeuronCore-v4
    # cores"). Ranks are numbered chip by chip, neuroncores_per_chip / lnc of them per chip.
    neuroncores_per_chip: Optional[int] = None
    # Loader warnings (a collectives table of another LNC dropped, constraints without chip
    # geometry, keys outside a schema ignored): recorded here and reported by the summaries.
    load_warnings: List[str] = field(default_factory=list)

    @property
    def is_switched(self) -> bool:
        return self.topology.lower() in ("switched", "nvswitch", "fat_tree", "clos")

    def alltoall_bw(self) -> float:
        """Bisection BW available to a non-ring collective."""
        if self.bisection_bw_bytes_per_s is not None:
            return self.bisection_bw_bytes_per_s
        if self.is_switched:
            return self.link_bw_within_node_bytes_per_s
        if self.link_bw_cross_node_bytes_per_s is None:
            raise ValueError(
                "torus hardware needs link_bw_cross_node_bytes_per_s or an explicit "
                "bisection_bw_bytes_per_s for native AllToAll"
            )
        return self.link_bw_cross_node_bytes_per_s


# --- derived weight/FLOP counts (per layer, before sharding) -------------------

def weights_attn(a: Arch, g: AttnGroup) -> int:
    """Params in one attention block of group `g`.

    GQA/MHA: Q + (K,V) + O projections. MLA: the low-rank factorization
    (q_a + q_b + kv_a + kv_b + o), which is the checkpoint's actual weight set.
    """
    if g.mla is not None:
        m = g.mla
        q_a = a.hidden_size * m.q_lora_rank
        q_b = m.q_lora_rank * g.n_q_heads * m.qk_head_dim
        kv_a = a.hidden_size * m.kv_cache_dim
        kv_b = m.kv_lora_rank * g.n_q_heads * (m.qk_nope_head_dim + m.v_head_dim)
        o = g.n_q_heads * m.v_head_dim * a.hidden_size
        return q_a + q_b + kv_a + kv_b + o
    q = a.hidden_size * g.n_q_heads * g.head_dim
    kv = 2 * a.hidden_size * g.n_kv_heads * g.head_dim
    o = g.n_q_heads * g.head_dim * a.hidden_size
    return q + kv + o


def _mlp_block_params(a: Arch, inter: int) -> int:
    """Params in one SwiGLU/GeGLU MLP block of intermediate `inter`: gate + up + down."""
    return 3 * a.hidden_size * inter


def router_params(a: Arch, g: AttnGroup) -> int:
    """Params in the MoE ROUTER (gate) of one layer of group `g`: hidden x num_experts.

    Zero unless the group has routed experts. Tiny in aggregate (~0.04% of a MoE model's
    weights) but it is REPLICATED on every rank rather than TP-sharded, so its per-device share
    grows with TP -- ~1.5% of the routed-FFN weight at TP=32 on gemma-4-26B-A4B, and linear in
    num_experts. The softmax / top-k over the router logits is not a matmul and is not counted
    (the oracle does not count it either).
    """
    return a.hidden_size * g.num_experts(a) if g.num_experts(a) > 0 else 0


def _mlp_resident_params(a: Arch, g: AttnGroup) -> int:
    """All FFN params held resident for one layer of group `g`.

    The dense MLP and the expert pool are PARALLEL paths and both count (either may be
    absent): dense_intermediate (always-on, incl. folded shared experts) + num_experts
    routed experts at moe_intermediate + the router that picks between them.
    """
    dense = _mlp_block_params(a, g.dense_inter(a)) if g.dense_inter(a) > 0 else 0
    n_routed = g.num_experts(a)
    experts = _mlp_block_params(a, g.moe_inter(a)) * n_routed if n_routed > 0 else 0
    return dense + experts + router_params(a, g)


def weights_total(a: Arch) -> int:
    """Total transformer-block params loaded per forward step, summed over groups.

    Per layer: attention + dense MLP + all routed experts (+ shared experts). The dense
    and expert paths coexist (gemma4-A4B) or either is absent (pure-dense / pure-MoE).
    """
    total = 0
    for g in a.attn_groups:
        total += g.count * (weights_attn(a, g) + _mlp_resident_params(a, g))
    return total


# --- oracle-driven weight corrections (Gemma-specific, harmless elsewhere) ------
# weights_total counts transformer blocks only. Two corrections reconcile it with the
# meta-device oracle: (+) the tied embedding / lm_head table (counted once), and (-) the
# phantom global v_proj that attention_k_eq_v removes (V aliases K on global layers). These
# live here (next to weights_total, their only dependency) so the engine, the planner, and
# validate_oracle share one definition. At model precision corrected_weight_bytes matches the
# oracle to the byte; serving knobs then scale each resident class explicitly.

def embed_table_bytes(a: Arch) -> float:
    """Served resident bytes for embedding and lm_head storage.

    A tied model owns one vocab x hidden table at the common served-weight precision. An
    untied model owns an embedding at that precision plus a separate lm_head, which may use
    ``lm_head_dtype_bytes`` when the deployment explicitly excludes it from quantization.
    """
    params = a.vocab_size * a.hidden_size
    if a.tie_embeddings:
        return params * a.w_elem_bytes
    return params * (a.w_elem_bytes + a.lm_head_elem_bytes)


def embed_read_bytes(a: Arch, n_tok: int) -> float:
    """Vocab-table bytes one step READS (``embed_table_bytes`` is what stays resident).

    A tied model streams its one table for the logits. An untied model streams the lm_head
    table and gathers one embedding row per input token from its vocabulary shard, at most
    ``min(vocab, n_tok)`` rows, never the whole embedding table.
    """
    if a.tie_embeddings:
        return embed_table_bytes(a)
    rows = min(a.vocab_size, int(n_tok))
    return a.hidden_size * (a.vocab_size * a.lm_head_elem_bytes + rows * a.w_elem_bytes)


def phantom_global_vproj_bytes(a: Arch) -> float:
    """V-projection params weights_total counts on global layers but attention_k_eq_v removes
    (V aliases K there). Zero unless the config sets attention_k_eq_v."""
    if not a.attention_k_eq_v:
        return 0
    total = 0
    for g in a.attn_groups:
        if g.kv_seq_cap is None:  # global (full-context) layers alias V to K
            total += g.count * (a.hidden_size * g.n_kv_heads * g.head_dim)
    return total * a.w_elem_bytes


def corrected_weight_bytes(a: Arch) -> float:
    """Resident weight bytes reconciled with the oracle: blocks + embed table - phantom vproj."""
    return weights_total(a) * a.w_elem_bytes + embed_table_bytes(a) - phantom_global_vproj_bytes(a)


def flops_per_token(a: Arch, seq_len: int) -> float:
    """Matmul FLOPs to process ONE token, summed over attention groups.

    factor 2 = multiply-add. Attention scores (QK^T) and context (PV) scale with
    the per-layer effective context = min(seq_len, kv_seq_cap) -- so sliding-window
    layers stop growing past their window. MoE routes to `experts_per_tok` experts
    (+ shared experts run every token). The attention-score term uses the per-head
    score width: qk_head_dim for the scores, v_head_dim for the context, for MLA.
    """
    total = 0.0
    for g in a.attn_groups:
        eff_ctx = seq_len if g.kv_seq_cap is None else min(seq_len, g.kv_seq_cap)
        attn_proj = 2 * weights_attn(a, g)
        if g.mla is not None:
            score_dim = g.mla.qk_head_dim + g.mla.v_head_dim
            attn_scores = 2 * g.n_q_heads * score_dim * eff_ctx
        else:
            attn_scores = 4 * g.n_q_heads * g.head_dim * eff_ctx
        # FFN FLOPs: the always-on dense MLP (incl. folded shared experts) PLUS the active
        # routed experts, each path at its own intermediate, PLUS the router that scores every
        # token against every expert. 6 = 2 (MAC) * 3 (gate/up/down); the router is one matmul,
        # so 2 (MAC) * hidden * num_experts.
        dense_mlp = 6 * a.hidden_size * g.dense_inter(a) if g.dense_inter(a) > 0 else 0
        active = g.experts_per_tok(a)
        moe_mlp = 6 * a.hidden_size * g.moe_inter(a) * active if active > 0 else 0
        router = 2 * router_params(a, g)
        total += g.count * (attn_proj + attn_scores + dense_mlp + moe_mlp + router)
    return total


# --- per-component accounting (consumed by the planner/ segments) --------------
# Attention splits into Q/O vs K/V because they shard differently under TP: Q/O shard
# across the query-head count (full TP), but K/V shard only to n_kv_heads and then
# REPLICATE (TP/n_kv copies). Keeping them separate lets the planner's weight AND flop
# segments both charge the KV replication correctly. MLA has no separate per-KV-head K/V
# projection (it caches a shared latent), so its whole attention block is treated as
# Q/O-style (no kv-replication split) -- a documented simplification.

def attn_qo_params(a: Arch, g: AttnGroup) -> int:
    """Attention params that shard across the full query-head count (TP): Q + O (GQA),
    or the entire MLA projection set (q_a/q_b/kv_a/kv_b/o) since MLA has no replicated
    per-KV-head K/V projection."""
    if g.mla is not None:
        return weights_attn(a, g)  # whole MLA block; no kv-replication split
    q = a.hidden_size * g.n_q_heads * g.head_dim
    o = g.n_q_heads * g.head_dim * a.hidden_size
    return q + o


def attn_kv_params(a: Arch, g: AttnGroup) -> int:
    """Attention K+V projection params -- the part that shards to min(TP, n_kv) and then
    REPLICATES. Zero for MLA (folded into attn_qo_params)."""
    if g.mla is not None:
        return 0
    return 2 * a.hidden_size * g.n_kv_heads * g.head_dim


def active_attention_pairs(seq_len: int, cap: Optional[int] = None) -> int:
    """Causal query/key pairs for an empty-prefix prefill.

    Query position ``q`` (1-indexed) can see ``min(q, cap)`` keys for a capped
    attention window and all ``q`` preceding/current keys for full attention.
    Counting the dense ``S * min(S, cap)`` rectangle would include masked future
    positions and can overstate a model floor by almost 2x.
    """
    seq_len = int(seq_len)
    if seq_len < 0:
        raise ValueError("seq_len must be non-negative, got %r" % seq_len)
    if seq_len == 0:
        return 0
    if cap is None:
        return seq_len * (seq_len + 1) // 2
    cap = int(cap)
    if cap <= 0:
        raise ValueError("attention cap must be positive, got %r" % cap)
    active = min(seq_len, cap)
    return active * (active + 1) // 2 + max(seq_len - active, 0) * active


def attn_score_flops_per_token(a: Arch, g: AttnGroup, seq_len: int) -> float:
    """Decode QK^T + PV FLOPs for one token (factor already includes MAC).

    Prefill is not ``this value * seq_len``: a causal prompt has triangular
    active-pair geometry. The segment cost engine uses ``active_attention_pairs``
    for prefill and this helper only for the per-pair coefficient.
    """
    eff_ctx = seq_len if g.kv_seq_cap is None else min(seq_len, g.kv_seq_cap)
    if g.mla is not None:
        score_dim = g.mla.qk_head_dim + g.mla.v_head_dim
        return 2 * g.n_q_heads * score_dim * eff_ctx
    return 4 * g.n_q_heads * g.head_dim * eff_ctx


def dense_mlp_flops_per_token(a: Arch, g: AttnGroup) -> float:
    """Always-on dense MLP FLOPs/token for one layer of group g (0 if no dense path)."""
    return 6 * a.hidden_size * g.dense_inter(a) if g.dense_inter(a) > 0 else 0.0


def moe_flops_per_token(a: Arch, g: AttnGroup) -> float:
    """Active routed-expert FLOPs/token for one layer of group g (0 if dense-only)."""
    active = g.experts_per_tok(a)
    return 6 * a.hidden_size * g.moe_inter(a) * active if active > 0 else 0.0


# --- analytic totals (the oracle-validation reference) + comm model ------------


def kv_bytes_total(a: Arch, seq_len: int, bs: int) -> float:
    """K + V cache bytes for the whole batch, summed over attention groups.

    Each group caches min(seq_len, kv_seq_cap) tokens -- sliding-window layers are
    capped at their window, so they do NOT grow with long context.
    """
    total = 0.0
    for g in a.attn_groups:
        eff_ctx = seq_len if g.kv_seq_cap is None else min(seq_len, g.kv_seq_cap)
        if g.mla is not None:
            # MLA caches ONE compressed latent (kv_lora_rank + qk_rope_head_dim) per
            # token per layer -- no factor 2, no n_kv_heads. This is the whole point
            # of MLA: the cache is ~(2*n_kv_heads*head_dim / kv_cache_dim)x smaller.
            per_tok = g.mla.kv_cache_dim
        else:
            per_tok = 2 * g.n_kv_heads * g.head_dim
        total += g.count * per_tok * a.kv_elem_bytes * eff_ctx * bs
    return total


def tokens_per_step(seq_len: int, bs: int, prefill: bool) -> int:
    """Tokens processed in one timed step.

    Prefill processes the whole prompt at once (S*bs tokens). Decode produces one
    new token per sequence per step, so the batch yields `bs` tokens per step.
    """
    return seq_len * bs if prefill else bs


def _axis_link_bw(hw: HW, degree: int) -> float:
    """Link BW for a ring/axis collective spanning `degree` ranks.

    A collective that fits inside one node rides the within-node link. Single-node
    serving is a hard scope constraint of this model, so a degree exceeding one
    node's logical-core count is a caller bug, not a config to price: it raises
    rather than silently falling back to the cross-node link (which previously let
    the sweep return, and rank, multi-node configs).

    `link_bw_cross_node_bytes_per_s` is retained on HW as the torus bisection proxy behind
    HW.alltoall_bw(), which no current comm term reads (see the HW.topology note).
    """
    if degree > hw.cores_per_node:
        raise ValueError(
            f"collective degree {degree} exceeds cores_per_node {hw.cores_per_node}: "
            "multi-node / multi-instance serving is out of scope for this planner. "
            "Keep TP * DP within a single node."
        )
    return hw.link_bw_within_node_bytes_per_s


def _act_bytes(a: Arch, seq_len: int, bs: int, prefill: bool) -> float:
    """Activation-tensor message size: the per-step tokens x hidden, in bytes."""
    return tokens_per_step(seq_len, bs, prefill) * a.hidden_size * a.dtype_bytes


def gqa_ratio(a: Arch) -> float:
    """Query-per-KV-head ratio g = n_q / n_kv (max over groups). MHA -> 1; GQA -> g>1.

    CP ships the K/V tensors around the ring, so its volume divides by g: GQA caches
    g-fewer KV heads than query heads, so there is g-fewer K/V to exchange.
    """
    return max(g.n_q_heads / g.n_kv_heads for g in a.attn_groups)


# --- intra-node collective cost model (per-hop latency + achieved bandwidth) ----------
# Ring/KangaRing collective cost = latency + transfer (AWS Neuron intra-node collectives):
#   https://awsdocs-neuron.readthedocs-hosted.com/en/latest/neuron-runtime/explore/intranode-collective-comm.html
# Per-hop Ring latency is ~1-2 us (HBM-load dependent); we use 1.5 us/hop. The transfer
# term rides an ACHIEVED intra-node bandwidth of ~100 GB/s -- the doc's own throughput
# reference (100 GB/s => 1 MB in 10 us), well below the raw link peak because the small
# activation messages a decode step issues never reach link BW.
# NOTE: this is an INTRA-NODE model -- all ranks of the collective within a single node.
# Cross-node / multi-node collective scaling is out of scope for these terms.
COLLECTIVE_PER_HOP_LATENCY_S = 1.5e-6        # ~1-2 us/hop Ring latency (doc); we pick 1.5 us
COLLECTIVE_INTRANODE_BW_BYTES_PER_S = 100e9  # achieved intra-node BW (doc's 100 GB/s reference)


# --- measured collective latency: one record type (references/collectives-data.md) -------------------------
# A collectives file holds one record per (operation, group size, rank stride) on one shared size grid; a size its
# source did not measure is null (N/A). load_collective_calibration enforces the format and
# collective_calibration_lookup is the one lookup every collective price goes through.
COLLECTIVES_SCHEMA = "nad-collectives/1"
COLLECTIVES_SIZES_BYTES = (256, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304,
                           16777216, 67108864, 268435456, 1073741824)
_COLLECTIVE_OPERATIONS = ("all_reduce", "all_gather", "reduce_scatter", "all_to_all", "all_to_all_v")
_COLLECTIVE_PLACEMENTS = ("on_chip", "contiguous", "one_rank_per_chip", "cross_chip")
_COLLECTIVE_STATISTICS = ("p50", "avg")
_COLLECTIVES_HEADER = {"schema": COLLECTIVES_SCHEMA, "latency_unit": "microseconds", "statistic": "p50",
                       "size_convention": "nccom-test size(B)", "sizes_bytes": list(COLLECTIVES_SIZES_BYTES)}
_COLLECTIVE_RECORD_FIELDS = ("operation", "group_size", "stride", "placement", "concurrent_groups", "statistic",
                             "latency_us", "p99_us", "source")
_COLLECTIVE_RECORD_REQUIRED = ("operation", "group_size", "stride", "placement", "concurrent_groups", "latency_us",
                               "source")
_PERFBOT_SOURCE_FIELDS = frozenset({"kind", "suite", "cadence", "date", "runtime_commit", "suite_commit"})
_HAND_SOURCE_FIELDS = frozenset({"kind", "tool", "host", "date", "provisional"})
_HAND_SOURCE_OPTIONAL = frozenset({"replaced_by", "procedure", "deviations"})
# The values collectives.schema.json constrains (mirrored exactly): the perf-bot cadence, the YYYY-MM-DD date of either
# source kind, and the suite name, which starts with the platform.
_PERFBOT_CADENCES = frozenset({"nightly", "weekly", "once-off"})
_SOURCE_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_PERFBOT_SUITE_PATTERN = re.compile(r"^(trn2|trn3)")


def collective_placement(group_size: int, stride: int, ranks_per_chip: int) -> str:
    """Placement of the group {0, stride, ..., (group_size - 1) * stride} on chips of ``ranks_per_chip`` ranks:
    on_chip, one_rank_per_chip, contiguous (stride 1 over several chips) or cross_chip."""
    ranks = [k * stride for k in range(group_size)]
    chips = [r // ranks_per_chip for r in ranks]
    if chips[0] == chips[-1]:
        return "on_chip"
    if len(set(chips)) == len(chips):
        return "one_rank_per_chip"
    return "contiguous" if stride == 1 else "cross_chip"


def _validate_collectives_table(raw, source: str, resolved_path: str, ranks_per_node: Optional[int] = None,
                                ranks_per_chip: Optional[int] = None) -> dict:
    """Validate one collectives file (references/collectives-data.md) and index its records."""
    if not isinstance(raw, dict):
        raise ValueError(f"{source}: a collectives file must be an object")
    if "operations" in raw or "curves" in raw:
        raise ValueError(
            f"{source}: this is the retired collectives format (operations / curves); a collectives file now holds "
            f"{COLLECTIVES_SCHEMA} records, see references/collectives-data.md")
    for key, value in _COLLECTIVES_HEADER.items():
        if raw.get(key) != value:
            raise ValueError(f"{source}: {key} must be {value!r}")
    warned: List[str] = []
    extra = sorted(set(raw) - set(_COLLECTIVES_HEADER) - {"platform", "lnc", "records"})
    if extra:
        warned.append(f"{source}: keys outside the schema are ignored: {extra}")
    if not isinstance(raw.get("platform"), str) or not raw["platform"]:
        raise ValueError(f"{source}: platform must name the target, such as 'trn2'")
    if not isinstance(raw.get("lnc"), int) or isinstance(raw["lnc"], bool) or raw["lnc"] < 1:
        raise ValueError(f"{source}: lnc must be a positive integer")
    records = raw.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError(f"{source}: records must be a non-empty list")
    n_sizes = len(COLLECTIVES_SIZES_BYTES)
    index = {}
    for i, rec in enumerate(records):
        tag = f"{source}: records[{i}]"
        if not isinstance(rec, dict):
            raise ValueError(f"{tag} must be an object")
        missing = [f for f in _COLLECTIVE_RECORD_REQUIRED if f not in rec]
        if missing:
            raise ValueError(f"{tag} lacks {missing}")
        extra = sorted(set(rec) - set(_COLLECTIVE_RECORD_FIELDS))
        if extra:
            warned.append(f"{tag}: keys outside the schema are ignored: {extra}")
        op, n, stride, groups = rec["operation"], rec["group_size"], rec["stride"], rec["concurrent_groups"]
        if op not in _COLLECTIVE_OPERATIONS:
            raise ValueError(f"{tag}.operation must be one of {_COLLECTIVE_OPERATIONS}")
        for key, value, low in (("group_size", n, 2), ("stride", stride, 1), ("concurrent_groups", groups, 1)):
            if not isinstance(value, int) or isinstance(value, bool) or value < low:
                raise ValueError(f"{tag}.{key} must be an integer >= {low}")
        if rec["placement"] not in _COLLECTIVE_PLACEMENTS:
            raise ValueError(f"{tag}.placement must be one of {_COLLECTIVE_PLACEMENTS}")
        if ranks_per_node is not None and ((n - 1) * stride >= ranks_per_node or n * groups > ranks_per_node):
            raise ValueError(f"{tag}: {groups} groups of {n} ranks at stride {stride} do not fit in {ranks_per_node} ranks")
        if ranks_per_chip is not None:
            derived = collective_placement(n, stride, ranks_per_chip)
            if rec["placement"] != derived:
                raise ValueError(f"{tag}: placement {rec['placement']!r}, but {n} ranks at stride {stride} are {derived!r}")
        if rec.get("statistic", "p50") not in _COLLECTIVE_STATISTICS:
            raise ValueError(f"{tag}.statistic must be one of {_COLLECTIVE_STATISTICS}")
        latency = rec["latency_us"]
        if not isinstance(latency, list) or len(latency) != n_sizes:
            raise ValueError(f"{tag}.latency_us needs {n_sizes} entries, a value or null for each size")
        for j, value in enumerate(latency):
            if value is not None and (not isinstance(value, (int, float)) or isinstance(value, bool)
                                      or value <= 0 or not math.isfinite(value)):
                raise ValueError(f"{tag}.latency_us[{j}] must be a positive number or null")
        if sum(value is not None for value in latency) < 2:
            raise ValueError(f"{tag} needs at least two measured sizes")
        p99 = rec.get("p99_us")
        if p99 is not None:
            if not isinstance(p99, list) or len(p99) != n_sizes:
                raise ValueError(f"{tag}.p99_us needs {n_sizes} entries")
            for j, value in enumerate(p99):
                if value is not None and (not isinstance(value, (int, float)) or isinstance(value, bool)
                                          or value <= 0 or not math.isfinite(value)):
                    raise ValueError(f"{tag}.p99_us[{j}] must be a positive number or null")
            if any(a is not None and b is not None and b < a for a, b in zip(latency, p99)):
                raise ValueError(f"{tag}: p99_us below latency_us")
        src = rec["source"]
        kind = src.get("kind") if isinstance(src, dict) else None
        required, allowed = {"perf-bot": (_PERFBOT_SOURCE_FIELDS, _PERFBOT_SOURCE_FIELDS),
                             "hand-measured": (_HAND_SOURCE_FIELDS, _HAND_SOURCE_FIELDS | _HAND_SOURCE_OPTIONAL),
                             }.get(kind, (None, None))
        if required is None or not required <= set(src):
            raise ValueError(f"{tag}.source must be a complete perf-bot or hand-measured source")
        if not set(src) <= allowed:
            warned.append(f"{tag}.source: keys outside the schema are ignored: {sorted(set(src) - allowed)}")
        if not isinstance(src.get("date"), str) or not _SOURCE_DATE_PATTERN.match(src["date"]):
            raise ValueError(f"{tag}.source.date must be YYYY-MM-DD")
        if src["kind"] == "perf-bot":
            if src.get("cadence") not in _PERFBOT_CADENCES:
                raise ValueError(f"{tag}.source.cadence must be one of {sorted(_PERFBOT_CADENCES)}")
            if not isinstance(src.get("suite"), str) or not _PERFBOT_SUITE_PATTERN.match(src["suite"]):
                raise ValueError(f"{tag}.source.suite must name the perf-bot suite, starting with the platform (trn2 or trn3)")
        if src["kind"] == "hand-measured" and src.get("provisional") is not True:
            warned.append(f"{tag}: a hand-measured record is taken as provisional")
            src["provisional"] = True
        key = (op, n, stride)
        if key in index:
            raise ValueError(f"{tag}: a second record for {op} on {n} ranks at stride {stride}")
        index[key] = rec
    for message in warned:
        warnings.warn(message, stacklevel=2)
    table = dict(raw)
    table["_index"] = index
    table["_resolved_path"] = os.path.abspath(resolved_path)
    table["_warnings"] = warned
    return table


def load_collective_calibration(json_path: str, ranks_per_node: Optional[int] = None,
                                ranks_per_chip: Optional[int] = None) -> dict:
    """Load and validate one collectives file (references/collectives-data.md)."""
    with open(json_path) as handle:
        raw = json.load(handle)
    return _validate_collectives_table(raw, json_path, json_path, ranks_per_node, ranks_per_chip)


def collective_calibration_lookup(
    hw: Optional[HW],
    operation: str,
    degree: int,
    message_bytes: float,
    stride: int = 1,
) -> dict:
    """Measured latency of one collective on ``degree`` ranks at rank ``stride``: the one lookup.

    It takes the record for (operation, group size, stride): the measured value at a measured size, else log-log
    interpolation between the two measured sizes around the message, skipping N/A entries. ``seconds`` is None, and
    the caller falls back to the analytical model, for a message below the record's first measured size or above its
    last (``fallback_reason`` "message_size_out_of_range") and for a group with no record ("group_not_measured").
    ``stride`` is the group's rank stride. A caller that passes none is looked up as a contiguous group (stride 1):
    the ring helpers do, so until their callers pass the group's stride a DP column priced through them meets the
    contiguous record of its size, as on mainline.
    """
    calibration = getattr(hw, "collective_calibration", None) if hw is not None else None
    base = {
        "operation": operation,
        "group_size": degree,
        "group_rank_stride": stride,
        "benchmark_message_bytes": message_bytes,
        "seconds": None,
        "cost_model": "analytical",
        "fallback_reason": "calibration_not_configured",
    }
    if calibration is None:
        return base
    if stride is None:                                  # no constant stride: no record covers it
        return {**base, "fallback_reason": "group_not_measured"}
    record = calibration["_index"].get((operation, int(degree), int(stride)))
    if record is None:
        return {**base, "fallback_reason": "group_not_measured"}
    measured = [(size, value) for size, value in zip(COLLECTIVES_SIZES_BYTES, record["latency_us"])
                if value is not None]
    sizes = [size for size, _ in measured]
    values = [value for _, value in measured]
    if message_bytes < sizes[0] or message_bytes > sizes[-1]:
        return {**base, "fallback_reason": "message_size_out_of_range"}
    index = bisect.bisect_left(sizes, message_bytes)
    if sizes[index] == message_bytes:
        latency_us, interpolation, bracket = values[index], "exact", [message_bytes, message_bytes]
    else:
        lower, upper = sizes[index - 1], sizes[index]
        fraction = math.log(message_bytes / lower) / math.log(upper / lower)
        latency_us = math.exp(math.log(values[index - 1])
                              + fraction * math.log(values[index] / values[index - 1]))
        interpolation, bracket = "log_log", [lower, upper]
    return {
        **base,
        "seconds": latency_us * 1e-6,
        "latency_us": latency_us,
        "cost_model": "empirical",
        "fallback_reason": None,
        "statistic": record.get("statistic", calibration["statistic"]),
        "interpolation": interpolation,
        "bracket_bytes": bracket,
        "calibration_source": record["source"],
        "calibration_path": calibration.get("_resolved_path"),
    }


def collective_cost_model_summary(hw: HW) -> dict:
    """Serializable description of the active collective model."""
    calibration = getattr(hw, "collective_calibration", None)
    load_warnings = list(getattr(hw, "load_warnings", []))
    if calibration is None:
        return {
            "mode": "analytical",
            "per_hop_latency_s": COLLECTIVE_PER_HOP_LATENCY_S,
            "achieved_bandwidth_bytes_per_s": COLLECTIVE_INTRANODE_BW_BYTES_PER_S,
            **({"warnings": load_warnings} if load_warnings else {}),
        }
    records = calibration["records"]
    groups = {}
    for rec in records:
        groups.setdefault(rec["operation"], []).append((rec["group_size"], rec["stride"]))
    return {
        "mode": "empirical_with_analytical_fallback",
        "schema": calibration["schema"],
        "path": calibration.get("_resolved_path"),
        "statistic": calibration["statistic"],
        "records": len(records),
        "measured_groups": {op: [f"{n} ranks stride {s}" for n, s in sorted(v)] for op, v in sorted(groups.items())},
        "lookup": "the record for (operation, group size, stride); log-log between measured sizes",
        "fallback": "analytical for a group with no record or a message outside its measured sizes",
        "not_p50": [f"{r['operation']} {r['group_size']} ranks stride {r['stride']}" for r in records
                    if r.get("statistic", "p50") != "p50"],
        "provisional": sum(r["source"]["kind"] == "hand-measured" for r in records),
        **({"warnings": load_warnings} if load_warnings else {}),
    }


def _ring_allreduce_analytical_s(n: int, msg_bytes: float) -> float:
    """Analytical fallback for one ring AllReduce."""
    if n <= 1:
        return 0.0
    hops = 2 * (n - 1)
    return (
        hops * COLLECTIVE_PER_HOP_LATENCY_S
        + (2 * (n - 1) / n)
        * msg_bytes / COLLECTIVE_INTRANODE_BW_BYTES_PER_S
    )


def ring_allreduce_s(
    n: int,
    msg_bytes: float,
    hw: Optional[HW] = None,
) -> float:
    """Cost (seconds) of ONE AllReduce over `n` contiguous ranks on a `msg_bytes` tensor.

    Priced by ``price_collective``: the measured record for this group when the hardware loads a
    collectives file, else the analytical ring (``_ring_allreduce_analytical_s``). Defined once and
    shared by every AllReduce term (TP, EP) so the terms cannot drift apart.
    """
    return price_collective(hw, "all_reduce", n, msg_bytes)["seconds"]


def _ring_allgather_analytical_s(n: int, local_bytes: float) -> float:
    """Analytical ring AllGather from a ``local_bytes`` shard on each rank: ``n-1`` hops, each
    rank sending one local shard per hop, so ``(n-1) * local_bytes`` per rank."""
    if n <= 1:
        return 0.0
    hops = n - 1
    return hops * COLLECTIVE_PER_HOP_LATENCY_S + hops * local_bytes / COLLECTIVE_INTRANODE_BW_BYTES_PER_S


def ring_allgather_s(
    n: int,
    local_bytes: float,
    hw: Optional[HW] = None,
) -> float:
    """Cost of one AllGather over `n` contiguous ranks from a ``local_bytes`` shard on each rank
    (``price_collective``; the benchmark size is the gathered result, ``n * local_bytes``)."""
    return price_collective(hw, "all_gather", n, local_bytes=local_bytes)["seconds"]


def _ring_reducescatter_analytical_s(n: int, full_bytes: float) -> float:
    """Analytical ring ReduceScatter from a full input tensor on each rank."""
    if n <= 1:
        return 0.0
    hops = n - 1
    return (hops * COLLECTIVE_PER_HOP_LATENCY_S
            + (n - 1) / n * full_bytes / COLLECTIVE_INTRANODE_BW_BYTES_PER_S)


def ring_reducescatter_s(
    n: int,
    full_bytes: float,
    hw: Optional[HW] = None,
) -> float:
    """Cost of one ReduceScatter over `n` contiguous ranks from a full input tensor on each rank
    (``price_collective``)."""
    return price_collective(hw, "reduce_scatter", n, full_bytes)["seconds"]


def dcp_attention_collective_specs(
        a: Arch,
        hw: HW,
        group: AttnGroup,
        effective_tp: int,
        degree: int,
        rows: float,
        nki_kernel: bool = True) -> tuple:
    """Physical collectives for one vLLM Neuron DCP attention invocation.

    Historical KV remains sequence-sharded and local. DCP gathers the current
    query and one fp32 partial LSE per gathered query head. The runtime's
    ``auto`` output route uses AllToAll for the NKI kernel at DCP >= 4; DCP 2
    and the PyTorch fallback use ReduceScatter.
    """
    if degree <= 1:
        return ()
    if effective_tp < 1:
        raise ValueError("effective_tp must be positive")

    query_width = (
        group.n_q_heads * group.mla.qk_head_dim
        if group.mla is not None
        else group.n_q_heads * group.head_dim
    )
    output_width = (
        group.n_q_heads * group.mla.v_head_dim
        if group.mla is not None
        else group.n_q_heads * group.head_dim
    )
    q_local = rows * query_width / effective_tp * a.dtype_bytes
    output_local = rows * output_width / effective_tp * a.dtype_bytes
    # Q has already been gathered when the local attention kernel emits LSE.
    lse_local = rows * group.n_q_heads / effective_tp * degree * 4
    output_full = output_local * degree
    use_output_alltoall = nki_kernel and degree >= 4
    output = (
        {
            "operation_type": "all_to_all_output",
            "message_bytes": output_full,
            "wire_bytes_per_rank": (degree - 1) / degree * output_full,
            "physical_collective": "all_to_all",
            "implementation_path": "nki_dcp_auto",
            "seconds": pairwise_alltoall_s(hw, degree, output_full),
        }
        if use_output_alltoall
        else {
            "operation_type": "reduce_scatter_output",
            "message_bytes": output_full,
            "wire_bytes_per_rank": (degree - 1) / degree * output_full,
            "physical_collective": "reduce_scatter",
            "implementation_path": (
                "nki_dcp_auto"
                if nki_kernel
                else "pytorch_dcp_fallback"
            ),
            "seconds": ring_reducescatter_s(degree, output_full, hw),
        }
    )

    return (
        {
            "operation_type": "all_gather_q",
            "message_bytes": q_local * degree,
            "wire_bytes_per_rank": (degree - 1) * q_local,
            "physical_collective": "all_gather",
            "implementation_path": "dcp_q_gather",
            "seconds": ring_allgather_s(degree, q_local, hw),
        },
        {
            "operation_type": "all_gather_lse",
            "message_bytes": lse_local * degree,
            "wire_bytes_per_rank": (degree - 1) * lse_local,
            "physical_collective": "all_gather",
            "implementation_path": "dcp_lse_gather",
            "seconds": ring_allgather_s(degree, lse_local, hw),
        },
        output,
    )


def _pairwise_alltoall_analytical_s(hw: Optional[HW], n: int, tensor_bytes: float) -> float:
    """Analytical native equal-split AllToAll: ``n-1`` hops, ``(n-1)/n`` of the input sent, at the
    lower of the topology's AllToAll bandwidth and the ring models' achieved bandwidth."""
    if n <= 1:
        return 0.0
    hops = n - 1
    transfer_bytes = (n - 1) / n * tensor_bytes
    achieved_bw = COLLECTIVE_INTRANODE_BW_BYTES_PER_S
    if hw is not None:
        achieved_bw = min(hw.alltoall_bw(), achieved_bw)
    return hops * COLLECTIVE_PER_HOP_LATENCY_S + transfer_bytes / achieved_bw


def pairwise_alltoall_s(hw: HW, n: int, tensor_bytes: float) -> float:
    """Cost of one native equal-split AllToAll over ``n`` contiguous ranks.

    vLLM Neuron Attention DP swaps the batch and head axes with AllToAll on a DP-column
    group. Each rank keeps ``1/n`` of its input and sends the other ``(n-1)/n``. Priced by
    ``price_collective`` as the native AllToAll: its measured record, else the analytical
    pairwise model (``_pairwise_alltoall_analytical_s``), never the AllGather-and-slice proxy.
    Trn2 does not use this path for Attention DP because the current vLLM Neuron
    implementation falls back to a ring AllGather followed by a local slice.
    """
    return price_collective(hw, "all_to_all", n, local_bytes=tensor_bytes,
                            proxy_when_unmeasured=False)["seconds"]


# --- the single collective pricing entry ---------------------------------------------------

NATIVE_ALL_TO_ALL = "native_all_to_all"
ALL_GATHER_SLICE = "all_gather_then_local_slice"


class RefusedCollectiveGroup(ValueError):
    """A collective on a rank group vLLM Neuron's parallel state refuses to build: a SWEPT group
    (attention DP, encoder DP; ``planner.shard.Group.swept``) spanning chips at a refused stride
    (``hw.runtime_constraints``, references/trn2_runtime_constraints.json). It is never priced; a
    route that needs the group cannot launch. Every other group at a refused stride is priced and
    its record carries vLLM's warning (``runtime_warning``), as vLLM logs it and launches."""


def _group_shape(group, hw):
    """(size, stride, concurrent groups, span, name, routable, swept) of a bare rank count (a
    contiguous group) or a ``planner.shard.Group``."""
    if isinstance(group, int):
        return group, 1, 1, None, None, True, False
    span = group.span(hw) if hasattr(group, "span") else None
    routable = group.routable(hw) if hasattr(group, "routable") else True
    # the stride on this hardware: None for a group without a constant stride (the trn2 8x8 mesh)
    stride = group.rank_stride(hw) if hasattr(group, "rank_stride") else int(getattr(group, "stride", 1))
    return (int(group.size), stride, int(getattr(group, "count", 1)),
            span, getattr(group, "name", None), routable, bool(getattr(group, "swept", False)))


def collective_record_exists(hw: Optional[HW], operation: str, degree: int, stride) -> bool:
    """Whether the hardware file ships a measured record for ``operation`` on ``degree`` ranks at this constant
    ``stride`` (None, a varying stride, matches no record), whatever the message size: the admission test for a
    collective the runtime supports irregularly."""
    calibration = getattr(hw, "collective_calibration", None) if hw is not None else None
    if calibration is None or stride is None:
        return False
    return (operation, int(degree), int(stride)) in calibration["_index"]


def _analytical_collective_s(hw: Optional[HW], operation: str, n: int, benchmark_bytes: float) -> float:
    """The analytical ring estimate for ``benchmark_bytes`` in nccom-test's size convention."""
    if operation == "all_reduce":
        return _ring_allreduce_analytical_s(n, benchmark_bytes)
    if operation == "all_gather":
        return _ring_allgather_analytical_s(n, benchmark_bytes / n)
    if operation == "reduce_scatter":
        return _ring_reducescatter_analytical_s(n, benchmark_bytes)
    return _pairwise_alltoall_analytical_s(hw, n, benchmark_bytes)


def price_collective(
    hw: Optional[HW],
    operation: str,
    group,
    message_bytes: Optional[float] = None,
    *,
    local_bytes: Optional[float] = None,
    all_to_all_impl: str = NATIVE_ALL_TO_ALL,
    proxy_when_unmeasured: bool = True,
) -> dict:
    """Seconds and wire bytes of ONE collective on one process group: the single pricing entry.

    ``group`` is a ``planner.shard.Group`` (size, constant rank stride, concurrent groups) or a
    bare rank count, a contiguous group. Byte semantics per operation: ``all_gather`` takes the
    per-rank ``local_bytes`` (``message_bytes`` = the gathered result); ``reduce_scatter`` and
    ``all_reduce`` take the per-rank input in ``message_bytes``; ``all_to_all`` and
    ``all_to_all_v`` take the per-rank input in ``local_bytes`` (or ``message_bytes``).

    The rule, in order: a collective with no bytes is not issued and costs nothing; a swept group
    (attention DP, encoder DP) at a refused stride raises ``RefusedCollectiveGroup`` and is never
    priced, any other group at a refused stride is priced with vLLM's warning; otherwise the one lookup
    (``collective_calibration_lookup``) on the record for this operation, group size and stride,
    and the analytical ring for a group with no record. A logical AllToAll is priced as the
    physical collective that implements it: an AllGather of the full local input plus a local
    slice where the framework does that (``ALL_GATHER_SLICE``) or, with ``proxy_when_unmeasured``,
    where no AllToAll record covers the group; else the native AllToAll. The variable AllToAll
    (``all_to_all_v``) prices from its own record, else as the fixed-size AllToAll of its group, else
    from the fixed-size AllToAll record of its size (the contiguous group's), else analytically.
    """
    n, stride, count, span, name, routable, swept = _group_shape(group, hw)
    out = {"operation": operation, "group_size": n, "group_rank_stride": stride,
           "concurrent_groups": count, "span": span, "process_group": name,
           "physical_collective": operation, "provisional": False}
    if n <= 1:
        return {**out, "seconds": 0.0, "wire_bytes_per_rank": 0.0,
                "benchmark_message_bytes": 0.0, "cost_model": "trivial"}

    if operation == "all_gather":
        if local_bytes is None:
            local_bytes = float(message_bytes) / n
        benchmark, wire = n * float(local_bytes), (n - 1) * float(local_bytes)
    elif operation == "reduce_scatter":
        benchmark = float(message_bytes)
        wire = (n - 1) / n * benchmark
    elif operation == "all_reduce":
        benchmark = float(message_bytes)
        wire = 2 * (n - 1) / n * benchmark
    elif operation in ("all_to_all", "all_to_all_v"):
        benchmark = float(local_bytes if local_bytes is not None else message_bytes)
        wire = (n - 1) / n * benchmark
    else:
        raise ValueError(f"unknown collective operation {operation!r}")
    if benchmark <= 0:
        return {**out, "seconds": 0.0, "wire_bytes_per_rank": 0.0,
                "benchmark_message_bytes": 0.0, "cost_model": "no_bytes"}
    if not routable:
        if swept:
            raise RefusedCollectiveGroup(
                f"{operation} on the {name or 'unnamed'} group ({n} ranks at stride {stride}) spans chips "
                f"at a stride the runtime refuses at LNC {getattr(hw, 'lnc', None)}; vLLM Neuron's parallel "
                "state raises for this group (attention DP / encoder DP), so a route that needs it cannot launch")
        # every other group: vLLM Neuron logs a warning and launches; the record carries it
        warning = group.runtime_warning(hw) if hasattr(group, "runtime_warning") else None
        out["runtime_warning"] = warning or (
            f"{operation} on the {name or 'unnamed'} group ({n} ranks at stride {stride}) spans chips at a "
            f"stride the trn2 sweep measured as refused at LNC {getattr(hw, 'lnc', None)}; vLLM Neuron logs "
            "a warning for this group and launches")

    if operation == "all_to_all_v":
        if collective_calibration_lookup(hw, "all_to_all_v", n, benchmark, stride)["seconds"] is None:
            # the fixed-size AllToAll of this very group, priced without the AllGather-and-slice proxy: that proxy
            # is not a record of this group and must not be mistaken for one (or returned under an analytical label)
            fixed_a2a = price_collective(hw, "all_to_all", group, local_bytes=benchmark,
                                         all_to_all_impl=all_to_all_impl, proxy_when_unmeasured=False)
            if fixed_a2a["cost_model"] != "analytical":
                return {**fixed_a2a, "operation": "all_to_all_v",
                        "all_to_all_v_pricing": "no_all_to_all_v_record_fixed_size_all_to_all"}
            # no fixed-size record for this group either (a strided column, the varying-stride mesh): the
            # contiguous record of the same size, a measured floor under any placement of that many ranks; else
            # the analytical AllToAll, labelled as such
            same_size = collective_calibration_lookup(hw, "all_to_all", n, benchmark, 1)
            if same_size["seconds"] is None:
                return {**fixed_a2a, "operation": "all_to_all_v",
                        "all_to_all_v_pricing": "no_all_to_all_record_of_this_size_analytical"}
            source = same_size["calibration_source"]
            return {**out, "physical_collective": "all_to_all", "wire_bytes_per_rank": wire,
                    "benchmark_message_bytes": benchmark, "seconds": same_size["seconds"],
                    "cost_model": "empirical", "statistic": same_size["statistic"],
                    "interpolation": same_size["interpolation"], "record_group_rank_stride": 1,
                    "calibration_source": source.get("suite") or source.get("tool"),
                    "provisional": source.get("kind") == "hand-measured",
                    "all_to_all_v_pricing": "no_all_to_all_v_record_fixed_size_all_to_all_same_size"}
        out["all_to_all_v_pricing"] = "all_to_all_v_record"
    if operation == "all_to_all":
        measured = (all_to_all_impl != ALL_GATHER_SLICE and collective_calibration_lookup(
            hw, "all_to_all", n, benchmark, stride)["seconds"] is not None)
        if all_to_all_impl == ALL_GATHER_SLICE or (not measured and proxy_when_unmeasured):
            proxy = price_collective(hw, "all_gather", group, local_bytes=benchmark)
            return {**proxy, "operation": "all_to_all", "physical_collective": "all_gather",
                    "local_postprocess": "slice",
                    "all_to_all_pricing": ("framework_all_gather_then_slice"
                                           if all_to_all_impl == ALL_GATHER_SLICE
                                           else "no_all_to_all_record_all_gather_slice_proxy")}
        out["all_to_all_pricing"] = "native_all_to_all"

    lookup = collective_calibration_lookup(hw, operation, n, benchmark, stride)
    out.update(wire_bytes_per_rank=wire, benchmark_message_bytes=benchmark)
    if lookup["seconds"] is None:
        return {**out, "seconds": _analytical_collective_s(hw, operation, n, benchmark),
                "cost_model": "analytical", "fallback_reason": lookup["fallback_reason"]}
    source = lookup["calibration_source"]
    return {**out, "seconds": lookup["seconds"], "cost_model": "empirical",
            "statistic": lookup["statistic"], "interpolation": lookup["interpolation"],
            "calibration_source": source.get("suite") or source.get("tool"),
            "provisional": source.get("kind") == "hand-measured"}


def comm_tp_ms(a: Arch, hw: HW, TP: int, PP: int, seq_len: int, bs: int, prefill: bool) -> float:
    """Tensor-parallel AllReduce. 2 collectives/layer on the activation tensor.

    Ring AllReduce = ReduceScatter (TP-1 hops) + AllGather (TP-1 hops) = 2*(TP-1) hops,
    moving 2*(TP-1)/TP * msg_bytes per rank. Cost per collective is latency + transfer
    (AWS Neuron intra-node collective doc, linked above):
      latency  = 2*(TP-1) hops * per-hop latency (1.5 us)
      transfer = 2*(TP-1)/TP * msg_bytes / achieved-intra-node-BW (100 GB/s)
    INTRA-NODE model: assumes the TP group is within one node. For the small per-token
    activation messages of decode this is latency-dominated (transfer << latency); the
    transfer term only takes over at large messages (~0.5 MB, i.e. large batch).
    """
    if TP <= 1:
        return 0.0
    msg = _act_bytes(a, seq_len, bs, prefill)
    n_coll = 2 * (a.num_layers / PP)
    return n_coll * ring_allreduce_s(TP, msg, hw) * 1e3


# Alias: the TP AllReduce term is also exposed as comm_ms; the full per-strategy total is
# comm_total_ms below (the one the planner uses).
comm_ms = comm_tp_ms


def global_dcp_validation_error(a: Arch, TP: int, CP: int) -> Optional[str]:
    """Return why one graph-wide vLLM Neuron DCP setting is not launchable."""
    if CP <= 1:
        return None
    if TP % CP:
        return f"DCP {CP} must divide TP {TP}"
    if any(group.kv_seq_cap is not None for group in a.attn_groups):
        return (
            "graph-wide DCP is unsupported with capped/sliding attention; "
            "the current vLLM KV-cache contract requires DCP=1 for "
            "SlidingWindowSpec"
        )
    for group in a.attn_groups:
        kv_heads = 1 if group.mla is not None else max(group.n_kv_heads, 1)
        if TP < CP * kv_heads:
            return (
                f"DCP {CP} at TP {TP} cannot replicate {kv_heads} KV heads "
                "across a complete DCP group"
            )
        if group.n_q_heads % kv_heads:
            return (
                f"{group.n_q_heads} query heads are not divisible by "
                f"{kv_heads} KV heads"
            )
        if (group.n_q_heads // kv_heads) % CP:
            return (
                f"GQA ratio {group.n_q_heads // kv_heads} is not divisible "
                f"by DCP {CP}"
            )
    return None


def global_dcp_is_valid(a: Arch, TP: int, CP: int) -> bool:
    """Whether the requested graph-wide DCP degree can be emitted unchanged."""
    return global_dcp_validation_error(a, TP, CP) is None


def validate_global_dcp_config(a: Arch, TP: int, CP: int) -> None:
    """Reject a global DCP request instead of silently costing a smaller degree."""
    error = global_dcp_validation_error(a, TP, CP)
    if error is not None:
        raise ValueError(f"invalid global DCP configuration: {error}")


def _global_cp_degree(a: Arch, group: AttnGroup, TP: int, CP: int,
                      prefill: bool) -> int:
    """Effective implicit CP degree for one attention group.

    Global DCP is one exact framework setting that applies to prefill and decode alike.
    Validation happens before this helper, so neither phase silently substitutes a smaller
    per-attention degree.
    """
    if CP <= 1:
        return 1
    # vLLM Neuron runs DCP prefill whenever DCP > 1 (no separate prefill switch).
    return CP


def comm_cp_by_attention_ms(
        a: Arch, hw: HW, TP: int, CP: int, PP: int,
        seq_len: int, bs: int, prefill: bool) -> dict:
    """Global DCP communication through the implemented Q/LSE/output route."""
    validate_global_dcp_config(a, TP, CP)
    out = {}
    for group in a.attn_groups:
        degree = _global_cp_degree(a, group, TP, CP, prefill)
        if degree <= 1:
            continue
        label = (
            "mla"
            if group.mla is not None
            else "sliding" if group.kv_seq_cap is not None else "global"
        )
        # DCP prefill gathers the full-TP query heads of all S tokens across the DCP group
        # and ReduceScatters the merged output back by head (segmented_attention_cp).
        rows = (
            seq_len * bs
            if prefill
            else float(bs)
        )
        effective_tp = TP
        collectives = dcp_attention_collective_specs(
            a,
            hw,
            group,
            effective_tp,
            degree,
            rows,
            nki_kernel=not prefill,
        )
        time_ms = (
            group.count / PP
            * sum(item["seconds"] for item in collectives)
            * 1e3
        )
        out[label] = out.get(label, 0.0) + time_ms
    return out


def comm_cp_ms(a: Arch, hw: HW, TP: int, CP: int, PP: int,
               seq_len: int, bs: int, prefill: bool) -> float:
    """Total global DCP communication over all attention groups."""
    return sum(comm_cp_by_attention_ms(
        a, hw, TP, CP, PP, seq_len, bs, prefill).values())


def comm_pp_ms(a: Arch, hw: HW, PP: int, seq_len: int, bs: int, prefill: bool) -> float:
    """Pipeline P2P: (PP-1) inter-stage activation sends of bsh bytes.

    A microbatch's activations hand off stage->stage; total cross-stage volume is
    (PP-1)*bsh. Neighbor links only -- cheap and contention-free on a torus axis,
    trivial on a switch. Does NOT help/hurt single-request latency (already modeled
    via step_ms*PP elsewhere); this is the wire cost of the handoffs themselves.
    """
    if PP <= 1:
        return 0.0
    link_bw = _axis_link_bw(hw, PP)
    msg = _act_bytes(a, seq_len, bs, prefill)
    return (PP - 1) * (msg / link_bw + hw.collective_latency_s) * 1e3


def comm_total_ms(a: Arch, hw: HW, TP: int, PP: int, CP: int,
                  seq_len: int, bs: int, prefill: bool) -> dict:
    """All parallel-strategy communication terms (ms), plus their sum.

    Returns a dict so callers can see the per-strategy breakdown and pick either the
    total (these collectives are largely sequential within a step) or the dominant
    one. The expert dispatch's collectives are priced by the planner's ``cell`` as
    records of the MoE FFN component (``planner.routes.expert_dispatch_records``)."""
    tp = comm_tp_ms(a, hw, TP, PP, seq_len, bs, prefill)
    cp_by_attention = comm_cp_by_attention_ms(
        a, hw, TP, CP, PP, seq_len, bs, prefill)
    cp = sum(cp_by_attention.values())
    pp = comm_pp_ms(a, hw, PP, seq_len, bs, prefill)
    return {
        "tp": tp,
        "cp": cp,
        "cp_by_attention": cp_by_attention,
        "pp": pp,
        "total": tp + cp + pp,
    }


# --- bound combination + derived axes ------------------------------------------

def roofline_envelope(hw: HW, ai: float) -> float:
    """Roofline ceiling at a given arithmetic intensity, in FLOP/s.

    min(TE peak, AI * HBM BW). A HARDWARE function (the ceiling), distinct from AI itself
    (a workload property, defined on the cost Triple in planner/cost.py). Divide by 1e12
    for TFLOP/s.
    """
    return min(hw.te_peak_flops, ai * hw.hbm_bw_bytes_per_s)


# --- config loading ------------------------------------------------------------

class UnsupportedArchitecture(ValueError):
    """The HF config describes a model the analytical engine cannot represent."""

    def __init__(self, reasons):
        self.reasons = list(reasons)
        super().__init__("model architecture not supported by the analytical model: "
                         + "; ".join(self.reasons))


# Softmax-attention layer types the engine models; anything else in ``layer_types``
# (linear_attention, mamba, conv, ...) is a layer the engine has no cost model for.
_SUPPORTED_LAYER_TYPES = ("sliding_attention", "full_attention")
_REQUIRED_FIELDS = ("hidden_size", "num_attention_heads", "intermediate_size",
                    "num_hidden_layers", "vocab_size")
# Fields that only linear-attention / state-space (recurrent) layers carry.
_RECURRENT_FIELD_PREFIXES = ("linear_", "mamba_", "ssm_")
_RECURRENT_FIELDS = ("state_size", "conv_kernel", "time_step_rank")
_MLA_FIELDS = ("q_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim")


def unsupported_architecture_reasons(hf: dict) -> list:
    """Why the analytical engine cannot model this HF config ([] when it can)."""
    tc = hf.get("text_config", hf)
    reasons = []
    missing = [k for k in _REQUIRED_FIELDS if tc.get(k) is None]
    if missing:
        reasons.append("missing softmax-attention transformer fields: " + ", ".join(missing))
    layer_types = tc.get("layer_types")
    if layer_types:
        other = sorted({t for t in layer_types if t not in _SUPPORTED_LAYER_TYPES})
        if other:
            reasons.append("layer_types has layers the engine does not model: " + ", ".join(other)
                           + f" (supported: {', '.join(_SUPPORTED_LAYER_TYPES)})")
        n_layers = tc.get("num_hidden_layers")
        if n_layers is not None and len(layer_types) != n_layers:
            reasons.append(f"layer_types lists {len(layer_types)} layers but "
                           f"num_hidden_layers is {n_layers}")
    recurrent = sorted(k for k in tc if tc.get(k) is not None and (
        k in _RECURRENT_FIELDS or k.startswith(_RECURRENT_FIELD_PREFIXES)))
    if recurrent:
        reasons.append("linear-attention / state-space fields present: " + ", ".join(recurrent))
    # MLA (kv_lora_rank) needs every latent dimension; q_lora_rank may be null but must be present.
    if tc.get("kv_lora_rank") is not None:
        missing_mla = [k for k in _MLA_FIELDS if k not in tc]
        if missing_mla:
            reasons.append("Multi-head Latent Attention config (kv_lora_rank) is missing: "
                           + ", ".join(missing_mla))
    # The first_k_dense_replace MoE split (n_routed_experts) is not modelled with mixed attention.
    if tc.get("n_routed_experts") and not tc.get("enable_moe_block") and tc.get("layer_types"):
        reasons.append("n_routed_experts MoE with layer_types (split FFN x mixed attention) is not modelled")
    return reasons


# Exit status of a planner / entitlement CLI that refused an unsupported architecture.
UNSUPPORTED_ARCHITECTURE_EXIT = 3


def unsupported_architecture_result(error: UnsupportedArchitecture, artifact_type: str,
                                    runspec_path: str) -> dict:
    """The artifact a CLI writes in place of its normal output for an unsupported model."""
    try:
        with open(runspec_path) as f:
            model = json.load(f).get("model")
    except (OSError, ValueError):
        model = None
    return {
        "artifact_type": artifact_type,
        "status": "unsupported_architecture",
        "model": model,
        "runspec": os.path.abspath(runspec_path),
        "message": str(error),
        "reasons": error.reasons,
    }


def arch_from_hf(hf: dict) -> Arch:
    """Build an Arch from a HuggingFace config.json.

    Reads `text_config` (vision/audio towers are ignored for text-inference
    entitlement). Handles Gemma-style mixed attention: `layer_types` lists each
    layer as 'sliding_attention' or 'full_attention'; sliding layers cache only
    `sliding_window` tokens and use (num_key_value_heads, head_dim), while full
    layers cache the whole sequence and use (num_global_key_value_heads,
    global_head_dim). Falls back to a single uniform group when those keys are
    absent (standard Llama/Qwen-style configs).

    Raises ``UnsupportedArchitecture`` for a config the engine cannot represent
    (``unsupported_architecture_reasons``), rather than modelling it as something else.
    """
    reasons = unsupported_architecture_reasons(hf)
    if reasons:
        raise UnsupportedArchitecture(reasons)
    tc = hf.get("text_config", hf)  # tolerate a flat config too
    h = tc["hidden_size"]
    n_q = tc["num_attention_heads"]

    dtype = (tc.get("dtype") or hf.get("dtype") or "bfloat16").lower()
    dtype_bytes = 4 if "32" in dtype else 2

    dense_intermediate = tc["intermediate_size"]  # standalone dense MLP size

    # --- FFN parse. The FFN of a layer reduces to exactly two quantities for entitlement:
    #   (1) ALWAYS-ON intermediate width  -- run for every token (resident bytes + active
    #       FLOPs). This is the standalone dense MLP PLUS any shared experts. We FOLD
    #       shared experts into the dense width: a shared expert is, in every reference
    #       impl (deepseek DeepseekV3MLP, qwen2/3 Qwen*MLP, granitemoehybrid shared_mlp),
    #       just one always-on dense MLP run on every token and added -- there is no
    #       separate "shared" cost. N shared experts of width W == one dense MLP of width
    #       N*W. So we have NO shared-expert concept downstream; it is dense width.
    #   (2) ROUTED pool -- (num_experts resident, experts_per_tok active) at moe_intermediate.
    # Field names vary by model family; we accept every spelling we have verified in the
    # transformers configs, so the parse is robust to which convention a provider uses.
    moe_block_cfg = bool(tc.get("enable_moe_block"))
    n_routed = tc.get("n_routed_experts")

    # Routed-expert count: n_routed_experts (deepseek) | num_experts (qwen3_moe, mixtral,
    # olmoe, gpt_oss) | num_local_experts (mixtral, phimoe, granitemoe).
    num_experts = (n_routed if n_routed is not None
                   else tc.get("num_experts") if tc.get("num_experts") is not None
                   else tc.get("num_local_experts")) or 0
    # Active per token: num_experts_per_tok (universal) | top_k_experts (gemma4).
    experts_per_tok = tc.get("num_experts_per_tok") or tc.get("top_k_experts") or 0
    has_routed = num_experts > 0
    # Routed-expert intermediate: moe_intermediate_size (qwen*_moe, deepseek, qwen3_next) |
    # expert_intermediate_size, else the dense intermediate (mixtral/phimoe/olmoe/gpt_oss
    # reuse intermediate_size for experts).
    moe_intermediate = (tc.get("moe_intermediate_size") or tc.get("expert_intermediate_size")
                        or dense_intermediate)

    # Shared-expert width, FOLDED INTO the always-on dense path. Two config encodings:
    #   - a SIZE: shared_expert_intermediate_size (qwen2_moe, qwen3_next) |
    #     shared_intermediate_size (granitemoehybrid)
    #   - a COUNT: n_shared_experts (deepseek) * moe_intermediate
    shared_width = (tc.get("shared_expert_intermediate_size")
                    or tc.get("shared_intermediate_size")
                    or (tc.get("n_shared_experts", 0) or 0) * moe_intermediate)

    # --- MLA detection: low-rank q/kv with a compressed latent KV cache. Presence of
    # kv_lora_rank is the signal.
    mla = None
    if tc.get("kv_lora_rank") is not None:
        mla = MLAParams(
            q_lora_rank=tc["q_lora_rank"],
            kv_lora_rank=tc["kv_lora_rank"],
            qk_nope_head_dim=tc["qk_nope_head_dim"],
            qk_rope_head_dim=tc["qk_rope_head_dim"],
            v_head_dim=tc["v_head_dim"])

    n_layers = tc["num_hidden_layers"]
    head_dim = tc.get("head_dim") or (h // n_q)
    n_kv = tc.get("num_key_value_heads", n_q)

    layer_types = tc.get("layer_types")
    custom_kv_fields = tuple(
        key
        for key in (
            "index_topk",
            "index_head_dim",
            "index_n_heads",
            "num_index_heads",
            "indexer_type_pattern",
            "compress_ratios",
        )
        if tc.get(key) is not None
    )
    custom_kv_cache_spec_reason = (
        "model config contains framework-owned sparse/indexed cache fields: "
        + ", ".join(custom_kv_fields)
        if custom_kv_fields
        else None
    )

    # FFN fields for the regimes where every layer has the SAME FFN (uniform):
    #   - pure dense (no routed experts);
    #   - routed MoE replacing the standalone dense MLP (Mixtral/OLMoE/GPT-OSS); or
    #   - routed MoE in parallel with a standalone dense MLP (enable_moe_block, Gemma 4).
    # Shared experts are always folded into the always-on dense width.
    def _uniform_ffn():
        standalone_dense = (
            dense_intermediate
            if not has_routed or moe_block_cfg
            else 0
        )
        d = dict(dense_intermediate=standalone_dense + shared_width)
        if has_routed:
            d.update(moe_intermediate=moe_intermediate, mlp_num_experts=num_experts,
                     mlp_experts_per_tok=experts_per_tok)
        return d

    if has_routed and n_routed is not None and not moe_block_cfg:
        # MoE REPLACES the standalone dense MLP after first_k_dense_replace layers
        # (deepseek). Dense layers: pure dense. MoE layers: routed experts + the shared
        # expert as the always-on dense width (NO standalone dense -> just shared_width).
        # This convention does not co-occur with layer_types in any known model.
        if layer_types:
            raise NotImplementedError(
                "arch_from_hf: n_routed_experts + layer_types (split-FFN x mixed-attention) "
                "is not modeled; no known model needs it.")
        n_dense = tc.get("first_k_dense_replace", 0)
        n_moe = n_layers - n_dense
        groups = []
        layer_group_indices = []
        if n_dense:
            groups.append(AttnGroup(
                count=n_dense, n_q_heads=n_q, n_kv_heads=n_kv, head_dim=head_dim,
                kv_seq_cap=None, mla=mla, dense_intermediate=dense_intermediate))
            layer_group_indices.extend([len(groups) - 1] * n_dense)
        groups.append(AttnGroup(
            count=n_moe, n_q_heads=n_q, n_kv_heads=n_kv, head_dim=head_dim,
            kv_seq_cap=None, mla=mla,
            dense_intermediate=shared_width,  # always-on = the shared expert(s) only
            moe_intermediate=moe_intermediate, mlp_num_experts=num_experts,
            mlp_experts_per_tok=experts_per_tok))
        layer_group_indices.extend([len(groups) - 1] * n_moe)
    elif layer_types and any("sliding" in t for t in layer_types):
        # GENUINELY mixed sliding/global attention (gemma). An all-`full_attention`
        # layer_types (e.g. qwen2_moe) is not mixed -- it falls through to the uniform
        # branch below. FFN (A or C) is uniform and attaches to both groups.
        ffn = _uniform_ffn()
        n_sliding = sum(1 for t in layer_types if "sliding" in t)
        n_full = sum(1 for t in layer_types if "full" in t)
        groups = []
        kind_to_group = {}
        if n_sliding:
            groups.append(AttnGroup(
                count=n_sliding, n_q_heads=n_q,
                n_kv_heads=n_kv, head_dim=head_dim,
                kv_seq_cap=tc.get("sliding_window"), **ffn))
            kind_to_group["sliding"] = len(groups) - 1
        if n_full:
            groups.append(AttnGroup(
                count=n_full, n_q_heads=n_q,
                n_kv_heads=tc.get("num_global_key_value_heads", n_kv),
                head_dim=tc.get("global_head_dim", head_dim),
                kv_seq_cap=None, **ffn))
            kind_to_group["full"] = len(groups) - 1
        layer_group_indices = [
            kind_to_group["sliding" if "sliding" in layer_type else "full"]
            for layer_type in layer_types
        ]
    else:
        # uniform attention; FFN (A or C) uniform.
        groups = [AttnGroup(
            count=n_layers, n_q_heads=n_q,
            n_kv_heads=n_kv, head_dim=head_dim,
            kv_seq_cap=tc.get("sliding_window"), mla=mla, **_uniform_ffn())]
        layer_group_indices = [0] * n_layers

    return Arch(
        hidden_size=h, intermediate_size=dense_intermediate, vocab_size=tc["vocab_size"],
        num_experts=num_experts, experts_per_tok=experts_per_tok,
        dtype_bytes=dtype_bytes, attn_groups=groups,
        tie_embeddings=bool(tc.get("tie_word_embeddings", hf.get("tie_word_embeddings", False))),
        max_context=tc.get("max_position_embeddings"),
        attention_k_eq_v=bool(tc.get("attention_k_eq_v", False)),
        layer_group_indices=layer_group_indices,
        custom_kv_cache_spec_reason=custom_kv_cache_spec_reason)


def _validate_memory_budget_fields(hw: HW, source: str) -> None:
    """Validate framework memory fields after file and run-spec overrides."""
    if not 0 <= hw.reserved_hbm_bytes_per_core < hw.hbm_capacity_bytes_per_core:
        raise ValueError(
            f"{source}: reserved_hbm_bytes_per_core must be non-negative "
            "and smaller than logical-core HBM"
        )
    if not (
        0
        <= hw.minimum_kv_budget_bytes_per_core
        < hw.hbm_capacity_bytes_per_core
    ):
        raise ValueError(
            f"{source}: minimum_kv_budget_bytes_per_core must be "
            "non-negative and smaller than logical-core HBM"
        )
    if not 0 < hw.gpu_memory_utilization <= 1:
        raise ValueError(f"{source}: gpu_memory_utilization must be in (0, 1]")
    if not 0 < hw.kv_gmu_budget_cap_fraction <= 1:
        raise ValueError(f"{source}: kv_gmu_budget_cap_fraction must be in (0, 1]")
    if (
        hw.memory_budget_policy == VLLM_NEURON_MEMORY_POLICY
        and (
            hw.hbm_capacity_bytes_per_core * hw.gpu_memory_utilization
            * hw.kv_gmu_budget_cap_fraction
            < hw.minimum_kv_budget_bytes_per_core
        )
    ):
        raise ValueError(
            f"{source}: HBM * gpu_memory_utilization * kv_gmu_budget_cap_fraction is below "
            "minimum_kv_budget_bytes_per_core, so no configuration can be admitted"
        )
    if (
        hw.memory_budget_policy == VLLM_NEURON_FIXED_HEADROOM_MEMORY_POLICY
        and (
            hw.reserved_hbm_bytes_per_core
            + hw.minimum_kv_budget_bytes_per_core
            >= hw.hbm_capacity_bytes_per_core
        )
    ):
        raise ValueError(
            f"{source}: reserved_hbm_bytes_per_core + "
            "minimum_kv_budget_bytes_per_core must be smaller than "
            "logical-core HBM"
        )


# Chip-geometry keys replaced by the one hardware-file key ``neuroncores_per_chip``; both loaders refuse them.
_RETIRED_CHIP_GEOMETRY_KEYS = ("devices_per_node", "physical_cores_per_device")


def _load_warning(hw, message: str) -> None:
    """Record a loader warning on ``hw`` (the summaries report it) and emit it."""
    if hw is not None and hasattr(hw, "load_warnings"):
        hw.load_warnings.append(message)
    warnings.warn(message, stacklevel=3)


def _check_chip_geometry(hw, source: str) -> None:
    """Runtime constraints place rank groups on chips. Without ``neuroncores_per_chip`` and ``lnc``
    no group can be checked, so the constraints apply to nothing and every group is taken as
    routable: a warning, never a refusal (a runnable configuration is never excluded for it)."""
    if getattr(hw, "runtime_constraints", None) is not None and not (
            getattr(hw, "neuroncores_per_chip", None) and getattr(hw, "lnc", None)):
        _load_warning(hw, f"{source}: runtime_constraints need the hardware file's neuroncores_per_chip and lnc to "
                          "place rank groups on chips; without them no group is checked and every group is "
                          "taken as routable")


def load_runtime_constraints(source, base_dir: str = None) -> dict:
    """Load and validate runtime collective-routing constraints.

    ``source`` is a JSON object or a path (resolved against ``base_dir``) to one. Required key:
    ``refused_rank_group_strides_by_lnc`` (LNC degree -> list of refused constant rank strides).
    Keys starting with ``_`` are documentation. The ranks per chip come from the hardware file's
    ``neuroncores_per_chip``; a constraints file that still carries ``physical_cores_per_device``
    or ``devices_per_node`` is refused with a message naming it.
    """
    path = None
    if isinstance(source, str):
        path = source if base_dir is None else os.path.join(base_dir, source)
        with open(path) as f:
            source = json.load(f)
    if not isinstance(source, dict):
        raise ValueError("runtime_constraints must be a relative JSON path or object")
    where = path or "runtime_constraints"
    for removed in _RETIRED_CHIP_GEOMETRY_KEYS:
        if removed in source:
            raise ValueError(
                f"{where}: {removed!r} is not a runtime-constraints key: the chip geometry is the hardware "
                "file's one key, 'neuroncores_per_chip' (a chip holds neuroncores_per_chip / lnc ranks), and "
                "this file holds only refused_rank_group_strides_by_lnc")
    refused = source.get("refused_rank_group_strides_by_lnc")
    if not isinstance(refused, dict) or not refused:
        raise ValueError(
            f"{where}: refused_rank_group_strides_by_lnc must map LNC degree -> strides")
    normalized = {}
    for lnc, strides in refused.items():
        if not isinstance(strides, (list, tuple)) or not all(
                isinstance(v, int) and not isinstance(v, bool) and v >= 1 for v in strides):
            raise ValueError(f"{where}: strides for LNC {lnc!r} must be positive ints")
        normalized[str(int(lnc))] = sorted(set(int(v) for v in strides))
    out = {k: v for k, v in source.items() if not k.startswith("_")}
    out["refused_rank_group_strides_by_lnc"] = normalized
    # Keep the original file path when a loaded object is validated a second time (the
    # run-spec path is resolved by load_runspec and re-applied by apply_runspec_knobs).
    out["source"] = source.get("source") or (os.path.abspath(path) if path else "inline")
    return out


def load_hardware(json_path: str) -> HW:
    """Load one target/LNC-specific hardware-constants file. Raises on TODOs.

    A file names at most ONE measured collectives file (``collective_calibration``): one file per
    platform and LNC (``trn2_collectives_lnc2.json``, ``trn3_collectives_lnc1.json``,
    ``trn3_collectives_lnc2.json``) in the format of references/collectives-data.md, every record
    with its own source; the loader checks each record's placement and fit against this node. The
    earlier second pointer (``collective_placement_calibration``) and the ``extends`` overlay are
    refused with a message naming the replacement. The chip geometry is one key,
    ``neuroncores_per_chip``: a chip holds ``neuroncores_per_chip / lnc`` ranks, and the retired
    ``devices_per_node`` and ``physical_cores_per_device`` are refused with a message naming it.
    """
    with open(json_path) as f:
        raw = json.load(f)
    base_dir = os.path.dirname(os.path.abspath(json_path))
    for removed in ("extends", "collective_placement_calibration"):
        if removed in raw:
            raise ValueError(
                f"{json_path}: {removed!r} is not a hardware-file key: a constants file names one "
                "collectives file per platform and LNC through 'collective_calibration' (the planner's "
                "measurements are appended to that file, each record with its source)")
    for removed in _RETIRED_CHIP_GEOMETRY_KEYS:
        if removed in raw:
            raise ValueError(
                f"{json_path}: {removed!r} is not a hardware-file key: the chip geometry is one key, "
                "'neuroncores_per_chip' (NeuronCores per chip; a chip holds neuroncores_per_chip / lnc ranks)")
    todos = [k for k, v in raw.items()
             if not k.startswith("_") and isinstance(v, str) and v.startswith("TODO")]
    if todos:
        raise ValueError(f"{json_path} still has unfilled placeholders: {todos}")
    calibration = raw.pop("collective_calibration", None)
    runtime_constraints = raw.pop("runtime_constraints", None)
    # Older hardware files sometimes carried only ``usable_fraction``. Preserve
    # their explicit legacy intent; new files default to the vLLM-Neuron gmu + KV-cap
    # contract (memory_budget_policy may also name the fixed-headroom contract).
    if (
        "usable_fraction" in raw
        and "memory_budget_policy" not in raw
        and "reserved_hbm_bytes_per_core" not in raw
    ):
        raw["memory_budget_policy"] = (
            LEGACY_USABLE_FRACTION_MEMORY_POLICY
        )
        raw["reserved_hbm_bytes_per_core"] = 0.0
    # A hardware file that states a fixed headroom (and no policy) means the fixed-headroom
    # contract it was written for, not the default gmu + KV-cap contract.
    if (
        "reserved_hbm_bytes_per_core" in raw
        and "memory_budget_policy" not in raw
    ):
        raw["memory_budget_policy"] = VLLM_NEURON_FIXED_HEADROOM_MEMORY_POLICY
    hw = HW(**{k: v for k, v in raw.items() if not k.startswith("_")})
    if hw.memory_budget_policy not in MEMORY_BUDGET_POLICIES:
        raise ValueError(
            f"{json_path}: unknown memory_budget_policy "
            f"{hw.memory_budget_policy!r}"
        )
    _validate_memory_budget_fields(hw, json_path)
    if hw.neuroncores_per_chip is not None and (
            not isinstance(hw.neuroncores_per_chip, int) or isinstance(hw.neuroncores_per_chip, bool)
            or hw.neuroncores_per_chip < 1):
        raise ValueError(f"{json_path}: neuroncores_per_chip must be a positive int")
    if runtime_constraints is not None:
        hw.runtime_constraints = load_runtime_constraints(runtime_constraints, base_dir)
        _check_chip_geometry(hw, json_path)

    ranks_per_node = int(hw.cores_per_node) if hw.cores_per_node else None
    ranks_per_chip = None
    if hw.neuroncores_per_chip and hw.lnc:
        ranks_per_chip = max(int(hw.neuroncores_per_chip) // int(hw.lnc), 1)

    def same_lnc(table):
        if isinstance(table, dict) and hw.lnc and "lnc" in table and table["lnc"] != hw.lnc:
            _load_warning(hw, f"{json_path}: collective_calibration holds LNC{table.get('lnc')} measurements but this "
                              f"hardware file is LNC{hw.lnc}; the table is not used and every collective is priced "
                              "analytically (point it at the collectives file of the same LNC)")
            return None
        return table

    def resolve_calibration(value, key):
        if isinstance(value, str):
            path = os.path.join(base_dir, value)
            with open(path) as handle:
                table = same_lnc(json.load(handle))
            if table is None:
                return None
            table = _validate_collectives_table(table, path, path, ranks_per_node, ranks_per_chip)
        elif isinstance(value, dict):
            table = same_lnc(value)
            if table is None:
                return None
            table = _validate_collectives_table(table, f"{json_path}: {key}", json_path, ranks_per_node,
                                                ranks_per_chip)
        else:
            table = None
        if table is not None:
            hw.load_warnings.extend(table.get("_warnings", []))
            return table
        if value is not None:
            raise ValueError(f"{json_path}: {key} must be a relative JSON path or object")
        return value

    hw.collective_calibration = resolve_calibration(calibration, "collective_calibration")
    return hw


def apply_runspec_knobs(arch, hw, raw: dict, base_dir: Optional[str] = None):
    """Apply every run-spec SERVING knob to a freshly parsed ``(arch, hw)`` pair.

    Split out of :func:`load_runspec` so that ANY caller which parses a run-spec itself
    (e.g. the hardware-entitlement skill's ``_planner.load_runspec``, which needs a
    different return shape) applies the identical knobs. Two parsers that each pick up
    their own subset silently produce different floors from the SAME run-spec, which
    defeats the point of cross-checking one against the other.

    ``base_dir`` is the run-spec's directory: every caller passes it, because a path in the
    run-spec (``runtime_constraints``) is relative to the run-spec, never to the working
    directory; a path with no ``base_dir`` is refused.

    Mutates ``arch`` and ``hw`` in place, stamps ``raw["_precision"]`` for reporting, and
    returns ``(arch, hw)`` for convenience. Order matters: the precision block reads
    ``arch.w_elem_bytes`` after ``weight_dtype_bytes`` is set, and must capture the
    tensor-engine peak BEFORE scaling it.
    """
    if "max_local_batch_size" in raw:
        raise ValueError(
            "run-spec 'max_local_batch_size' is not a vLLM setting; "
            "use 'max_num_seqs'"
        )
    # KV-cache dtype is a serving choice, not a model-config fact, so it lives in the
    # run-spec (kept off the pristine HF config). Optional; absent => model dtype.
    if raw.get("kv_dtype_bytes") is not None:
        arch.kv_dtype_bytes = raw["kv_dtype_bytes"]
    arch.selective_attention_dcp = bool(
        raw.get("selective_attention_dcp", False))
    # HBM decomposition contract. The default charges one graph-cut read/write per
    # collective-delimited component. ``per_operator`` explicitly replaces that traffic
    # with every operator interface for eager/decomposed experiments.
    activation_policy = str(raw.get("activation_io_policy", "component_boundary"))
    valid_activation_policies = ("component_boundary", "per_operator")
    if activation_policy not in valid_activation_policies:
        raise ValueError(
            "run-spec 'activation_io_policy' must be one of %r, got %r"
            % (valid_activation_policies, activation_policy))
    arch.activation_io_policy = activation_policy
    component_collective_policy = str(raw.get(
        "component_collective_policy",
        "vllm_neuron_layout_preserving",
    ))
    valid_component_collective_policies = (
        "vllm_neuron_layout_preserving",
        "ideal_single_all_reduce",
    )
    if component_collective_policy not in valid_component_collective_policies:
        raise ValueError(
            "run-spec 'component_collective_policy' must be one of %r, got %r"
            % (
                valid_component_collective_policies,
                component_collective_policy,
            )
        )
    arch.component_collective_policy = component_collective_policy
    kv_head_sharding = str(raw.get("kv_head_sharding", "even"))
    if kv_head_sharding not in ("even", "padded"):
        raise ValueError(
            "run-spec 'kv_head_sharding' must be 'even' or 'padded', got %r" % kv_head_sharding)
    arch.kv_head_sharding = kv_head_sharding
    # Memory admission mirrors vLLM Neuron's determine_available_memory by default:
    #   KV budget = min(HBM*gmu - params/buffers, HBM*gmu*kv_gmu_budget_cap_fraction).
    # ``reserved_hbm_gib`` selects the older fixed-headroom contract instead, and
    # ``usable_hbm_fraction`` the legacy/sensitivity mode. Neither combines with the gmu/cap
    # fields, because that would reserve memory twice.
    gmu_keys = [k for k in ("gpu_memory_utilization", "kv_gmu_budget_cap_fraction")
                if raw.get(k) is not None]
    chosen = [k for k in ("usable_hbm_fraction", "reserved_hbm_gib") if raw.get(k) is not None]
    if len(chosen) > 1 or (chosen and gmu_keys):
        raise ValueError(
            "set at most one memory policy: gpu_memory_utilization/kv_gmu_budget_cap_fraction "
            "(vLLM Neuron default), reserved_hbm_gib (fixed headroom), or usable_hbm_fraction "
            f"(legacy); got {sorted(chosen + gmu_keys)}")
    if (
        raw.get("usable_hbm_fraction") is not None
        and raw.get("minimum_kv_budget_gib") is not None
    ):
        raise ValueError(
            "'minimum_kv_budget_gib' is not used with "
            "'usable_hbm_fraction'"
        )
    if raw.get("usable_hbm_fraction") is not None:
        hw.memory_budget_policy = LEGACY_USABLE_FRACTION_MEMORY_POLICY
        hw.usable_fraction = float(raw["usable_hbm_fraction"])
        if not 0 < hw.usable_fraction <= 1:
            raise ValueError(
                "run-spec 'usable_hbm_fraction' must be in (0, 1]")
    if raw.get("reserved_hbm_gib") is not None:
        reserve = float(raw["reserved_hbm_gib"]) * 1024**3
        if reserve < 0 or reserve >= hw.hbm_capacity_bytes_per_core:
            raise ValueError(
                "run-spec 'reserved_hbm_gib' must be non-negative and smaller "
                "than per-rank HBM capacity")
        hw.memory_budget_policy = VLLM_NEURON_FIXED_HEADROOM_MEMORY_POLICY
        hw.reserved_hbm_bytes_per_core = reserve
    if gmu_keys:
        hw.memory_budget_policy = VLLM_NEURON_MEMORY_POLICY
        if raw.get("gpu_memory_utilization") is not None:
            hw.gpu_memory_utilization = float(raw["gpu_memory_utilization"])
        if raw.get("kv_gmu_budget_cap_fraction") is not None:
            hw.kv_gmu_budget_cap_fraction = float(raw["kv_gmu_budget_cap_fraction"])
    if raw.get("minimum_kv_budget_gib") is not None:
        if hw.memory_budget_policy == LEGACY_USABLE_FRACTION_MEMORY_POLICY:
            raise ValueError(
                "run-spec 'minimum_kv_budget_gib' requires a vLLM-Neuron "
                "memory policy; it is not used with the legacy usable-fraction policy"
            )
        minimum = float(raw["minimum_kv_budget_gib"]) * 1024**3
        if minimum < 0 or minimum >= hw.hbm_capacity_bytes_per_core:
            raise ValueError(
                "run-spec 'minimum_kv_budget_gib' must be non-negative and "
                "smaller than per-rank HBM capacity")
        hw.minimum_kv_budget_bytes_per_core = minimum
    _validate_memory_budget_fields(hw, "run-spec memory budget")
    if (
        raw.get("model_buffer_bytes_per_rank") is not None
        and raw.get("model_buffer_gib_per_rank") is not None
    ):
        raise ValueError(
            "set only one of 'model_buffer_bytes_per_rank' or "
            "'model_buffer_gib_per_rank'")
    if raw.get("model_buffer_bytes_per_rank") is not None:
        model_buffer_bytes = float(raw["model_buffer_bytes_per_rank"])
    else:
        model_buffer_bytes = (
            float(raw.get("model_buffer_gib_per_rank", 0.0)) * 1024**3
        )
    if model_buffer_bytes < 0:
        raise ValueError("model buffer bytes per rank must be non-negative")
    # vLLM Neuron's _get_byte_used_from_model() counts both parameters and buffers.
    # The analytic model owns parameters; this explicit assumption covers buffers that
    # cannot be inferred from the checkpoint/HF configuration.
    raw["_model_buffer_bytes_per_rank"] = model_buffer_bytes
    # Runtime collective-routing constraints (refused cross-device rank-group strides). The
    # run-spec value wins over the hardware JSON's. A path is relative to the run-spec, so it is
    # resolved against base_dir here, for both run-spec parsers alike.
    constraints = raw.get("runtime_constraints")
    if constraints is not None:
        if isinstance(constraints, str) and base_dir is None:
            raise ValueError("runtime_constraints is a path relative to the run-spec: pass the "
                             "run-spec directory as base_dir")
        hw.runtime_constraints = load_runtime_constraints(constraints, base_dir)
        _check_chip_geometry(hw, "run-spec")
    # --- Serving knob: WEIGHT / COMPUTE PRECISION -------------------------------------
    # `weight_dtype_bytes` sets the served weight element size (1 = FP8, 2 = BF16). It
    # changes the weight-HBM term, which is what binds decode.
    # `compute_precision: "fp8"` additionally scales the tensor-engine peak by
    # `fp8_te_peak_multiplier` (default 2.0), which is what binds PREFILL. Modeling only
    # the byte halving and not the FLOP speedup understates an FP8 prefill by ~2x, so the
    # two are set together here rather than by a caller-side fudge factor.
    if raw.get("weight_dtype_bytes") is not None:
        arch.weight_dtype_bytes = float(raw["weight_dtype_bytes"])
    if raw.get("lm_head_dtype_bytes") is not None:
        lm_head_bytes = float(raw["lm_head_dtype_bytes"])
        if arch.tie_embeddings and lm_head_bytes != arch.w_elem_bytes:
            raise ValueError(
                "run-spec 'lm_head_dtype_bytes' cannot differ from weight_dtype_bytes for "
                "a tied embedding/lm_head table")
        arch.lm_head_dtype_bytes = lm_head_bytes
    # routed experts at their own precision; a model without them refuses a differing value
    if raw.get("expert_weight_dtype_bytes") is not None:
        expert_bytes = float(raw["expert_weight_dtype_bytes"])
        if not expert_bytes > 0:
            raise ValueError(
                f"run-spec 'expert_weight_dtype_bytes' must be > 0, got {raw['expert_weight_dtype_bytes']!r}")
        if not any(g.num_experts(arch) > 0 for g in arch.attn_groups) and expert_bytes != arch.w_elem_bytes:
            raise ValueError(
                "run-spec 'expert_weight_dtype_bytes' applies to routed experts and this model has none; "
                "set weight_dtype_bytes for the dense weights instead")
        arch.expert_weight_dtype_bytes = expert_bytes
    # --- Serving knob: ACHIEVED FRACTIONS (derates) -----------------------------------
    # `mbu` / `mbu_kv` scale the HBM bandwidth the weight+activation and the KV-cache bytes see
    # (planner.cost.load_seconds, the one place the HBM bound is formed); `mfu` scales the
    # tensor-engine peak ONCE below, next to the fp8 multiplier, so step times, roofline figures
    # and the entitlement table agree. 1.0 (the default) is the bound; anything below labels the
    # result an estimate in the precision block.
    derates = {}
    for key in ("mbu", "mbu_kv", "mfu"):
        value = raw.get(key)
        if value is None:
            value = 1.0
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1:
            raise ValueError(f"run-spec {key!r} must be a number in (0, 1] (1 = the hardware bound), got {value!r}")
        derates[key] = float(value)
    hw.hbm_utilization, hw.kv_hbm_utilization = derates["mbu"], derates["mbu_kv"]
    prec = str(raw.get("compute_precision", "bf16")).lower()
    if prec not in ("bf16", "fp8"):
        raise ValueError(f"run-spec 'compute_precision' must be 'bf16' or 'fp8', got {prec!r}")
    mult = float(raw.get("fp8_te_peak_multiplier", 2.0)) if prec == "fp8" else 1.0
    raw["_precision"] = {"compute_precision": prec, "te_peak_multiplier": mult,
                         "te_peak_flops_bf16": hw.te_peak_flops,
                         "weight_dtype_bytes": arch.w_elem_bytes,
                         "lm_head_dtype_bytes": arch.lm_head_elem_bytes,
                         "expert_weight_dtype_bytes": arch.expert_elem_bytes}
    if any(v < 1.0 for v in derates.values()):
        raw["_precision"].update(derates, estimate=True)
    # Scale the peak ONCE here (the fp8 multiplier and the mfu derate) so every downstream consumer
    # (cost.Triple.times, step_time, roofline_flops, the figures, the entitlement table) sees a
    # consistent effective peak with no signature churn.
    hw.te_peak_flops = hw.te_peak_flops * mult * derates["mfu"]
    return arch, hw


def load_runspec(json_path: str):
    """Load a run-spec JSON: an HF config path, a hardware path, and the cell list.

    Returns (Arch, HW, configs, raw). Keeps the HF model config pristine (you drop
    in the real config.json unmodified) and separates the trn2 constants + the
    parallelism cells we want to plot.
    """
    with open(json_path, "rb") as f:
        spec_bytes = f.read()
    raw = json.loads(spec_bytes)
    base = os.path.dirname(os.path.abspath(json_path))
    # os.path.join so an hf_config given as a bare filename (the co-located agent_artifacts/tmp
    # case) OR as an absolute path both resolve; a hand-rolled f"{base}/{...}" mangles an absolute
    # path into base + "/" + abs. The entitlement skill's own loader already does this -- keeping
    # the two identical is what lets one run-spec drive both.
    with open(os.path.join(base, raw["hf_config"]), "rb") as f:
        hf_bytes = f.read()
    hf = json.loads(hf_bytes)
    # the exact bytes this run read, so two results can be checked for identical inputs
    raw["_inputs"] = {"run_spec_sha256": hashlib.sha256(spec_bytes).hexdigest(),
                      "hf_config_sha256": hashlib.sha256(hf_bytes).hexdigest()}
    arch = arch_from_hf(hf)
    hw = load_hardware(os.path.join(base, raw["hardware"]))
    # Every serving knob lives in apply_runspec_knobs so the hardware-entitlement skill's
    # own run-spec loader can apply the identical set (see that function's docstring).
    apply_runspec_knobs(arch, hw, raw, base)
    return arch, hw, raw["configs"], raw
