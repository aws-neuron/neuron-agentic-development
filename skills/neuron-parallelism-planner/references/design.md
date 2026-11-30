# Parallelism-planner engine — design (`scripts/planner/`)

The chain, one concern per step:

- **§1 Aggregation** — raw per-model quantities (weights / FLOPs / KV), as fixed by shapes and
  dtypes. Knows **nothing** about TP/PP/CP/DP/EP — no divisors, no `world`, no `min(TP, n_kv)`.
- **§2 Sharding** — how each aggregate divides across devices: one divisor per `(class, type)`
  key. The only layer that knows the parallelism axes.
- **§3 Cost** — combine aggregate ÷ divisor with the operating point (`S`, `bs`, regime) into
  per-device totals, then a per-component roofline step time.
- **§4 Sweeping and selection** — sweep the config space to a per-bucket landscape, then
  select a recommended config under a serving objective.

The **Implementation** section (after §4) maps these steps onto the `scripts/planner/`
modules.

---

## Section 1 — Aggregations

The aggregation layer answers one question per quantity: *how much of it does the model
have, before any device split?* It emits **structured, segmented totals** rather than
scalars, so the sharding layer can later attach a divisor to each piece without the
aggregation layer having to know what a divisor is.

The unit of every aggregate is a **segment**. At minimum a segment is `(multiplicity,
unit)`; some classes carry extra *intrinsic* fields (KV's sequence cap, a FLOP term's
context flag), defined per subsection:

```
multiplicity : how many identical copies exist in the model (a layer count, or 1)
unit         : the per-copy quantity (params for weights; bytes/token for KV;
               FLOPs/token for compute)
```

A quantity is a list of segments, grouped by **class**, and each class is segmented along
**one** type-axis natural to it. The aggregation layer never multiplies a segment by a
divisor; it exposes `(multiplicity, unit, …)` and the segment's **key** (class + type
label), which is the handle the sharding layer uses.

**Scope of Section 1 (applies to every subsection below).** The aggregation layer owns only
the segment structure and its per-copy/per-token units. It is out of scope here to describe:
divisors, the `min(TP, n_kv)` replication ceiling, CP token-sharding, `world`, or the
prefill/decode regime — all of which are Section 2 (sharding). Evaluation-time inputs (`S`,
`bs`, regime → `n_tok`) are applied to these aggregates *after* Section 1, not baked into
the units. Norm (RMSNorm) params and biases are omitted throughout (negligible; not a class).

Two type-axes exist, and they are **independent partitions of the layer set** — not one
shared group index (see 1.1):

- **attention-type** — sliding vs global vs MLA (differ in `n_kv_heads`, `head_dim`,
  `kv_seq_cap`, MLA latent width).
- **ffn-type** — dense vs routed-MoE vs dense+MoE-parallel (differ in intermediate width,
  expert count).

### 1.1 — Weight class by layer type

Resident weight params decompose into **five classes**. Each class is a list of segments;
the segment's type label is drawn from the axis that class actually varies along (attention
classes vary along attention-type; FFN classes along ffn-type; `embed` is a singleton).

| class            | type-axis        | unit (per-copy params)                          |
|------------------|------------------|-------------------------------------------------|
| `attn_qo`        | attention-type   | `q_proj + o_proj` (or full MLA block)           |
| `attn_kv`        | attention-type   | `k_proj + v_proj` (0 for MLA; `k_eq_v` drops v) |
| `dense_mlp`      | ffn-type         | `3 · hidden · dense_intermediate` (SwiGLU; incl. folded shared experts) |
| `routed_experts` | ffn-type         | `3 · hidden · moe_intermediate · num_experts`   |
| `router`         | ffn-type         | `hidden · num_experts` (the MoE gate)           |
| `embed`          | — (singleton)    | `vocab · hidden` (×2 if untied)                 |

Per-class total = `Σ_segment multiplicity · unit`. Model total = `Σ_class` of those.

**Why two independent type-axes and not one group index.** Attention structure and FFN
structure vary along **different** partitions of the layer set, so a single shared index
cannot represent both without distortion:

- **gemma** varies attention (50 sliding + 10 global) but has a **uniform** FFN. A shared
  index would duplicate the FFN: `dense_mlp = [(50, dense), (10, dense)]` — split along an
  axis the FFN does not vary on. The correct aggregate is `[(60, dense)]`.
- **deepseek** (`first_k_dense_replace`) varies FFN but has **uniform** attention. A shared
  index would over-segment attention instead.
- A model that varies **both** (mixed attention *and* a split FFN) is a product of two
  partitions that one index cannot express at all.

Independent axes handle all three: each class segments along its own partition, gemma's FFN
collapses to one segment, and the mixed case falls out for free (two independent lists, no
product enumeration).

**Where the multiplicities come from.**

- **Attention classes** — the per-attention-type layer counts (`n_sliding`, `n_global`, …),
  read from `layer_types`.
- **FFN classes** — the per-ffn-type layer counts, on the FFN's **own** count axis,
  independent of the attention partition. A uniform-FFN model is a single segment spanning
  all layers.
- **`embed`** — always one segment, multiplicity 1.

**Corrections belong in the unit.** Two model-specific weight adjustments are properties of
the *aggregate*, so they are folded into the relevant class's `unit`, not applied as a
separate step:

- **tied embed / lm_head table** — folded into `embed` (counted once when tied, twice when
  untied). lm_head is not a sixth class; it is the same `vocab · hidden` table the embedding
  owns under tying. The resident unit keeps both tables of an untied model, but a step reads
  only the lm_head table plus one embedding row per input token (`per_type_totals`,
  `embed_read_bytes`).
- **phantom global v_proj (`attention_k_eq_v`)** — on global layers V aliases K, so there is
  no `v_proj`; the `attn_kv` unit for the global attention-type segment omits it. This is a
  unit definition charged to `attn_kv`, the class it belongs to.

### 1.2 — KV cache by layer type

KV is a **single class, segmented along the attention-type axis only** — it is purely an
attention-side quantity (no FFN axis, no embed, no Q/O split). It reuses the **same
attention-type partition** as the `attn_kv` weight class.

A KV segment carries more than a weight segment, because the cache scales with sequence
length and batch:

```
KVSegment = (multiplicity, unit_per_token, kv_seq_cap)
    multiplicity   : layer count of that attention-type       (= AttnGroup.count)
    unit_per_token : per-token-per-layer KV bytes
                     = 2 · n_kv_heads · head_dim · kv_elem_bytes   (GQA/MHA)
                     = kv_cache_dim · kv_elem_bytes                (MLA: one latent; no ×2, no n_kv)
    kv_seq_cap     : window (sliding) or None (full-context / global)
```

The per-token unit and the `kv_seq_cap` are all §1 owns; turning them into a cache total
(× tokens cached × batch) is the operating-point step in §3 (see `eff_ctx`).

Three properties to keep straight:

- **`S` and `bs` are evaluation-time inputs, not part of the unit.** The unit is per-token;
  `S`/`bs` are applied when a cell is evaluated.
- **`kv_seq_cap` rides on the segment.** It is intrinsic (the window is what makes a sliding
  segment stop growing with context), so — unlike `S`/`bs` — it travels with the segment.
- **`kv_elem_bytes` is a unit property.** fp8-KV with bf16 weights is common, so KV bytes
  use `kv_dtype_bytes` if set, else `dtype_bytes`, folded into `unit_per_token`.

**MLA changes the unit's formula, not the segmentation.** Same attention-type axis; the
segment computes `unit_per_token` from the latent width (`kv_cache_dim`) instead of
`2 · n_kv · head_dim`. The segment key stays `(attn_kv, attention-type)`.

### 1.3 — FLOPs by class

FLOPs are **not** an independent aggregation the way weights and KV are. Each FLOP component
is produced by a specific weight class (the projection matmuls) or borrows one (the
weightless attention-score term), so FLOPs decompose along the **same classes and the same
two type-axes** as weights. This lets one per-class structure carry weights and FLOPs
together, rather than FLOPs inventing a separate partition.

All units below are **per token, per layer** (factor 2 = one multiply-add). A FLOP segment
mirrors a weight segment plus a per-token unit and a context flag:

```
FlopSegment = (multiplicity, unit_per_token, class_key, ctx_scaled)
    multiplicity   : layer count of that type   (= the producing weight class's multiplicity)
    unit_per_token : per-token-per-layer FLOPs
    class_key      : which class this compute belongs to (groups it with the matching weights)
    ctx_scaled     : True  -> scales with eff_ctx (see §3)   [attention scores]
                     False -> per-token flat                 [projections, FFN]
```

**Per-class FLOP terms:**

| class_key             | component                | unit_per_token                                    | ctx_scaled |
|-----------------------|--------------------------|---------------------------------------------------|-----------|
| `attn_qo`             | Q proj + O proj          | `2 · attn_qo_params` = `4·hidden·n_q·head_dim`     | no |
| `attn_qo` (borrowed)  | attention scores QK^T+PV | `4 · n_q · head_dim` (per cached token)           | **yes** |
| `attn_kv`             | K proj + V proj          | `2 · attn_kv_params` = `4·hidden·n_kv·head_dim`    | no |
| `dense_mlp`           | gate + up + down         | `6 · hidden · dense_intermediate`                 | no |
| `routed_experts`      | k active experts         | `6 · hidden · moe_intermediate · experts_per_tok` | no |
| `router`              | every token, all experts | `2 · hidden · num_experts`                        | no |
| `embed` (lm_head)     | logit projection         | `2 · vocab · hidden` (over sampled positions)     | no |

Turning these per-token units into a FLOP total (× tokens, and × `eff_ctx` for `ctx_scaled`
segments) is the operating-point step in §3.

**Salient points:**

- **Each projection FLOP is `2 × (its weight class's params)`.** Q/O, K/V, dense MLP, and
  routed experts each have a FLOP term that is exactly twice the resident params of the
  matching weight class — same shape, so they group under the same `class_key`. This is the
  property that lets weights and FLOPs share one segment structure.
- **Attention scores are the one weightless term.** No params, so no weight class of its
  own; it is a FLOP-only segment keyed to `attn_qo` (per-query-head work). It is the only
  projection-side term that scales with `eff_ctx`, so sliding segments stop growing —
  `ctx_scaled` is the FLOP analogue of KV's `kv_seq_cap`.
- **K/V-proj FLOPs use the real K/V params**, inheriting the `k_eq_v` v_proj drop once 1.1
  folds it into the `attn_kv` unit (see reconciliation).
- **`embed`/lm_head is a matmul like any other:** `2 · vocab · hidden` FLOPs, keyed to the
  `embed` class. It is computed over the **sampled positions** (~1 token/sequence in decode;
  the prompt in prefill if all positions are projected), so its token multiplier is the
  sampled-token count, not `n_tok`. No special-casing beyond that.
- **MLA:** Q/O collapses to the whole MLA block, the K/V-proj term is 0 (folded), and the
  score term uses `score_dim = qk_head_dim + v_head_dim` in place of `2·head_dim`.

**Validation.** The shape-exact meta-device FLOP counter validates Q/K/V/O projections,
dense/MoE FFN and router contractions, the **lm_head logit projection** over sampled
positions, and their parameter sizes. SDPA score/value FLOPs remain an analytic segment.
`validate_oracle.py` exposes the raw meta SDPA count separately: decode matches tightly,
while prefill is classified by the dense-versus-active pair difference.

---

## Section 2 — Sharding

The sharding layer takes the Section 1 segments and answers: *how is the workload divided
across ranks?* It emits a **divisor per `(class, type)` key**; per-device = aggregate /
divisor. This is the only layer that knows about TP/CP/DP/EP.

**Scope.**

In scope:
- **TP (SP folded in)** — SP is folded into TP (prefill-only, comm-neutral, activation-only,
  no separate divisor); the notation marks that it rides the TP group rather than being a
  distinct axis.
- **CP, DP, EP** divisors.
- **Regime** (prefill/decode) that modulates them.

Out of scope:
- **PP** — not implemented by vllm-neuron. *Working expectation (to validate when PP lands):*
  PP partitions layers into stages, so the per-layer TP/CP sharding logic stays **identical**
  on every stage; `world` scales by PP (`world = TP·PP·DP`) and per-device weight/KV/FLOP
  divide by PP (fewer layers/stage). Only the **throughput/latency** calc changes (latency
  ×PP, pipelined throughput + P2P comm). Assumes PP splits identical layer sequences;
  heterogeneous (mixed-attention) stage boundaries would need per-stage layer assignment.

**EP vs no-EP split.** The two cases are structurally different and are designed separately:

- **No EP** (dense models, or MoE without `--enable-expert-parallel`): DP is a *free outer
  loop* — replicas are fully independent (no cross-DP collectives), so per-device entitlement
  is DP-invariant and DP only multiplies throughput / collapses footprint. The live axes are
  **TP and CP**.
- **EP** (`--enable-expert-parallel`): DP is *not* free — MoE layers exchange tokens across
  DP via cross-DP collectives, so DP changes per-device expert sharding (`world = TP·DP`).
  This case is designed in a later subsection.

### 2.1 — No EP: DP outer loop, TP as world, CP inside TP

`world = TP` (one replica). DP replicates that replica to fill the server; EP off, PP=1.

**DP — free outer loop.** Each DP replica is an independent copy: identical weights, identical
per-device entitlement, no cross-replica traffic during inference. So DP is not a divisor on
any class — it is a throughput/footprint multiplier applied *after* the per-device cost is
known. The planner collapses it into the per-node-throughput metric
(`otps · cores_per_node / cores`).

**Worked layout — a 64-core node at DP=8, TP=8, CP=2.** `world = TP = 8` (one replica);
`DP=8` replicas fill the 64 cores (`DP · TP = 64`). CP=2 is carved *inside* each replica's
TP=8: the 8 ranks form `TP/CP = 4` DCP sets of `CP = 2` consecutive ranks. Each set shares
one replicated KV head and splits the sequence. CP adds no cores.

```
64-core node = 8 DP replicas × (TP=8 replica)

  DP0: [ r0  r1  r2  r3  r4  r5  r6  r7 ]   ← one TP=8 replica
  DP1: [ r8  r9  r10 r11 r12 r13 r14 r15]
  DP2: [ r16 ... ... ... ... ... ... r23]
  DP3: [ r24 ... ... ... ... ... ... r31]
  DP4: [ r32 ... ... ... ... ... ... r39]
  DP5: [ r40 ... ... ... ... ... ... r47]
  DP6: [ r48 ... ... ... ... ... ... r55]
  DP7: [ r56 ... ... ... ... ... ... r63]

  inside one TP=8 replica (e.g. DP0), CP=2 groups consecutive ranks:
    DCP sets: [ r0 r1 ] [ r2 r3 ] [ r4 r5 ] [ r6 r7 ]   ← cp_rank = tp_rank % CP
```

The 8 DP replicas are **identical and independent** — they scale throughput for free (no
cross-replica traffic, per-device cost unchanged). So from here we **focus on one replica**
(one TP=8 / CP=2 block) and design the TP/CP sharding within it; DP just multiplies the
result across the node.

#### 2.1.1 — DCP: full-TP weights, CP splits only the KV cache

DCP (decode context parallelism, vLLM Neuron `--decode-context-parallel-size`) **does not
re-shard the weights**: attention shards by *full TP*, and CP only splits the KV cache along
the sequence. DCP pairs
consecutive ranks into `TP/CP` replica sets of `CP` ranks each (`cp_rank = tp_rank % CP`);
ranks in a set hold the **same (replicated) KV head** and **own different token slices**.
vLLM Neuron requires `TP ≥ CP · n_kv`, `(n_q / n_kv) % CP == 0` and `TP % CP == 0`.

Worked example with **n_q = 8, n_kv = 2**, TP=8, CP=2 (full-TP query sharding → one Q head
per rank; GQA ratio 4, so Q0–Q3→KV0, Q4–Q7→KV1):

```
                       CP axis (sequence / KV-cache split)
                    ┌──────────────────┬──────────────────┐
                    │  cp_rank 0       │  cp_rank 1       │
                    │  even tokens     │  odd tokens      │
  ┌─────────────────┼──────────────────┼──────────────────┤
  │ replica set 0   │ r0               │ r1               │
  │  (KV0)          │  Q head: Q0      │  Q head: Q1      │  ← distinct Q heads (full-TP shard)
  │                 │  KV head: KV0    │  KV head: KV0    │  ← same KV head, split by tokens
  │                 │  KV$: KV0·evenT  │  KV$: KV0·oddT   │
  ├─────────────────┼──────────────────┼──────────────────┤
  │ replica set 1   │ r2               │ r3               │
  │  (KV0)          │  Q head: Q2      │  Q head: Q3      │
  │                 │  KV head: KV0    │  KV head: KV0    │  ← KV0 replicated again (this set)
  │                 │  KV$: KV0·evenT  │  KV$: KV0·oddT   │
  ├─────────────────┼──────────────────┼──────────────────┤
  │ replica set 2   │ r4               │ r5               │
  │  (KV1)          │  Q head: Q4      │  Q head: Q5      │
  │                 │  KV head: KV1    │  KV head: KV1    │
  │                 │  KV$: KV1·evenT  │  KV$: KV1·oddT   │
  ├─────────────────┼──────────────────┼──────────────────┤
  │ replica set 3   │ r6               │ r7               │
  │  (KV1)          │  Q head: Q6      │  Q head: Q7      │
  │                 │  KV head: KV1    │  KV head: KV1    │
  │                 │  KV$: KV1·evenT  │  KV$: KV1·oddT   │
  └─────────────────┴──────────────────┴──────────────────┘

  full TP (all 8 ranks)  →  shards Q/O over distinct heads (CP does NOT re-shard)
  CP axis (within a set) →  splits the sequence + KV cache; replicates the KV head
```

(Q is AllGathered across the CP set at attention time so each rank can attend over the
gathered heads against its local KV slice, combined by LSE — but the *stored/projected*
weight is still one Q head per rank. The gather is runtime traffic, not a change to the
weight shard.)

Reading the grid:

- **Q / O weights** — sharded across **full TP** into distinct heads; **not replicated
  across CP** (r0 and r1 hold *different* Q heads Q0, Q1).
- **K / V weights** — sharded to `min(TP, n_kv)` on the full-TP head axis, then replicated
  `TP/n_kv` ways (KV0 on r0–r3, KV1 on r4–r7). CP does **not** enter the weight shard.
- **KV cache** — within each replica set the CP axis splits tokens (even/odd), so the cache
  divides by the head divisor **and** CP.

**Deriving the divisors:**

- **Q/O weights** — full-TP head shard, CP does not touch them.
  → **`qo_div = TP`**
- **K/V weights** — sharded to `min(TP, n_kv)`, replicated beyond; CP does not touch them.
  → **`kv_weight_div = min(TP, n_kv)`**
- **KV cache** — head divisor `min(TP, n_kv)` × sequence divisor `CP` (bounded `CP ≤ TP//n_kv`,
  which the DCP constraint guarantees).
  → **`kv_cache_div = min(TP, n_kv) · CP`**

#### 2.1.2 — DCP in the prefill pass

A server launched with DCP > 1 runs its prefill pass in the same layout (the planner's
`prefill_dcp` regime, used for every prefill cell at CP > 1):

- Q/K/V are projected for **all S tokens at full TP**.
- Each rank writes only its interleaved token shard of the new KV to its cache.
- `segmented_attention_cp` AllGathers Q by head across the DCP set, attends against the local
  KV shard with an LSE merge, and ReduceScatters the output back by head.

So the divisors are the DCP ones above (`qo_div = TP`, `kv_weight_div = min(TP, n_kv)`,
`kv_cache_div = min(TP, n_kv) · CP`). FLOPs and activation rows are those of standard
prefill: each rank attends `(heads/TP) · CP` gathered query heads over `S / CP` local keys,
which equals `(heads/TP) · S` pairs per row. The DCP collectives carry `S` query rows at
full-TP width.

Prefill DCP therefore shards the prompt's KV memory, not its compute, and pays the Q/LSE
gathers and the output ReduceScatter. Dense MLP / embed / lm_head shard by full TP in every
regime (CP never touches them).

### 2.2 — EP: DP folds into world, experts shard across it

The defining change from the no-EP case is the **world size**. With EP off, `world = TP` and
DP is a free outer loop (2.1). With EP on, the routed experts shard across **`world = TP·DP`**
— so DP is no longer a free replica: it *widens* expert sharding and pulls MoE collectives
across DP replicas. Everything non-expert (attention, dense MLP, embed, lm_head) still shards
by **TP** and is replicated across DP, exactly as before.

Worked layout — **TP=4, DP=2 → world = 8**:

```
world = TP·DP = 4·2 = 8      (EP: DP is part of world, not a free replica)

              TP = 4  (attention / dense / embed / lm_head shard here, per replica)
              ─────────────────────────────
  DP0:   [ r0   r1   r2   r3 ]
  DP1:   [ r4   r5   r6   r7 ]

  attention / dense MLP / embed / lm_head : shard across TP=4, REPLICATED across DP
  routed experts                          : shard across world = TP·DP = 8
```

The routed experts split that `world = 8` as a **2-D grid `ep_degree × ep_tp = world`**:

- **`ep_degree`** — the expert-dim split (`num_local_experts = num_experts / ep_degree`).
- **`ep_tp = world / ep_degree`** — the intermediate-dim split *within* an EP partition.

Two operating points:

```
default: the largest ep_degree dividing both num_experts and world (32 experts on 64 ranks → EP32, ep_tp 2);
  full EP, ep_degree = world = 8 and ep_tp = 1, when world divides num_experts: whole experts at FULL intermediate

override e.g. ep_degree = 4, ep_tp = 2   (grid 4 × 2 = 8)
  ┌──────────────┬──────────────────┬──────────────────┐
  │              │  ep_tp 0         │  ep_tp 1         │
  ├──────────────┼──────────────────┼──────────────────┤
  │ EP part 0    │ E0,E1 inter[0:½] │ E0,E1 inter[½:]  │
  │ EP part 1    │ E2,E3 inter[0:½] │ E2,E3 inter[½:]  │
  │ EP part 2    │ E4,E5 inter[0:½] │ E4,E5 inter[½:]  │
  │ EP part 3    │ E6,E7 inter[0:½] │ E6,E7 inter[½:]  │
  └──────────────┴──────────────────┴──────────────────┘
     experts split ep_degree=4 ways (rows) × intermediate ep_tp=2 ways (cols)
```

Either way the routed-expert divisor is the product `ep_degree · ep_tp = world`. Tokens are
**not** routed to a core subset: every rank holds all tokens, runs its local experts, and a
single all-reduce combines the partial sums (unrouted tokens contribute zero). That reduction
spans the whole expert grid, since it has to cross both `ep_degree` and `ep_tp` — which is
**full TP** in the common `DP=1` case, where `world = TP`. The planner prices that reduction and
every other dispatch collective as records of the MoE FFN component (`expert_dispatch_records`,
net of the TP AllReduces they replace; the MoE section below); `comm_total_ms` carries the TP, CP
and PP terms.

**Divisors.** Per-device = aggregate / divisor. `world = TP·DP`; `ep_tp = world / ep_degree`.
The only EP-sharded class is `routed_experts` -- note `router` is NOT, it is replicated on
every rank of the grid; everything else is the 2.1 divisor with DP as
pure replication (per-device divisor stays TP-based, not TP·DP).

| class            | divisor                              | EP / DP / CP interaction |
|------------------|--------------------------------------|--------------------------|
| `routed_experts` | **`world = TP·DP = ep_degree·ep_tp`**| the one EP-sharded class; DP widens it |
| `router`         | **`1`** (replicated)                 | every rank needs the routing decision, so the gate is never sharded -- its per-device share GROWS with TP (~1.5% of routed-FFN weight at TP=32 on A4B) and is linear in num_experts |
| `dense_mlp`      | `TP`                                 | full TP (framework-prescribed); replicated across DP and across `ep_degree` |
| `attn_qo`        | `TP`                                 | EP-independent; replicated across DP; CP as in 2.1 |
| `attn_kv` weight | `min(TP, n_kv)`                      | EP-independent; replicated across DP |
| `kv_cache`       | `min(TP, n_kv)·CP` (`·1` in standard prefill) | EP-independent; replicated across DP |
| `embed` / `lm_head` | `TP`                              | EP-independent; replicated across DP |

**Coexistence with CP.** EP and CP are orthogonal — different classes, different axes. CP
shards the KV cache by token and is **carved from TP** (adds no cores). EP shards the routed experts across
`world = TP·DP`. Because CP adds no cores, it does not change `world`, so the expert grid
`ep_degree · ep_tp = world` is identical whether CP=1 or CP>1. The two compose without
interaction; they only both matter at once on a long-context MoE model.

**Open — PP as an outer loop around TP·DP.** PP is **not implemented by vllm-neuron**, so its
interaction with EP is a design expectation to validate if/when PP lands. The working
expectation: PP partitions layers into stages (outer loop), and since a layer's experts
cannot span stages that do not hold that layer, experts should shard per-stage across
**`TP·DP`**. Verify, when PP exists, that: (a) the effective per-layer expert divisor is
`TP·DP` (PP does not enter the expert grid), and (b) PP leaves every divisor in the grid
above unchanged — acting purely as a layer-partition outer loop, exactly as in the no-EP case
(2.1 scope note). If so, the whole EP grid is PP-invariant and PP only scales layer count per
stage + pipelining throughput/latency.

### 2.3 — FLOP divisors: reuse the weight-class divisors

FLOPs reuse the **same divisor per `class_key`** as the weights, by construction: §1.3
showed each projection FLOP term is `2 × (its weight class's params)` — same shape, same
shard — so it divides by the same divisor. No regime adds a factor: DCP splits the KV cache,
not the attention work (§2.1.2).

| FLOP term          | class_key        | divisor (= weight divisor) | extra factor |
|--------------------|------------------|----------------------------|--------------|
| Q/O projection     | `attn_qo`        | `TP`                       | none |
| attention scores   | `attn_qo` (borrowed) | `TP`                   | none |
| K/V projection     | `attn_kv`        | `min(TP, n_kv)`            | none |
| dense MLP          | `dense_mlp`      | `TP`                       | full gathered rows |
| routed experts     | `routed_experts` | `world = TP·DP`            | balanced routed FLOPs (tokens × top_k × expert FLOPs / world) × `flop_charge` (1 under uniform routing, every partition the mean; the expected busiest partition's pairs / mean under the run-spec's `expert_traffic` histogram) |
| MoE router         | `router`         | `1` (replicated)           | full gathered rows |

Evaluation factors on top of the reused weight divisor:

- **FFN rows.** The sequence-parallel bridge all-gathers `S/TP → S` before dense MLP,
  routed-expert and router work. Those classes therefore use their weight divisors without
  an additional CP factor.
- **Nothing else.** The `ctx_scaled` factor on the attention-score term (× `eff_ctx`) is an
  *aggregation* property (§1.3), already baked into the segment's `unit_per_token` before any
  divisor — it is not a sharding factor.

Consistency check on the score term: with DCP each rank attends `(heads/TP)·CP` gathered
query heads over `S/CP` local keys, which is the `(heads/TP)·S` pairs of the full-TP share, so
the score term divides by `TP` in every regime. The FLOP layer reuses each class's weight
divisor unchanged; FFN/router work runs on the full sequence materialized by the SP gather.

---

## Section 3 — Per-config cost

Section 3 is the component that composes §1 and §2 into the **cost of one config**. §1 gives
each segment its `(multiplicity, unit, …)`; §2 gives a `divisor` per `(class, type)` key;
Section 3 combines them — plus the **operating point** (`S`, `bs`, regime) that neither §1 nor
§2 owns — into per-device totals (§3.1), attaches the ordered component-body activation graph cut,
then computes the per-config **latency metrics**: decode ITL and prefill **TTFT** (§3.2).
This is the metric set §4 sweeps and selects over.

**Operating-point inputs** (supplied here, not in §1/§2): `S` (context), `bs` (batch),
`regime` (decode/prefill → `n_tok = bs` or `S·bs`).

**Canonical derived quantity — `eff_ctx`** (defined once; referenced everywhere): the number
of tokens a segment actually caches/attends over,

```
eff_ctx = min(S, cap)      # cap = the segment's kv_seq_cap (§1 intrinsic); None ⇒ full S
```

An uncapped (full-context) segment has `eff_ctx = S`; a capped segment saturates at its
window. All later uses of `eff_ctx` in this doc refer to this definition.

### 3.1 — Scaling up: segment → dynamic component record

**Step 1 — per-segment per-device value.** One uniform form; the eval factors are gated by
segment type (weights carry none; KV/FLOP carry the per-token factors):

```
weight segment:   multiplicity · unit          / divisor
kv segment:       multiplicity · unit_per_token / divisor · eff_ctx · bs
flop segment:     multiplicity · unit_per_token / divisor · [eff_ctx if ctx_scaled] · n_tok
```

`multiplicity` is the layer count of that segment's type, so a single segment value **already
spans all layers of its type** (e.g. all layers of a given attention- or ffn-type). No
separate per-layer loop is needed — the layer count is folded into the segment.

**What scales what.** The eval factors are not per-segment special cases; they apply by
segment *kind*:

- **Per-copy (weights):** `mult / divisor`. Independent of `S` and `bs` — resident params do
  not grow with sequence or batch.
- **Per-token, sequence-scaled (KV cache, attention scores):** `mult / divisor · eff_ctx · bs`.
  The segment's `cap` (a §1 intrinsic) is the *only* thing that makes this conditional — an
  uncapped type scales with full `S`, a capped type saturates at its window.
- **Per-token, sequence-flat (FLOP projections, FFN):** `mult / divisor · n_tok`
  (`n_tok = bs` decode, `S·bs` prefill). Scales with tokens processed, not with `eff_ctx`.

So `multiplicity` and `bs` are uniform multipliers on their respective kinds; `eff_ctx` is the
single factor gated by the segment (via its cap). Nothing here is sharding — it is the
operating point applied on top of §2's divisor.

**Step 2 — sum segments within a component → per-layer-type totals.** Group the segments by
model component and sum:

- **Attention**, per attention-type (sliding / global / MLA): sum `attn_qo` + `attn_kv`
  weight segments (→ weight bytes), the attention-score flop segment (→ FLOPs), and the
  `kv_cache` segment (→ KV bytes) for that type. Yields a `(weight, kv, flop)` triple **per
  attention-type**.
- **FFN**, per ffn-type (dense / routed-MoE / parallel dense+MoE): sum `dense_mlp` +
  `routed_experts` weight segments (→ weight bytes) and their flop segments (→ FLOPs); FFN has
  no KV. Yields a `(weight, kv=0, flop)` triple **per ffn-type**.

Because the two type-axes are independent (§1.1), attention-types and ffn-types are summed on
their own partitions — a mixed-attention / uniform-FFN model produces several attention-type
triples but one FFN triple, with no cross-product.

**Step 3 — attach component activation HBM on the ordered component DAG.** Under the default
component-boundary policy, one ideal fused kernel may replace each attention or FFN body.

The ordered-layout stitch also exposes two component-output collective
contracts. `vllm_neuron_layout_preserving` follows the currently observed
framework trajectory, including hierarchical ReduceScatter + AllReduce for a
narrowing MLP-DP output. `ideal_single_all_reduce` assumes a framework-emitted
slotted super-group AllReduce when widening and a super-group AllReduce plus a
rank-local slice when narrowing. Both contracts produce the next component's
required logical layout; the latter is an optimization ceiling rather than a
claim about compiler fusion.
Operator interfaces inside that body may remain fused or resident. The gathered body input
is read once and the pre-collective body output is written once:

```text
component_input_hbm_bytes(c) =
    Σ unique external input local_numel(t) · storage_bytes(t)

component_output_hbm_bytes(c) =
    Σ unique external output local_numel(t) · storage_bytes(t)
```

The graph cut is built on expanded layer order so hybrid attention order is retained. Every
attention and FFN body has one input and one output. Standard prefill body rows are fully
gathered; DCP attention retains its CP query slice. The sequence-parallel residual/norm
bridge between reduce-scatter and all-gather is outside the current certified floor. The
lm_head consumes one sampled final-hidden tensor and emits its local logits.

`"activation_io_policy": "per_operator"` is an explicit alternative decomposition. It
replaces this graph cut with every operator interface; it is never added on top.

**Step 4 — cost body records, then report one row per component variant.**
The engine first splits the per-type TE/weight/KV work over ordered
instances, attaches each instance's activation boundary, and then recompresses only records
with equal component, model variant, boundary role, and byte geometry. For truly identical
instances:

```text
max(n · load, n · flop) = n · max(load, flop)
```

After each record has received its roofline maximum, records with the same component and
model variant are clubbed into one reported row:

```text
reported_floor(component, variant) =
    Σ cost_record_floor(component, variant, boundary_role)
```

The report therefore has one `attention/<variant>` row and one `ffn/<variant>` row for each
model variant. The generic record split remains available for architectures with genuinely
different body geometries.

The resulting summaries may still be summed into model-level reporting totals:

| component  | rolls up | weight bytes | KV bytes | activation bytes | FLOPs |
|------------|----------|:---:|:---:|:---:|:---:|
| **attention** | all attention body variants | ✓ | ✓ | ✓ | ✓ |
| **FFN**       | all FFN body variants | ✓ | — | ✓ | ✓ |
| **lm_head**   | the `embed` singleton plus final activation boundary | ✓ | — | ✓ | ✓ |

The full-model per-device figure for any one quantity is the sum of these reporting totals
(KV = attention only; lm_head FLOPs are the logit projection `2·vocab·hidden` over the
sampled positions, §1.3). The summary is not recosted: taking one roofline maximum after
unlike cost records have been combined can hide mandatory work when one record is
compute-bound and another is HBM-bound.

**Why keep the three components separate** rather than one grand total: the cost model
downstream binds on them differently — attention carries the KV-read term that dominates
long-context decode, FFN carries the weight-read / expert term, lm_head is the tied table
that streams every step. The per-component split is what lets the binding-constraint analysis
attribute a step to the right term.

### 3.2 — Cost model: roofline each component record, then serialize

§3.1 gives each dynamic component record per-device weight, KV/state, component-activation,
and TE work. §3.2 turns those into a step time. Two certified hardware constants are HBM
bandwidth `BW` (bytes/s) and tensor-engine peak `TE` (flops/s).

**Within a component record — a roofline `max`.** Its HBM loads and
tensor-engine compute run **concurrently** on the device (the engine computes while the next
tile streams from HBM), so its time is the larger of the two, not their sum:

```
mandatory_hbm_bytes(c) =
    weight_bytes(c) + kv_or_state_bytes(c) + component_activation_hbm_bytes(c)

load_time(c)  = mandatory_hbm_bytes(c) / BW
flop_time(c)  = flops(c) / TE
time(c)       = max(load_time(c), flop_time(c))
```

Weight, KV/state, and activation bytes sum into one HBM stream; their split is diagnostic.
A component is memory-bound when `load_time > flop_time` and compute-bound otherwise.

**Across component records — additive, not pipelined.** Per-layer attention, FFN, and
lm_head intervals are separated by **collectives** (each interval ends in an all-reduce /
reduce-scatter that must complete before the next begins), so they **cannot overlap**. The
type records are only a multiplicity-compressed representation of those intervals. The
collectives themselves are also exposed between components. So the step is the **sum**:

```
step_time = Σ_record time(record) + comm_time
```

where `comm_time` is the collective cost (§2's collectives: TP all-reduce per component, CP
K/V ring, EP expert-grid AllReduce). A single global `max(weight_load, kv_load, matmul, comm)` would
implicitly assume everything overlaps, which the inter-component collective barriers forbid.
The correct shape is **`max` within a component, `+` across components (and comms)**.

Roofline, then, at the step level:

```
step_time = Σ_record max(load_time(record), flop_time(record))  +  comm_time
            └────────────── per-record roofline ─────────────────┘
```

Consequences worth stating:

- **Each component record reports its own binding term** — mandatory HBM vs TE. Weight, KV,
  and activation remain sub-attributions within the HBM term.
- **comm is additive**, not hidden under a `max` — because the collectives sit on the
  critical path between components and are not pipelined against compute in the current stack,
  so their time is exposed and adds to the step.

_Latency vs throughput (batch, PP pipelining) and the DP per-node normalization build on
`step_time` next._

### 3.3 — Layout-aware component-route composition

Component-DP body cost is local to a semantic component variant, but its output
communication is not: it depends on the gathered-batch width required by the next
component. The component-aware selector therefore separates:

```text
route cost = component body floor + intrinsic collectives
boundary cost = T(previous output layout, next input layout)
```

`T` is deterministic for the current vLLM Neuron contract. Increasing the gathered-DP
width uses an AllGather, equal widths reuse the existing layout, and narrowing is a local
slice after a completed reduction. The observed dense-MLP narrowing route is represented as
ReduceScatter over the DP-width ratio followed by AllReduce over the target TP width.

The selector walks the expanded layer order with dynamic programming. A state retains the
shared framework settings, the pending producer-output layout, and route layouts for
semantic variants that occur again. Paths with the same state have identical possible
future costs, so only the lowest-latency path is kept (tie: lower resident HBM, then stable
route identity). The selected terminal path is recomposed through `cell`; its accumulated
body-plus-route cost must exactly match the full cell before it can be emitted.

---

## Section 4 — Sweeping and selection

§3 gives the cost of one config. Section 4 is the outer loop: **sweep** the config × bucket
space into a per-bucket landscape (§4.1), then **select** a recommended config from it (§4.2).

### 4.1 — Sweep

The sweep enumerates candidate configs and evaluates each (via §3) at every context bucket
and its max-feasible batch, producing the per-bucket landscape §4.2 selects from. Two axes to
the enumeration: the **parallelism grid** (`TP × CP × DP`, EP folded in per §2.2, PP out of
scope) and the **context buckets** (a config-derived set of context lengths). The current
grid enumerates each supported axis independently, lets `world = TP·DP` vary, and rejects
any candidate above the single-node core cap. CP is carved from TP and adds no cores.

### 4.2 — Selection

Selection is always **gate then rank**: SLA ceilings decide which configs are *valid*, and a
throughput objective *ranks* the valid set. Two SLA ceilings, one per phase, both policy
knobs (not entitlement results):

- **`prefill_itps_floor`** → the prefill **TTFT ceiling**, a constant input-token-throughput
  floor giving a per-bucket budget linear in context: `ttft_ceiling(S) = S / itps_floor`.
- **`decode_itl_ceiling_ms`** → the decode **ITL ceiling**, the max acceptable inter-token
  latency (per-step time). A per-bucket ceiling (may loosen with context, since long-context
  serving tolerates higher ITL).

**Why gate, not rank, on latency.** Both TTFT and ITL are latency SLAs — a config either
meets them or it doesn't; being *faster* than the SLA is not more valuable. What we actually
want to maximize among acceptable configs is **serving efficiency: per-node throughput**
(`otps · cores_per_node / cores`). So latency ceilings gate; throughput ranks. (This is also
why ITL can't be the *ranking* metric: at max-feasible batch decode ITL is ~flat and
HBM-bound, so ranking on it selects on noise — but as a *gate* it correctly excludes configs
whose ITL is unacceptable.)

Both ceilings always apply, because there is only one serving mode:

- **Colocated (the only mode)** — one single-node replica serves **both** phases, so a config
  is valid only if it meets **both** ceilings: `ttft(bs=1) ≤ ttft_ceiling(S)` **and**
  `decode_itl(max bs) ≤ itl_ceiling(S)`. Among the valid set, pick **max per-node throughput**
  (tie → fewer cores). KV replication is allowed (there is no separate prefix-cache pool to
  protect). Every config must also fit one node: `TP · DP ≤ cores_per_node` (`plan.max_cores`).

**Out of scope: disaggregated and multi-node serving.** Splitting the phases into an
ITL-gated decode pool and a TTFT-gated prefill pool would relax each gate independently, and
is deliberately NOT modeled — `build_bundle` and `plan()` raise on any `serving` value other
than `"colocated"`, and `entitlement_formulas._axis_link_bw` raises rather than pricing a
collective wider than one node (it previously fell back to the cross-node link, which let
multi-node configs enter and win the sweep). When no single colocated config meets both
ceilings, the correct output is the documented miss below — not a phase split.

**Unreachable ceiling.** If no config satisfies both gates at a bucket, fall back to the
config closest to admissible (lowest TTFT among those meeting ITL, else lowest TTFT overall)
and flag `sla_met = False`, rather than returning nothing.

The plan exposes the **full decode landscape** (every fitting config at max batch) so the
gated-and-ranked pick is visible against everything it was chosen from, not hiding the rest.


### 4.3 — DI prefill-server search space

What vLLM Neuron supports on a prefill server (`kv_role: kv_producer`; private-vllm-neuron
neuron-staging `55744d99`), and how the planner treats each axis:

- **DP > 1:** supported as independent replicas.
- **EP inside one engine** (DP 1): supported.
- **EP across the DP engines (wide EP):** blocked by the planner. vLLM Neuron has no
  producer-specific check, but the path does not work for a prefill server:
  - the V2 runner refuses MoE with DP > 1 unless the experimental
    `VLLM_NEURON_ALLOW_V2_WIDE_EP` is set;
  - the V1 runner's cross-DP sync makes an idle DP rank run a decode-shaped dummy batch,
    and a pure `kv_producer` compiles no decode graph;
  - no CI topology runs it: the DI tests run prefill without EP.

  The planner prices these meshes and marks them with a launch blocker,
  `serving_role: kv_producer`. Run-spec `"allow_prefill_wide_ep": true` lifts the blocker
  for what-if planning.
- **Component DP:** not offered; the platform rejects it on a producer.
- **Rank-adding CP** (upstream `prefill_context_parallel_size`): not implemented in vLLM
  Neuron, so it is never offered.
- **DCP** (`decode_context_parallel_size`): a DCP > 1 server runs its prefill pass in the
  DCP layout, which **shards the prompt's KV memory, not its compute**, and adds the Q/LSE
  AllGathers and an output ReduceScatter (§2.1.2).

## The MoE component

**Expert grid.** The routed experts shard over the world as a grid `ep_degree × ep_tp = TP·DP`:
`ep_degree` divides `num_experts` (whole experts per partition) and `ep_tp` divides the expert
intermediate (slices within a partition), and each rank keeps at least `MIN_EXPERT_SLICE_COLUMNS` (512) expert
columns, four 128-wide tensor-engine tiles (thinner slices waste PE utilization): `ep_tp` <= 4 for GPT-OSS's 2,880
columns, <= 8 for Muse Spark's 4,096. Every valid degree is swept unless the run-spec's
`ep_degree_choices` restricts it (an entry of 1 adds the EP-off mesh); each DP engine still owns
its own requests (`system_batch / DP`), so a cell's `bs` is one engine's batch. On the trn2 torus
an 8 × 8 grid on 64 ranks takes vLLM Neuron's hand-written mesh (`neuron_parallel_state._build_2d_mesh`,
`shard.TRN2_8X8_MESH`): a partition holds two chips' ranks and an EP column one rank on each of 8
chips at a varying stride. That column's variable all-to-all is not offered: a variable all-to-all needs a measured
record for its group (below), and GPT-OSS cannot use EP8 under the 512-column rule anyway (2,880 / 8 = 360 columns
per rank); trn3 keeps the canonical ranks.

**Load.** Every expert rank is priced at its routed (token, expert) pairs on every dispatch realization and
under both `expert_dispatch_policy` values. The rows an expert pool serves are its pool batch: the engine's
rows (`recommended_max_num_seqs`) times the dispatch's DP under a cross-DP form, the engine's own rows with
the expert grid inside one engine or EP off. A partition's pairs are pool batch × top_k / `ep_degree` under
uniform routing, or the busiest partition's share under a histogram or a stated case; its FLOPs are those pairs
× 2 × the expert parameters / `ep_tp`, i.e. the balanced work (tokens × top_k × expert FLOPs / world) times
`flop_charge`; its bytes are the local experts' weights once per step times the active-expert fraction. A
kernel that computes more pairs than it is routed (today's all-expert decode kernel) is not priced.
Under uniform routing every partition carries the mean (the balanced case: `tokens × top_k / ep_degree`
routed pairs, `flop_charge` 1), so the expert degrees of a mesh tie exactly under the gather forms and the exact-tie
rule picks the larger degree, whole experts (`cost.expert_load`); under a measured histogram the step waits
for the expected busiest partition, the expectation over the routing draw of the most-loaded partition's pairs
(`cost.traffic_expert_load`); it exceeds the mean partition by a sampling term, the gap that grows with the partition
count and shrinks with the token count. The expert
weight read is the partition's expected active local experts, each expert active with probability
`1 - (1 - top_k / E)^tokens` (`cost.active_fraction`) and read once. Tokens are the rows the dispatch delivers (the DP-gathered
rows under cross-DP EP); prefill charges the balanced work under uniform routing and, under a measured
histogram, the busiest partition like decode (static skew does not fade with the token count).
`expert_weight_dtype_bytes` (0.5 for
MXFP4 experts) prices the routed experts' resident and read bytes; the router and every other class
keep `weight_dtype_bytes`. The FFN body's activation floor reads and writes the dispatch's rows; a
parallel dense MLP (Gemma 4 A4B) runs on the engine's own rows, a slice of the gathered rows under
the gather forms and a second tensor next to the received rows under all-to-all. Under
`activation_io_policy: per_operator` the expert and router operators take the dispatch record's
rows and busiest-partition charge. Not modelled: correlated routing and redundant experts; of the kernel's tile
effects only the 512-column slice floor (four 128-wide tensor-engine tiles) is priced, finer ones are not. Today's vLLM Neuron EP decode kernel runs all-expert (`model_mxfp4.py:1481`: `use_all_experts =
... or self.ep_degree > 1`): every rank reads all of its local expert bytes and computes `T × E_L` pairs
whatever the routing. The planner prices the selective entitlement, so a profile shows that gap (about
1 ms per step at EP64 on GPT-OSS 120B, two experts per rank).

**Routing traffic.** Uniform routing (`q_e = k / E`, the uniform formulas of the Load paragraph) is the best case:
measured routing is skewed, a few hot experts in every layer drawing several times their share. The
run-spec's `expert_traffic` histogram gives per-expert selection probabilities `q_e` (sum `k`) per
layer, one row per MoE layer or one flat row for every layer; experts sit on partitions in
contiguous blocks of `E / P` as vLLM Neuron places them. Each token picks expert `e` with probability
`q_e`, so a partition's routed pairs over `T` tokens are a sum of independent Bernoulli(`q_e`) draws
(`T` per expert it holds) and each of its experts is active with probability `1 − (1 − q_e)^T`; every
layer pays the expected busiest partition (`E[max_r]` over independent partitions, a sampling term the
uniform forms do not carry, so the charge sits above the uniform mean at every batch; a flat histogram is
uniform routing and takes the uniform formulas). Without a histogram the run-spec can state the case instead:
`"balanced"` (the default), `"worst"` (every layer's busiest partition at the cap `T × min(k, E_L)`, every
local expert read) or `{"skew": x}` (the busiest partition carries `x` times the even share). Every expert load reports `skew_factor`, the charged partition's pairs over the even share (1 when
balanced, the histogram's derived factor per expert degree, `x`, or cap / mean), `expected_idle_partitions` (the
expected number of partitions no token routes to in a layer: `P (1 - k/E)^(E_L T)` under uniform routing, the
product of each partition's experts' idle probabilities under a histogram, averaged over the layers) and
`partition_duty` (the mean partition's pairs over the charged partition's, 1 / `skew_factor`): the pool's
sparseness, reporting terms that change no price. `result.json` carries the record on every expert-parallel
candidate's operating point (`expert_load`) and the routing assumption at the top level (`expert_routing`);
`expert_dispatch_policy` does not change the load. Measured
traffic therefore changes the busiest rank's weight reads and FLOPs under every dispatch realization (every way of
running a route, next paragraph) and
the rows the busiest rank receives, hence the per-destination bytes, under the all-to-all
realizations (the fixed-size form's padded buffers do not move). Uniform traffic reproduces the
uniform formulas exactly.

**Dispatch realizations.** Each expert route has realizations, concrete sequences of collectives and local expert
work that run the route on a mesh, written as collective step lists (`planner/expert_dispatch.py`), every collective
priced on its group. Every legal realization is
priced and the cheapest net of the TP AllReduces it replaces is kept, on the MoE layers only;
`expert_dispatch_policy: vllm_neuron` first removes what vLLM Neuron does not run (today the
variable all-to-all on a single trn2 node). Under every policy a variable all-to-all is offered only on a group with a
measured `all_to_all_v` record for its exact shape (platform, LNC, group size, stride): the runtime's
support is irregular (`nccom-test`; trn2: research/topology/a2a_probe_2026-11-02, where on LNC2 64-, 32- and
contiguous 16-rank groups abort at NEFF load while one-rank-per-chip 16, two-chip 8 and on-chip 4 run; trn3:
research/topology/trn3_collectives_probe_2026-11-02, where on LNC1 16 ranks one per chip aborted), so without runtime data it is taken not to run; the fixed-size form
is unaffected. A group at a refused stride is priced with vLLM Neuron's warning (the placement rule in
the Implementation part).

| route | realization | per MoE layer | launch gate |
|---|---|---|---|
| `replicated` (EP off) | `replicated` | experts on every engine, intermediate on the TP group (`TP × mlp_dp` under MLP DP); the FFN's TP AllReduce | none |
| `gather` | `gather_dispatch` | AllGather[DP column], local experts on the gathered rows, AllReduce[world] in place of the FFN's TP AllReduce, slice back; DP 1: the TP AllReduce only (`tp_only`) | DP > 1: disaggregated decode; MLP DP 1 |
| `gather` | `sequence_parallel_gather_dispatch` | ReduceScatter[TP] at the attention exit, AllGather[world], ReduceScatter[world], AllGather[TP], in place of both TP AllReduces; decode with DP > 1 and attention DP = MLP DP | as `gather_dispatch` |
| `all_to_all` | `all_to_all_dispatch` | ReduceScatter[TP], AllToAllV of `(B_local / TP) × top_k` rows over the EP column (received at the busiest partition) and back, AllGather into the next consumer's rows; `ep_tp > 1`: the partition AllGathers and ReduceScatters its rows; DP 1: the EP column is the TP group | DP > 1: disaggregated decode |
| `all_to_all` | `fixed_all_to_all_dispatch` | the same with fixed-size AllToAll buffers of `(B_local / TP) × min(top_k, E_L)` rows per destination; the experts still compute the routed rows | as `all_to_all_dispatch` |

The sequence-parallel forms pad rows TP does not divide to `ceil(rows / TP)` per rank. A realization
whose launch gate fails (cross-DP EP under colocated serving) is priced, marked and never selected
while a launchable row exists. When performance ties exactly, expert parallelism on wins, then
fewer cores, lower peak HBM and the larger degree.

---

# Implementation

The design above (§1–§4) is realized as a small package where each module is one layer of the
pipeline and the `Segment` is the object that flows through them. The package reuses
`Arch`/`AttnGroup`/`MLAParams`/`arch_from_hf`/`HW` and the topology-aware `comm_total_ms` from
`entitlement_formulas.py` — one parse of the model config, so the aggregation and the oracle
cannot diverge.

```
planner/segments.py   §1 aggregation   Segment; build_weight/kv/flop_segments(arch) -> per-class lists
planner/shard.py      §2 sharding      weight/kv_cache/flop_divisor(cls, cfg, regime) -> divisor per key
planner/activation.py §3 boundaries    ordered component instances; graph-cut or per-op activation records
planner/cost.py       §3 totals+cost   per_type_totals + apply_activation_records -> component records;
                                        step_time(records, hw, comm) -> roofline each + serialize
planner/plan.py       §4 sweep+select  build_grid, max_feasible_bs, select_buckets, max_cores; colocated
planner/build.py      wiring           build_bundle(run-spec) -> (Arch, HW, segments, meta, serving); cell(...)
planner/test_planner.py                regression + unit tests
```

## Placement, span classes and the single pricing entry

A collective's cost depends on bytes, group size, algorithm and on which links the group spans.
Ranks are assigned chip by chip (rank `i` is the `i`-th visible logical core, `neuroncores_per_chip
/ lnc` of them per chip; TP groups are consecutive; DP and component-DP columns take one rank per
engine at stride TP), so every group has a placement:

| placement | typical groups |
|---|---|
| `on_chip` | a TP group that fits one chip |
| `contiguous` | TP groups over several chips, every rank of each spanned chip participating |
| `one_rank_per_chip` | DP columns at stride TP, attention-DP columns |
| `cross_chip` | any other multi-chip shape |
| inter-node | DP replicas across instances: named, not priced; the sweep stays inside one node |

One placement model (`planner/shard.py`: `Mesh`, `Group`, `span_class`, `ranks_routable`) maps
every group a cell uses to its rank set; feasibility and pricing read the same model.

**Feasibility mirrors vLLM Neuron's parallel state, plus the MLP-DP column.** `runtime_constraints` holds the
cross-chip rank strides the trn2 runtime refuses per LNC (`neuron_parallel_state._REFUSED_STRIDES_BY_LNC`:
LNC2 {2, 8, 32}, LNC1 {2, 4, 16, 64}; a group inside one chip, of one rank, or at a varying stride
always passes). vLLM raises only for its swept groups (attention DP, encoder DP) and logs a warning
for every other group. The planner refuses an attention-DP degree whose column (stride TP) is refused,
and by default also an MLP-DP degree whose column is refused (`excluded_component_dp_degrees`, the
comparison's `feasibility` block): vLLM launches it with a warning, but on trn2 LNC2 every MLP-DP group
built at stride 8 or 32 aborted at the first decode warmup. Run-spec `allow_refused_stride_mlp_dp: true`
restores pricing it with the warning. Every other group at a refused stride (the DP gather of an expert
dispatch, EP columns, DCP groups) is priced with the same warning (`runtime_warning` on the record). No
mesh is excluded for its rank groups. Hardware evidence (trn2 LNC2, an `nccom-test` probe of the refused shapes): every cross-chip group at
a refused stride aborted at first execution, at sizes 2, 4 and 8 and for AllGather, ReduceScatter and
AllReduce, so a warned pick is a real launch risk; the summary therefore also names the best
warning-free alternative. The one shape rule enforced beyond vLLM's own is the variable all-to-all's
group limit (the MoE component above): vLLM Neuron has no variable all-to-all path on a single trn2
node, and a measured abort is not a potential answer. Without the chip geometry (`neuroncores_per_chip`, `lnc`) the constraints
apply to nothing and every group is routable (the loader warns).

One pricing entry, `entitlement_formulas.price_collective`, prices every collective on its group:

1. a collective with no bytes is not issued and costs nothing;
2. a swept group at a refused stride raises `RefusedCollectiveGroup` and is never priced; any other
   group at a refused stride is priced and carries the warning;
3. the collectives-file record ([collectives-data.md](collectives-data.md)) for this operation, group
   size and stride, log-log between measured sizes;
4. the analytical ring model for a message outside the record's sizes or a group with no record.

A strided group never borrows a contiguous group's record. A hand-measured record marks the price
`provisional`. A logical AllToAll is priced as the physical collective that implements it (vLLM
Neuron's AllGather plus local slice on trn2, the native AllToAll elsewhere); a variable AllToAll
is offered only on a group with a measured `all_to_all_v` record (record-only admission) and prices from it; any other
AllToAllV caller prices in three steps, the fixed-size AllToAll record of its group, else the fixed-size record of its
group size (the contiguous group's), else the analytical model, and the record names the step. Every priced
record carries the process group, stride, concurrent groups, placement and cost model.

## The segment as the spine

One dataclass carries a piece of the model through all three layers. It holds §1 facts only;
§2 attaches a divisor by key; §3 multiplies in the operating point.

```python
@dataclass(frozen=True)
class Segment:
    quantity: str        # "weight" | "kv" | "flop"
    cls: str             # attn_qo | attn_kv | attn_score | dense_mlp | routed_experts |
                         # router | embed
    layer_type: str      # attention-type or ffn-type label (the segment's partition key)
    multiplicity: int    # layer count of that type (spans all its layers)
    unit: float          # per-copy (weight) or per-token (kv/flop) quantity
    cap: int | None = None      # kv_seq_cap; drives eff_ctx (kv + ctx_scaled flop)
    ctx_scaled: bool = False    # flop scores: scales with eff_ctx
    sampled_only: bool = False  # lm_head flop: token count = sampled positions, not n_tok
```

`build_weight_segments` / `build_kv_segments` / `build_flop_segments` emit a `list[Segment]`
per quantity — the §1.1 / §1.2 / §1.3 tables in code. The `(cls, layer_type)` pair is the
**key** §2 shards and §3 groups on; nothing else crosses the boundary. Segments that share a
full key (same class, type, unit) are merged by summing multiplicity, so a uniform-FFN model
collapses its per-layer FFN into one segment.

## Sharding keyed to the segment

`shard.py` is the single owner of all divisor rules, exposed as per-key functions so §3 loops
uniformly:

```python
def weight_divisor(cls, cfg, regime, n_kv=0, is_mla=False) -> int
def kv_cache_divisor(cfg, regime, cap, n_kv, is_mla) -> int
def flop_divisor(cls, cfg, regime, cap=None, n_kv=0, is_mla=False) -> int
```

`ShardConfig = (TP, CP, DP, ep_enabled, ep_degree)` (PP is out of scope, §2). These encode, in
one place: attention on full `TP`; the `min(head_tp, n_kv)` KV ceiling; `cp_g` on the KV cache
(capped types → 1); `dense_mlp = TP`; `routed_experts = world`; `router = 1`; `embed = TP`. FLOP divisors
reuse the weight divisor per class (§2.3).

## Cost: the §3 pipeline in two functions

```python
def per_type_totals(weight_segs, kv_segs, flop_segs, cfg, op, meta, dtype_bytes)
        -> dict[(component, variant) -> Triple]:
    # op = OperatingPoint(S, bs, regime); base Triple = (weight_bytes, kv_bytes, flops)
    # per segment: mult * unit / divisor(key, cfg, regime), times the eval factors gated by
    # quantity (§3.1 "what scales what"): weights none; kv * eff_ctx(cap, S) * bs;
    # flop * (eff_ctx if ctx_scaled) * n_tok (or sampled tokens if sampled_only).
    # summed into base component/type records. meta = {attn_type: (n_kv, is_mla)}.

def apply_activation_records(base_records, ordered_activation_records):
    # split base work over represented component instances, attach exact input/output HBM,
    # and recompress only equal model-variant + boundary-role + byte geometries.

def step_time(records, hw, comm_ms) -> StepCost:
    # per record: max((weight+kv+component_activation)/BW, flop/TE)
    # step = sum(record times) + comm_ms             -- serialized, not pipelined (§3.2)
    # StepCost reports one component/variant summary after costing; its floor is the sum
    # of the underlying record floors, not a second roofline maximum.
```

`eff_ctx = min(S, cap)` is the single canonical helper (§3 preamble). `comm_ms` comes from the
topology-aware collective model (TP all-reduce / CP ring / EP expert-grid all-reduce), added, not `max`-ed.

## Sweep + selection (`plan.py`)

- **Sweep** — enumerates the `(TP, CP, DP[, ep_degree])` grid and picks batch;
  `max_feasible_bs` reads the weight+KV triple to solve the HBM ceiling. No cost logic lives
  here — it calls `cell` / `step_time`.
- **Selection** — the public `python -m planner` entry point reads `serving` from the
  run-spec. `"colocated"` calls the global sweep. `"disaggregated"` calls the
  component-aware route sweep and stitcher in `component_plan.py` for the decode server,
  and `prefill_plan.py` for the prefill server (`kv_producer`; TP × DCP × DP at one prompt
  per engine, TTFT-gated, ranked by node input throughput). `result.py` converts
  either search into one contract containing the complete runnable Pareto set per context.
  It selects the highest-throughput candidate only when that point satisfies every SLA
  constraint; otherwise selection is left null for the orchestrator. The public DI search
  pins selective per-attention DCP off because current vLLM-Neuron exposes one graph-wide
  DCP setting. The cost engine emits a canonical collective inventory, and `result.py`
  reshapes that inventory with the existing component costs into the profiling view for
  every Pareto point.

The compact result defines each launch and semantic component-route configuration once in a
top-level registry. Context candidates reference that registry and repeated layers are
collapsed by semantic variant and multiplicity. A selected candidate receives a descending
fixed-configuration batch ladder; the ladder never changes TP/DP/EP/DCP or component routes
between rungs. Its rungs are the selected per-replica batch and every power of two below it,
which are the decode buckets a server launched with that `max_num_seqs` compiles, so each rung is
priced at exactly the graph width it runs. The serialized contract contains the runnable Pareto candidates and their
execution plans; the exhaustive search remains internal to the planner run.

## How the orthogonal concerns plug in

- **Oracle validation** — because §1 is pure per-model aggregation, `build_*_segments(arch)`
  summed to totals is exactly what the meta-device oracle ground-truths: `sum(segments) ==
  oracle` (§1.3, lm_head included). The single-source-of-truth `Arch` is shared, so a config
  fact cannot drift between the two sides.
- **Speculative decoding** — orthogonal: amortizes a `StepCost` over accepted tokens; consumes
  the `Triple`/`StepCost` without touching §1/§2/§3.
- **DP / PP** — DP is the free outer multiplier on `step_time` (per-node throughput) in the
  non-EP case, and folds into `world` at the divisor layer in the EP case. PP is out of scope;
  its nesting is case-dependent — non-EP inner to DP, outer to TP/CP (`DP > PP > TP/CP`); EP
  outer to the `TP·DP` expert grid (a layer's experts cannot span stages).

## Open items

- **SWA-under-CP** is a convention (capped-cache type → `cp_g = 1`); no supported model
  currently combines a sliding-window cache with CP, so it is unverified against vllm-neuron.
- **dense-MLP-under-EP = full TP** is the framework prescription; a model that co-locates its
  dense/shared path on `ep_tp` instead would need a per-model flag.
- **PP** — validate the case-dependent nesting above when PP is supported.
- **comm model** is a coarse stand-in (collective algorithm / bandwidth tiers / per-collective
  latency floor unverified); it feeds `step_time` as an additive term and is the subject of a
  separate comms audit.
