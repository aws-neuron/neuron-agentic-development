# moe_mxfp8 plugin

## Sites and keys

One site per distinct kernel call the run makes (`moe_capture/sitecustomize.py` records it from
inside torchtitan-neuron's op): `mxfp8_moe_fwd` (forward) and `mxfp8_moe_bwd` (backward). A key
is one tuning-JSON slot:

| key | NTT tuning JSON slot |
|---|---|
| `moe:<shape>:fwd:gate_up@<rows>` | `forward.gate_up_block_configs["<rows>"]` |
| `moe:<shape>:fwd:down@<rows>` | `forward.down_block_configs["<rows>"]` |
| `moe:<shape>:bwd:phase<i>@<rows>` | `backward.phase<i>_block_configs["<rows>"]` |
| `moe:<shape>:<dir>:wide` | the direction's kernel-wide fields (`phase3/4_transpose_mode`, ...) |

`<shape>` = `routed|dense-<scheme>-T-D-F-E-N-B` from the call's operands; `<rows>` is the block
size and, for dense calls captured with a receive count, each tail size. Shape is part of the
key, so two MoE layer shapes in one model never share an entry in kct; the NTT file is keyed
by block rows only, so `framework_json` would write both into the same slot (a gotcha in
SKILL.md).

Phase shapes (rows R, hidden H, per-rank intermediate I_TP):

| pass | phase | M x K x N |
|---|---|---|
| fwd | gate_up | R x H x I_TP |
| fwd | down | R x I_TP x H |
| bwd | phase1 | R x H x I_TP/2 |
| bwd | phase2 | R x 2·I_TP x H/2 |
| bwd | phase3 | H/2 x R x I_TP (routed) or 2·I_TP (dense) |
| bwd | phase4 | I_TP x R x H/2 |

## Knobs

| knob | where it acts | candidates |
|---|---|---|
| TILES_IN_BLOCK_{M,N,K} | every phase (kernel defaults are one tile per block in every backward phase) | stock: the full divisor grid of each phase's tile counts, capped (16) with big blocks first; neighbors: next / previous / full / one |
| TILES_IN_LOAD_{M,N} | every phase; unset means 1, so always set | largest divisor within the DGT transpose limit; neighbors: every divisor |
| tile_n, tile_k | every phase (tile_m: token-tile phases 128 only) | neighbors: exact divisors of N (multiples of 8), 128/256/512 |
| spill_reload, enable_scale_packing | every phase | neighbors flip them |
| psum_copy_in_ratio | phases accumulating > 1 K block | ratios: 0.25 / 0.5 / 1.0 |
| strided_copy_swizzle_1x32_ratio | 1x32 backward K-by-F weight loads (routed phases 1/2) | ratios: 0.5 / 1.0 |
| TILES_IN_LOAD_K | 1x32 forward (needs a newer nkilib; `doctor` reports it) | ratios: proper divisors of the K block |
| phase3/4_transpose_mode | backward | wide key: every combination |
| fast_dma_transpose, pe_transpose_only, `*_t_swizzle_mode`, reuse_spilled_weights | dense experts only | wide key (routed rejects them) |
| routed_block_size | routed forward tuning, non-kernel (read by NTT): B for both directions | not searched: NTT's default; manual override only with a known token distribution (SKILL.md Step 4d) |
| block_loop_order, tile_loop_order | ignored by the MoE kernels | never tried |

`legal()` rejects what the kernels or NTT reject up front (tile_m on token tiles, block/load
multiples, DGT load limit, knobs outside their mode, the SBUF estimate); everything else is
decided by compiling it.

## Correctness

Per output (forward: y; backward: dX, d(affinities) on the routed slots, dW_gate_up, dW_down in
the forward-natural layout):

- cosine >= 0.9995 and rel <= 2% against the default config's output on the same inputs;
- rel error against an fp32 CPU reference (unquantized; MXFP8 itself is ~6.6% there) at most
  1.25x the default config's + 1e-3.

Tilings only change the FP32 accumulation order, so passing maps are usually bit-identical.

## Timing

`neuron-explorer capture` of the job's kernel NEFF, fed the site's real operands: `prepare`
records the tensors NTT's op passes to the nkilib kernel (positional, then keyword: the NEFF's
`input0..inputN`) and writes them as `input<i>.npy` (bf16 as its 16-bit pattern) in the site's
operand cache; every job of the site passes them as ifmaps. The first profiled execution is
dropped (warm-up). Generated inputs would give the kernel garbage block tables / receive
counts; wall-clock timing of the op adds output allocation (H=4096 dense backward: 5.4-8.1 ms wall vs
4.31 ms device).

## Proxy

`proxy_site(scale)`: E/scale experts, T/scale tokens, so rows per expert (and per-block work) stay
the same while the unrolled block count drops ~scale x. MoE-128E-routed: 384 -> 48 blocks; the
backward compiles in ~50 s instead of ~25 min. Block tables are built on CPU in NTT's layout (NTT's
`indexed_flatten` needs T % 8192 == 0); `prepare` cross-checks them against NTT's builder on the
exact call.
