# Plugin: matmul_mxfp8 (nkilib)

## What it tunes

- nkilib `matmul_mxfp8` (the forward, and dX / dW under the default two-GEMM backward) and
  `matmul_mxfp8_backward` (fused dX + dW, when the config sets `fused_backward=True`). These are
  called by torchao's MXFP8 NKI ops (`neuron::*_nki`).
- The ops ask `nkilib.experimental.matmul_mxfp8.matmul_mxfp8_tuning` for each call's tiling:
  `resolve_matmul_mxfp8_configs(lhs, rhs, overlays=[json], **kw)` and
  `resolve_matmul_mxfp8_backward_configs(...)`.
- An overlay hit passes the tiling as explicit kernel arguments. A miss falls back to nkilib's
  `_AUTOTUNE_CACHE`, then its heuristic.
- torchtitan: `mxfp8_matmul_configs=<json>` carries the overlay to every MXFP8
  linear.

## Keys

`{eM}x{K}x{eN}_{lhs}[_kbyf]_{rhs}[_kbyf][_nodma]`
- `eM`/`eN`: the dims after LNC2 sharding.
- Method tokens name each operand's load path. `_kbyf` marks a K-by-F operand (backward), and
  `_nodma` the no-DMA-transpose 1x32 path.

| tokens | phase (recipe) |
|---|---|
| `dgt_fast_dgt_fast` | wrapX fast-DMA forward |
| `dgt_fast_pe_wrapx_kbyf` | wrapX dX |
| `pe_wrapx_kbyf_pe_wrapx_kbyf` | wrapX dW |
| `pe_1x32_pe_1x32` / `pe_1x32_pe_1x32_kbyf` / `pe_1x32_kbyf_pe_1x32_kbyf` | 1x32 fwd / fused dX / fused dW |
| `pe_1x32_prequant` | 1x32 with pre-quantized weight: forward and dX share these keys |
| `…_nodma` | 1x32 with `NkiKernelOptions(disable_dma_transpose=True)` |

Under the default **two-GEMM backward**, dX = op(dY, Wᵀ) and dW = op(dYᵀ, Xᵀ) both go through the
forward op on transposed copies, so their keys use the forward tokens (`pe_1x32_pe_1x32`,
`dgt_fast_dgt_fast`) at the backward shapes. The `_kbyf` tokens only appear with the fused
backward.

The key does **not** include `use_scale_packing`, output dtype or the backward phase pairing.
That's why the plugin replays the dumped kwargs instead of rebuilding them. torchao's prequant
path passes `use_scale_packing=False`. A sweep with packing on picked different winners on 5
of 6 keys, and one was 4.1x slower with packing off.

## Knobs (entry fields)

| field | meaning | legal / useful values |
|---|---|---|
| `tile_m` | M tile | 128 (every winner) |
| `tile_k` | K tile | 512. Below 512 on a fast-DMA operand gives **wrong output** (K=6400). |
| `tile_n` | N tile | multiples of 32 up to 1024. **Values that divide eN exactly** (320, 640, 800, 1024) won on ~half the keys; the stock generator only emits 128/256/512. On a wrapX K-by-F operand (`pe_wrapx…`, i.e. wrapX dX/dW) the load tile must be 128-aligned: `(tile_n × TILES_IN_LOAD_N) % 128 == 0`. So 160 × 16 and 320 × 6 compile, but 160 × 6 asserts (`NCC_INKI016`). |
| `TILES_IN_BLOCK_M/N/K` | tiles per block | balanced counts `ceil(T/nb)`, nb = 1..8 ±1 (e.g. 13 for 25 tiles, 14 for 40). BLOCK_K = K/tile_k (one K block) wins on short K. The kernel's rule is `BLOCK × tile ≤ 2 × dim` (per core); BLOCK_M 26 on M=3200 has won. SBUF is checked only empirically: on K-by-F dW, fp32 accumulator ≤ 192 KiB and staging ≤ 144 KiB per partition (`NCC_IBIR229` beyond that). Other kinds are only loosely bounded, so a few overflows still show up as `compile_fail`, at one ~10 s compile each. The bounds admit every config that ran in five earlier campaigns (4,154 configs). |
| `TILES_IN_LOAD_M/N` | tiles per DMA load | divisors of the block; reset to BLOCK when BLOCK changes, then search divisors. Odd values and LOAD_N 1/3 have won. |
| `spill_reload` | spill partial accumulators to HBM | True won 20/22. False wins when a single K block covers K. |
| `psum_copy_in_ratio` | fraction of K-block PSUM copy-ins | usually loses (up to 3.8x); try 0.25 only on `dgt_fast_dgt_fast` with BLOCK_K ≥ 2 |
| `strided_copy_swizzle_1x32_ratio` | fraction of 1x32 K-by-F BF16 tiles loaded by DMA copy + tensor-copy interleave instead of DMA transpose + PE transposes | dW keys only (`…_kbyf_…_kbyf`; F-by-K operands ignore it). The `ratios` stage tries 0.5 / 0.75 / 1.0 on the top 3. A fraction can beat both ends because PE and DVE are both ~90% busy: on a 14B-class prequant run 0.5 (QKV dW) and 0.75 (O-proj dW, −13% fused kernel) shipped; it lost 3–7% on the w1/w3/w2 dW winners. Never assume 1.0. |
| `tile_loop_order` | tile order inside a block | `mnk` (default, omitted from entries) or `nmk`. Needs an nkilib whose resolver passes it (and the fused backward per phase). On 1x32 prequant `nmk` never won a forward key (+4–13%) and tied on dW; the `neighbors` stage tries it as the `loop` move. `block_loop_order` is fixed at `mnk` by the kernel. |
| `TILES_IN_LOAD_K` | — | **never emit**: the resolver cannot pass it |

## Which operand loads can leave PE (1x32, pre-quantized weights)

With pre-quantized weights, every BF16 operand is an activation or gradient that the kernel swizzles
and quantizes itself. PE does those swizzles (fp32 transposes) on top of the matmul, and the kernels
run PE- and DVE-bound (~90% each in the profile).
- **K-by-F operands** (both operands of every fused dW phase): the tensor-copy loader moves the
  swizzle to DMA copies + ACT/DVE copies. `strided_copy_swizzle_1x32_ratio` picks the fraction.
- **F-by-K operands** (the activation of the forward, dY of dX): the swizzle needs a cross-partition
  move at 8-byte granularity (`dst[p, 4f+j] = x[f, 4p+j]`). No config moves it off PE:
  - a DMA-only copy of 8-byte runs ran at ~20 GB/s. On the hardware DGE it was 5–10x slower than the
    PE path at ratio 1.0, and neutral at best at 0.125. On the default DGE it also saturated GpSimd
    (software descriptor generation);
  - a DMA transpose can't take a stride-4 source (`NCC_IBIR177`, "DGE xbar transpose src columns must
    be consecutive"), though the CPU simulator accepts it.
  Don't spend tuning budget on forward/dX load paths; their levers are the tiling knobs.

## Where the engine time goes (1x32, pre-quantized weights)

16-layer profile, instruction ms per engine (8B-class dense decoder, TP4, seq 8192, shipped JSON; 14B-class similar):

| work | engine | note |
|---|---|---|
| MATMUL_MX + weight loads | PE | the useful work |
| PE swizzle of F-by-K activations (fp32 transposes) | PE | unavoidable (see above) |
| K-block running-sum add (`tensor_tensor` in `matmul_mxfp8_blocks`) | DVE | DVE's largest item (41–64 ms/16 L) whenever `TILES_IN_BLOCK_K` < K tiles |
| quantize (`quantize_mx`) | DVE | fixed |
| output / PE-swizzle PSUM drains, tensor-copy swizzle | split ACT/DVE/Pool by the compiler | |

Tested on device (all lose or tie, so don't re-try them):
- **Pinning the tensor-copy swizzle, PE drains or output drains** to one engine: ACT +0.6%,
  GpSimd +2% step. The compiler's own split is better.
- **`psum_copy_in_ratio` 1.0 on every key**: +6% (doubles PSUM traffic). The `ratios` stage tries 0.5/1.0 on
  1x32 keys with more than one K block; it lost or tied standalone everywhere on a 14B-class run.
- **The running-sum add as ACT copy + GpSimd add**: +18% (GpSimd elementwise throughput is too low).
- **`strided_copy_swizzle_1x32_ratio` 1.0 on every K-by-F key** (verified active in the profile):
  −0.7% step on a 14B-class run, neutral on 32B-class.

The lever left for DVE is the tiling itself: a `TILES_IN_BLOCK_K` that covers K removes the running-sum adds,
bounded by SBUF. That is already in the search.

## Fused backward

`matmul_mxfp8_backward` runs dX then dW in one kernel. It is opt-in
(`NkiKernelOptions(fused_backward=True)`; the torchtitan-neuron pre-quantized recipes set it). It
requires K % 128 == 0, and it is not the default because it fails some TP layouts and costs MFU
under FSDP2, so tune whichever backward the run's config selects. Phase winners chosen in
isolation don't always combine:
- On QKV wrapX, the best dX plus the best dW gave 1,341 µs, while the tuned dW alone gave
  1,231 µs.
- One tuned dX plus the default dW failed to compile (`NCC_ILMM003`), though each phase
  compiled alone.

The `fused` stage measures top-k × top-k pairs inside the real fused kernel and picks the pair.
When a forward key and a prequant dX key are the same key, `emit` weights them by calls/step (a 1x32 prequant forward key is also the fused backward dX key of the transposed linear).

## Operand synthesis

- BF16 operands: random normal at the dumped shape.
- Pre-quantized weights: the fp8 data + e8m0 scales come from quantizing a random BF16 weight
  with the same op the framework uses (`torch.ops.neuron.quantize_mx_nki`, k_by_f variant for
  the dgrad encoding). The plugin asserts the result shapes equal the dump's.
- The reference is an fp32 CPU matmul in the call's orientation, validated against the
  default config on the baseline run.

## Framework recipes: torchtitan

How the tuned file reaches the kernels (`mxfp8_matmul_configs` is a `Trainer.Config` field, so
every recipe takes the flag):

```
--mxfp8_matmul_configs <json>
  └─ Trainer: set_mxfp8_tuned_configs() writes the path into every MXFP8 linear's Config
     (NeuronMXFP8FusedLinear, and the pre-quantized NeuronMXFP8Linear); logs
     "MXFP8 tuned matmul configs from <json> on <N> linears"
      └─ torchao neuron_fused_mx_linear / _PrequantMM (tuned_configs=<json>)
          └─ neuron::*_nki ops (tuned_configs=<json>)
              └─ resolve_matmul_mxfp8_configs: hit → explicit tiling; miss → the kernel's own tiling
```

The kernels come from the training config's `MXFP8LinearConverter.Config`, never from env vars:

| recipe | converter config (torchao `neuron_mxfp8`) | torchtitan-neuron recipe suffix |
|---|---|---|
| NKI 1x32, two-GEMM backward (default) | no `backend_options` | `*_mxfp8` |
| NKI wrapX (always fast-DMA transpose) | `NeuronMXFP8BackendOptions(nki=NkiKernelOptions(quant_scheme=QuantScheme.WRAPX))` | `*_mxfp8_wrapx` |
| pre-quantized weights, fused backward | `prequantize_weights=True` (or `"before_gather"`), `backend_options=NeuronMXFP8BackendOptions(nki=NkiKernelOptions(fused_backward=True))` | `*_mxfp8_wprequant` |
| 1x32 without the DMA transpose | `NkiKernelOptions(disable_dma_transpose=True)` (not with wrapX) | — |
| MLIR lowering | `NeuronMXFP8BackendOptions(lowering=NeuronLowering.MLIR)`: **not tunable** (no resolver calls) | `*_mxfp8_mlir` |

Setting a removed kernel env var (`MXLINEAR_FUSED_NKI`, `MXLINEAR_FUSED_MODE`,
`MXFP8_NKI_FUSED_BWD`, `MXFP8_NKI_1X32`, `MXFP8_NKI_FAST_DMA_TRANSPOSE`, `MXFP8_NKI_SPILL_RELOAD`)
makes torchao raise at import on trn3; `kct.py doctor` checks the shell for them.

For every run: clear the compile caches (`/tmp/neff_cache /tmp/local_cache /tmp/hlo_cache
/var/tmp/neuron-compile-cache /var/tmp/nki-intermediate-cache /tmp/nki-intermediate-cache`) and set
`NKI_ENABLE_TRACE_CACHE=0 MXFP8_NKI_TUNED_CONFIGS_LOG=1`.

| run | torchtitan |
|---|---|
| capture | the unchanged config with `MXFP8_NKI_TUNED_CONFIGS_DUMP=<dir>/dump.jsonl`; at ~20 steps it doubles as baseline 1 |
| A/B | 20 steps, same fixed seed (`--debug.seed <n>` on every run: unseeded runs start from different weights, so loss steps 1–3 can't be compared), with and without `--mxfp8_matmul_configs <json>`; step time, sd, MFU, loss and hits from `titan.log` with `scripts/titan_ab.py` (mean of the step-to-step timestamp deltas over steps 10–20) |
| profile | the model cut to 16 layers (wrapper below), `--training.steps=8`, `--dump_folder=<run dir>`, `--profiler.enable_profiling` (a bare flag: `=True` is rejected), `--profiler.save_traces_folder=profile_traces`, `--profiler.profile_freq=6`, `--profiler.profiler_warmup=2`, `--profiler.profiler_active=1`, plus the variant's `--mxfp8_matmul_configs` (none for the baseline variant); env `NEURON_PROFILE_DEVICE=1 NEURON_RT_PROFILE_BUF_INSTRUCTION_MB=512 NEURON_RT_PROFILE_BUF_EVENT_MB=256 NEURON_RT_PROFILE_BUF_DMA_MB=512`. Traces land in `<run dir>/profile_traces/<host>_pid_<pid>/<id>/`; `<session>` is the dir holding `profile_nc_*_session_*.ntff` (`dirname $(find <run dir> -name 'profile_nc_*_session_*.ntff' | head -1)`). torchtitan keeps the NEFFs in `profile_traces/neffs/`, outside the session dir, so link them in first: `find <run dir> -path '*profile_traces/neffs/*.neff' -exec ln -sf {} <session>/ \;`; then export with `neuron-explorer view -d <session> --output-format parquet --output-file <dir>` |

Profile notes:
- **The `NEURON_RT_PROFILE_BUF_*` sizes are required.** With the default buffers the trace stops
  partway without an error, typically before the backward; check that the export has backward
  kernels before using it.
- **More than one session.** A launcher's profile pass can write a second `<session>` dir, and
  `find … | head -1` may pick the one that won't export. List the `profile_nc_*_session_*.ntff`
  dirs, export the one holding the profiled step (session 0), and check its kernel count.
- **Small models: profile all layers.** The 16-layer cut only keeps large models' exports small; a
  full 36-layer 4B-class profile exported fine, and it needs no wrapper.

The 16-layer cut has no CLI flag. Put a wrapper module on `PYTHONPATH` and run it as
`MODULE=<pkg> CONFIG=<name>_16l` (an empty `<pkg>/__init__.py` plus `<pkg>/config_registry.py`):

```python
from <recipe module>.config_registry import <recipe> as _base

def <recipe>_16l():
    c = _base()
    c.model_spec.model.layers = c.model_spec.model.layers[:16]
    return c
```

Very short cuts can fail to compile on large models (6 layers hit NCC_EBVF030 on one); 16 layers
has worked on every model tried. The trainer fails fast if the JSON path doesn't exist.

## Priors

Lessons that held on every model tried (`validation.md` has the measured runs):

- **Built-in cache entries are seeds, not tuned values.** They are often several percent slower than
  a tuned map for the run's shapes, and many shapes have none. Measure them as candidates.
- **Exact-divisor `tile_n` and balanced `BLOCK_M` are the main levers.** Check the
  checkpoint (`rank --tried`) shows them tried on the high-weight keys before finals.
- **wrapX forward keys and the QKV fused backward often lose in the graph** even when they win
  standalone. Choose them in-graph (SKILL.md Step 6), and expect `emit` alone to realise only part of
  its predicted wrapX saving.
- **In-graph winners are often the standalone rank-2 or rank-3 maps**, not rank 1. Profile
  base + v1–v3.
- **FAC reuses the SAC JSON.** Activation checkpointing doesn't change the keys.
- **Two-GEMM 1x32: one big M load loses in the graph.** A map with `TILES_IN_LOAD_M ==
  TILES_IN_BLOCK_M` was up to 1.7x slower in-graph than its half-`LOAD_M` twin, even when the two
  were 0.2% apart standalone (14B-class run: 530 vs 895 µs on the MLP up-projection key, which is also w2 dX; 193 vs 315 µs
  on the output projection's dX/dW). Among near-tied finals, prefer the smaller `LOAD_M`.
- **If a fused site loses in the graph, revert only its dW key** when its dX key is shared with a
  forward key that improved.

## Pitfalls

- Turn the NKI trace cache off (`NKI_ENABLE_TRACE_CACHE=0`). It keys on arguments only, so it
  serves a dW kernel to a dX job of the same operand shapes and ignores closure-captured
  tilings. This is a silent wrong result.
- LNC2 profiles contain both physical cores; filter by `pcore_idx` before counting.
