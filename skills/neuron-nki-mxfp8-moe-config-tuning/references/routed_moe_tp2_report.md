# MoE-128E-routed TP2 MXFP8 routed-MoE tuning: −30.7% step time (2026-11-06)

**Model/config:** MoE-128E-routed (128 experts, top-8, hidden 2048, expert FFN 768, routed: all experts on
every rank; label defined in `validation.md`), SAC, TP2, FSDP32, EP1, uBS2, GBS64, SimpleFSDP, torch.compile, MXFP8 1x32
routed experts (NKI), one trn3 node, neuronx-cc 2.0.427162.

## Result

| | step time (mean steps 10-20) | MFU | loss, step 1 |
|---|---|---|---|
| Untuned | 5.828 s | 3.11% | 12.40439 |
| **Tuned** | **4.038 s** (repeat 4.035 s) | **4.49%** | 12.40430 |
| | **−30.7%, 1.44x** | | Δ 1e-5 relative |

Confirmation runs on one instance:
- **Repeatability:** three tuned runs (original, repeat, and an attention-cache variant) agree within 0.01 s.
- **Control:** NTT with the new features but no tuning JSON gives 5.827 s, the same as the untuned baseline. At the time, in-place weights were an opt-in tuning field; NTT now enables them by default for routed 1x32, so an untuned run with that default is not this control (not yet measured).

## How: step by step

| # | Change | Kind | s/step | vs untuned |
|---|---|---|---|---|
| 0 | Untuned (NTT picks block size B=256) | | 5.828 | |
| 1 | This skill's tuning of the MoE backward + forward kernels at B=256 | config only | 4.461 | −23.4% |
| 2 | Block size B=512 (`routed_block_size`), B=256 winners re-keyed as seeds | config (needs an NTT with `routed_block_size`) | 4.428 | −24.0% |
| 3 | Weights in place: forward kernel reads the expert weights in parameter layout | code (NTT, now the default) | 4.205 | −27.8% |
| 4 | Re-tune bwd phases 1/2/4 and fwd gate_up under the new weight layout | config only | **4.038** | **−30.7%** |

### 1. Kernel-config tuning (no code change)
This skill (`neuron-nki-mxfp8-moe-config-tuning`) runs a staged search over the routed MoE kernels' block tilings:
1. **Capture** the real kernel calls from a 3-step training run.
2. **Search** the stages in order: baseline, stock, seeds, neighbors, finals. Each stage holds the others at the current best.
3. **Time** each candidate by profiling its NEFF with the real operands.
4. **Gate** every winner on correctness: it must match the default kernel (cosine ≥ 0.9995) and an fp32 golden.

Results per exact call:
- **Backward:** 54.5 → 25.1 ms (−53.9%).
- **Forward:** 6.9 → 6.4 ms (−7.5%).

That alone gave **−23.4% end to end**.

### 2. Block size (manual override, newly exposed)
The routed block size B is not a kernel tiling. NTT picks it with a heuristic (half of a balanced expert's rows = 256 here). Standalone, untuned:

| B | fwd | bwd | sum |
|---|---|---|---|
| 256 | 7.74 ms | 25.74 ms | 33.48 ms |
| **512** | 5.61 ms | 21.00 ms | **26.61 ms (−20.5%)** |
| 1024 | 6.62 ms | 21.86 ms | 28.48 ms |

Larger blocks amortize each block's weight load, transpose and quantize over more rows.
- **Untuned at B=512:** −7.8% e2e.
- **Tuned at B=512:** −24.0%, only slightly better than tuned B=256.

The kernels had stopped being the bottleneck, so a device profile came next.

### 3. Profile-driven code change: read the weights in place
A device profile of the training run (SKILL.md Step 4e) was analyzed with `scripts/ingraph_moe.py`, which attributes in-graph time per kernel family. The largest item in the forward graph was not a kernel:
- **What:** compiler transposes (`neuronxcc/private_nkl/transpose.py` on `transpose(all-gather)`).
- **Cost:** 27% of the forward graph, about 6.6 ms per layer, again in the SAC recompute.
- **Cause:** NTT stores expert weights in the backward's layout and permuted every FSDP-gathered weight into the forward kernel's layout every layer.

The forward kernel can already read K_BY_F weights. NTT now always passes the parameters straight through for routed 1x32 (an opt-in tuning field during the experiment):
- **Kernel cost:** +0.5 ms/layer.
- **Transposes removed:** −6.6 ms/layer.
- **End to end:** −0.22 s/step.

### 4. Re-tune under the new layout
The new weight layout moves the best tilings, so the affected phases were searched again. The forward gate_up winner went from m4n3k4 to m4n3k2, and the backward phases 1, 2 and 4 got M=4 tilings. This gained another −0.17 s/step.

Final JSON (`examples/moe-128e-routed_tp2_sac_b512_inplace.ntt.json`):
- **Forward:** `routed_block_size: 512`, gate_up m4n3k2 (weights in place is NTT's default).
- **Backward** (tile names abbreviated m/n/k):

  | phase | tiling | tile_n | other |
  |---|---|---|---|
  | 1 | m4n1k4 | 192 | |
  | 2 | m4n2k1 | 512 | |
  | 3 | m8n2k1 | 384 | tile_k 256, scale packing off, DMA transpose |
  | 4 | m4n2k1 | 512 | |

## NTT features used
- The forward tuning field `routed_block_size`, and routed 1x32 always reading the expert weights in place (K_BY_F weight load in nkilib). The block-size lookup inside the traced op is wrapped in `torch.compiler.assume_constant_result`, because Dynamo cannot trace `json`. NTT with these features but no tuning JSON ran 5.827 s vs 5.828 s; that run predates the always-on change, which was then a tuning field.

## What didn't help
| Tried | Result |
|---|---|
| Pre-quantized weights + same JSON | 4.806 s (worse than plain NKI tuned) |
| Tuning the dense attention linears | ~2.5% of the forward graph, about 1% potential |
| A B=512 JSON tuned for TP4 | forward gate_up worse at I_TP=384 |
| Attention-kernel cache | 4.045 s, neutral |

## Lessons folded into this skill
- **Step 4d:** keep NTT's default block size, since the real token distribution is unknown at tuning time. This run's B=512 was a manual override; set one only if you know the routing, then capture and campaign at that B.
- **Step 4d2:** check the in-graph profile for weight transposes (routed 1x32: removed in current NTT).
- **Step 4e:** profile the tuned step with `scripts/ingraph_moe.py` and spend effort on the critical path.
- **Gotchas:** compare loss only between runs with the same init (checkpoint vs random init); run one driver per instance.
- **Data:** `validation.md` has every run; the final JSON is `examples/moe-128e-routed_tp2_sac_b512_inplace.ntt.json`.
