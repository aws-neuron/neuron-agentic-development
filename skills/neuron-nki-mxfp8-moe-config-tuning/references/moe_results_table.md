# SimpleFSDP MoE MXFP8 configs: untuned vs tuned, same node (2026-11-08/09)

Model labels: `validation.md`; configs and JSONs: `examples/README.md`.

One tuning per (model, weight variant) from a default (learned) routing capture, used for both routing rows.
SimpleFSDP + torch.compile MXFP8 NKI configs, bf16-weight and pre-quantized; neuronx-cc 2.0.428545, nki 0.8.0b1,
the installed nkilib with newer MoE dirs overlaid, random init seed 42, compile caches cleared per run. Step = mean of steps 6..N; MFU = torchtitan mfu(%) mean. Balanced =
`--debug.moe_force_load_balance`.

| model | steps | routing | MXFP8 bf16w step | bf16w MFU | MXFP8 prequant step | prequant MFU |
|---|---|---|---|---|---|---|
| MoE-128E-dense-EP, 6 layers, EP64 TP4 | 50 | default | 1.439 -> 0.877 s (-39.1%) | 1.60 -> 2.62% | 1.275 -> 0.850 s (-33.3%)* | 1.80 -> 2.70% |
| | | balanced | 0.509 -> 0.436 s (-14.3%) | 4.52 -> 5.27% | 0.494 -> 0.436 s (-11.9%)* | 4.65 -> 5.28% |
| MoE-128E-routed TP4 | 50 | default | 5.142 -> 4.700 s (-8.6%) | 3.52 -> 3.86% | 5.761 -> 4.892 s (-15.1%) | 3.15 -> 3.70% |
| | | balanced | 4.882 -> 4.489 s (-8.1%) | 3.71 -> 4.04% | 5.517 -> 4.599 s (-16.6%) | 3.28 -> 3.94% |
| MoE-32E-biased-swish TP2 | 20 | default | 5.465 -> 4.238 s (-22.5%) | 3.14 -> 4.05% | - | - |
| | | balanced | 4.848 -> 4.024 s (-17.0%) | 3.54 -> 4.27% | - | - |
| MoE-64E-shared TP4 | 20 | default | 3.032 -> 2.239 s (-26.2%) | 3.88 -> 5.26% | 3.429 -> 2.179 s (-36.5%) | 3.43 -> 5.40% |
| | | balanced | 2.799 -> 2.107 s (-24.7%) | 4.20 -> 5.59% | 3.161 -> 2.053 s (-35.1%) | 3.72 -> 5.74% |

\* MoE-128E-dense-EP prequant pre-quantizes the dense linears' weights only; the neuron_ep experts run the
bf16-weight kernels, so one MoE JSON serves both columns.

Every tuned train.log shows `tuned by <json>` and `tuned entries used` for each tuned phase; loss steps 1-3 match
untuned to <= 4e-4 relative. Untuned numbers depend on the launcher (seed checkpoint, image, tokenizer):
compare untuned vs tuned within this table.

## Per-call kernel time, default -> tuned (exact call, finals medians, us)
| model / variant | block rows | forward | backward |
|---|---|---|---|
| MoE-128E-dense-EP (balanced count / full count) | 4096 | 1538 -> 946 / 13830 -> 6847 | 12386 -> 2790 / 101366 -> 26903 |
| MoE-128E-routed TP4 bf16w | 512 | 8937 (default kept) | 49019 -> 26508 |
| MoE-128E-routed TP4 prequant | 512 | 10848 -> 9669 | 50067 -> 28263 |
| MoE-32E-biased-swish TP2 | 512 | 11820 -> 10520 | 99100 -> 58660 |
| MoE-64E-shared TP4 bf16w | 1024 | 7729 -> 7533 | 51379 -> 22328 |
| MoE-64E-shared TP4 prequant | 1024 | 8188 -> 8099 | 67630 -> 21854 |

## Notes
- MoE-128E-routed and MoE-32E-biased-swish store expert weights backward-natural, so their backward weights
  are read F_BY_K in training; the first MoE-128E-routed bf16w backward search
  (replayed K_BY_F, the old plugin behaviour) was discarded and re-run with the captured layout.
- MoE-128E-dense-EP: random-init routing collapses onto a few experts (full-capacity calls dominate the default row); a
  `cross` finals round moved the backward from the prior JSON (bwd full count 34744 us) to 26903 us. Emit needed
  the choose() fix (4 dense count sites share the @4096 keys).
- MoE-32E-biased-swish: `--proxy 4` (32 experts); learned routing kept 90-93 of 96 blocks live (64 if perfectly balanced).
- Forced vs learned routing (MoE-128E-routed TP2/TP4 pre-quantized, 2026-11-08): the two routings' winners are
  interchangeable within 0.2% (TP4) or rank the same on both (TP2), so tuning once on learned routing is enough.
- JSONs shipped in `examples/`: `moe-128e-dense-ep64_tp4_1x32` (both MoE-128E-dense-EP columns),
  `moe-32e-biased-swish_tp2_bf16w` and `moe-64e-shared_tp4_bf16w`. The other columns' JSONs are not shipped;
  routed JSONs with their campaigns are the eval cases (`evals/neuron-nki-mxfp8-moe-config-tuning`).
