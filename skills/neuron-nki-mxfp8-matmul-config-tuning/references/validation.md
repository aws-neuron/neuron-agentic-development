# Validation

Measured end-to-end results, kept as evidence for the rules in SKILL.md. Nothing here is an
instruction. All runs: Trn3, the training environment's compiler, fused MXFP8 backward (`NkiKernelOptions(fused_backward=True)`; most runs predate config-based kernel selection) unless the cell says two-GEMM (the default backward), step time = mean
of steps 10–20 against bracketing same-host baselines. E = `emit` (standalone finals), G =
`ingraph` (in-graph selection).

## Step time vs baseline

| model (traits), parallelism | cell | E | G | shipped |
|---|---|---|---|---|
| dense decoder, 64 layers, hidden 5120, GQA (32B class), TP4 × FSDP16 | uBS2 SAC, 1x32 + prequant | −0.5% | **−4.6%** | G |
| dense decoder, 64 layers, hidden 5120, GQA (32B class), TP4 × FSDP16 | uBS2 SAC, wrapX | +0.9% | **−3.1%** | G |
| dense decoder, 32 layers, hidden 4096, GQA (8B class), TP4 × FSDP16 | uBS1/2 SAC, 1x32 + prequant | **−5.0% / −6.6%** | −4.8% / −6.0% | E |
| dense decoder, 32 layers, hidden 4096, GQA (8B class), TP4 × FSDP16 | uBS1/2 SAC, wrapX | −1.2% / −6.1% | **−4.3%** / −6.7% | G (+ one swap: −7.4%) |
| dense decoder, 32 layers, hidden 4096, GQA (8B class), TP4 × FSDP16 | FAC, all four cells | – | – | the SAC JSON: −5.0% to −7.3% |
| dense decoder, 36 layers, hidden 2560, GQA (4B class), TP4 × FSDP16 | uBS2 SAC, 1x32 + prequant | **−7.4% / −5.3%** | −6.9% / −3.5% | E (two fresh-agent runs) |
| dense decoder, 36 layers, hidden 2560, GQA (4B class), TP4 × FSDP16 | uBS2 SAC, wrapX | −2.5% / −3.0% | −5.9% / **−8.5%** | whole variant + swap −6.8% / G −8.5% (two runs) |
| dense decoder, 36 layers, hidden 2560, GQA (4B class), TP4 × FSDP16 | uBS2 SAC, 1x32 two-GEMM | **−5.0%** | – | E (setup + E only) |
| dense decoder, 40 layers, hidden 5120, GQA (14B class), TP4 × FSDP16 | uBS1 FAC, 1x32 two-GEMM | −13.7% | −13.3% | **E + one swap from G: −14.0%** (MFU 11.07 → 12.87%) |

Every tuned key hit in every run, and loss steps 1–3 stayed within 2.7e-4 of baseline. The 8B- and
4B-class rows were run by fresh agents working from the skill files alone. Tuning took 23–40 min
per (recipe, local batch) for 8 sites, about 1,200–1,450 measurements; the 14B-class two-GEMM run
took 26 busy min for 10 sites and 1,402 measurements.

The 14B-class two-GEMM run: defaults were 20–57% slower than the tuned maps standalone, so most of
the gain was already in E, and E realised 110% of its predicted saving (full AC re-runs the forward
kernels, which `emit` doesn't count). G and the whole variants were all within 0.5% of E on step time.

### Pre-quantized weights (1x32, fused backward), 2026-11, neuronx-cc 2.0.427162

Campaigns seeded with the previously shipped JSON where one existed:

| model | cell | E | G | shipped |
|---|---|---|---|---|
| 14B-class dense, TP4 × FSDP16 | uBS1 FAC | = seed JSON (1.1125 vs 1.110 s) | — | the seed |
| 32B-class dense, TP4 × FSDP16 | uBS1 FAC | −1.4% (predicted −2.4%) | −0.9% | E |
| 8B-class dense, TP4 × FSDP16 | uBS1 SAC, seq 8192 | = seed JSON (+0.4%) | — | the seed |
| 32B-class dense, TP4 × FSDP16 | uBS2 SAC | −1.4% (predicted −4.2%) | see campaign | E |

- **Prequant keys converge fast.** A seed JSON from an earlier campaign on another compiler was
  already optimal in-graph. If the seed's standalone finals are within ~1% of the winner, A/B the seed first.
- **The 32B uBS1 w1/w3 forward key (also w2 dX) ran 1.7x slower in-graph than its default**
  (1,049 vs 621 µs) while equal standalone. G reverted it but lost to E on step time under FAC,
  so the per-kernel in-graph reading mis-ranked it there. The step decides.
- **Fractional `strided_copy_swizzle_1x32_ratio` wins standalone on some dW keys** (0.5 and 0.75 shipped
  in a 14B-class E), but the in-graph effect was within noise. Kernels on these runs are PE- and DVE-bound
  (~90% each).
- **Check the ops around the NKI calls.** On an 8B-class dense decoder with interleaved-pair
  (complex) RoPE, the RoPE re-interleave after the MXFP8 QKV matmul cost ~8 ms per layer in the
  forward (element-granular DMA on one queue) vs ~0.5 ms in BF16, which ate most of the kernel gain.
  With half-split (rotate-half) RoPE the same tuned kernels gave 1.47x instead of 1.10x. Diff
  per-source instruction time against the BF16 profile before buying more tuning rounds.
- **What's left after tuning is not the kernels.** On these runs the step is 24–39% matmul kernels.
  Exposed FSDP collectives grow under MXFP8 (fp32 grad reduce-scatter, separately gathered scales), and
  compiler layout copies around the NKI calls cost up to ~9%. Hand those to the e2e analysis before
  buying more tuning rounds.

## Evidence behind the rules

- **Search converges at the default plan.** A max-effort campaign (every neighbor round, caps ×3)
  predicted the same saving as the default plan.
- **Standalone → in-graph transfer is the gap.** E realised 83–97% of its predicted saving on
  1x32 + prequant in two models but only 9–69% elsewhere; with G, 60–100%.
- **Profile ≥ 3 variants.** Several in-graph winners were the v2 or v3 map; base + v1 alone left
  about a point of step time behind.
- **The step decides.** In-graph per-kernel times can mis-rank a component: reverting a kernel
  that read slower in-graph made the step slower, and swaps between E and G gained up to ~1 point.
- **Whole variants can beat G**, and a whole variant's graph time tracked step time within
  ~½ point.
- **Graphs can be off the critical path.** A forward graph's time stayed flat while its matmul time
  rose, so forward kernel picks mattered less than backward ones.

## Release validation (2026-11-11): two fresh campaigns with the released scripts

Each campaign ran SKILL.md Steps 1-5 as released, on one trn3 node with the training image (neuronx-cc
2.0.428545). Before each one, `setup_env.sh --dry-run` and `doctor` passed with nothing to install.
The campaign steps were capture, manifest, the stages, finals and emit (about 40 min each). Step times
come from `titan_ab.py` (mean of steps 10-20), with untuned runs bracketing the tuned one.

**14B-class dense, TP4 x FSDP16 SimpleFSDP, full AC, uBS1, 1x32 pre-quantized weights + fused backward.**
None of its 10 keys has a built-in cache entry. Standalone, the campaign gained 21-41% per site, for a
predicted 123 ms/step.

| run | s/step | vs untuned |
|---|---|---|
| untuned (`{}`), before | 1.2671 | |
| **E (this campaign's tuned.json)** | **1.0935** | **-13.7% (1.159x)**, 10/10 keys hit |
| untuned (`{}`), after | 1.2675 | |
| a JSON from earlier campaigns of the same config | 1.0917 | -13.9% |

- The untuned runs are bit-identical to each other.
- E's loss steps 1-2 are within 1.1e-5 of untuned; step 3 is 6.0e-4 off. That is the fp32 K-accumulation
  reorder of the new blockings: the earlier campaigns' JSON shows 5.4e-4. Both are above the 5e-4 gate,
  so the loss gate needs judgement here. A deterministic baseline (both untuned runs identical) shows
  the gap is the reorder, not noise.
- The realised saving (174 ms) is 141% of the predicted saving. Under full AC, the dump doesn't see the
  forward recompute (Step 6.1).

**32B-class dense, TP4 x FSDP16 SimpleFSDP, SAC, uBS2, 1x32 pre-quantized weights + fused backward.** All 10
keys already have a built-in cache entry (see Gotchas: "The baseline may already be tuned"). Standalone,
the campaign gained 4.7-23.6% per site over the built-ins, for a predicted 130 ms/step. In-graph:

| run | s/step | vs untuned |
|---|---|---|
| untuned (built-ins), before | 3.0901 | |
| E | 3.1265 | **+1.2%**, 10/10 keys hit |
| untuned (built-ins), after | 3.0873 | |

E is slower than its baselines, so Step 6.3 does not ship it. The built-in entries stay, and in-graph
selection (G) is the next step. On this config, the standalone ranking over already-tuned entries does
not carry into the graph. The BF16 run of the same layout is 5.179 s/step, so MXFP8 with the built-ins
is 1.68x.
