# Sample: frozen Step 6 campaign (dense decoder, wrapX)

A real tuning campaign, frozen after the device work, so Step 6 (in-graph selection and step-time
arbitration) can be run end to end on any machine, with no Trainium device and no nkilib. Use it to
learn the workflow or to check an install: every command below is deterministic.

The model: dense decoder, 36 layers, hidden 2560, GQA (4B class). Run: TP4 × FSDP16 on one Trn3
instance, local batch 2, seq 4096, selective activation checkpointing, wrapX fast-DMA MXFP8 with the
fused backward (today's config: `NkiKernelOptions(quant_scheme=QuantScheme.WRAPX, fused_backward=True)`;
the campaign predates config-based kernel selection and used the equivalent env flags). Eight sites: four
forward `matmul_mxfp8` (s00–s03) and four fused `matmul_mxfp8_backward` (s05, s07, s09, s11).

| file | what it is |
|---|---|
| `manifest.json.gz` | `kct.py manifest` output for the run's call dump |
| `results.jsonl.gz` | the campaign's `baseline` and `finals` measurements (3 reps each) |
| `tuned.json` | E: the `emit` JSON (regenerating it needs nkilib) |
| `ingraph/T.csv` | `ingraph_times.py` output: per-site in-graph kernel times from 16-layer device profiles of base, v1, v2, v3, v1-p0def and v1-p1def |
| `ab/<candidate>/titan_log.txt` | the A/B training runs (20 steps), trimmed to the lines `titan_ab.py` reads: two bracketing baselines, E, G, the whole variant v3 (3 runs) and two swaps from v3 |

## Walkthrough

```bash
S=<skill>/scripts; cp -r <skill>/samples/dense-decoder-4b-wrapx work && cd work
K="python3 $S/kct.py"; M=manifest.json.gz; R=results.jsonl.gz
$K rank --manifest $M --results $R                                    # finals medians per site
$K variants --manifest $M --results $R --top 3 --phase-default --out-dir variants/
$K ingraph --manifest $M --variants variants/variants.json --times ingraph/T.csv --out tuned_ingraph.json
python3 $S/titan_ab.py ab/E/titan_log.txt ab/G/titan_log.txt ab/v3*/titan_log.txt \
    --baseline ab/baseline_1/titan_log.txt ab/baseline_2/titan_log.txt
$K swaps --manifest $M --base variants/v3.json --other tuned_ingraph.json --out-dir swaps_v3/
```

## Expected results

- `variants`: 6 variants (base, v1, v2, v3, v1-p0def, v1-p1def).
- `ingraph` (G): ships s00, s03, s05, s07, s09 and keeps s01, s02, s11 at default:
  8 keys, predicted saving **44.8 ms** per training step.
- `titan_ab.py` (step time, mean of steps 10–20, against the baseline mean of 0.8333 s):

  | candidate | step | vs baseline |
  |---|---|---|
  | E | 0.8121 s | −2.5% |
  | G | 0.7845 s | −5.9% |
  | v3 (3 runs) | 0.7799 / 0.7770 / 0.7792 s | −6.4% / −6.8% / −6.5% |
  | v3 + swap s02 (2 runs) | 0.7765 / 0.7763 s | −6.8% / −6.8% |
  | v3 + swap s11 | 0.7875 s | −5.5% |

  Every tuned key hits, and loss steps 1–3 stay within 1.1e-4 of the baseline.
- Decision (SKILL.md Step 6.3): the whole variant v3 beats G, so v3 is the base; `swaps` from v3
  against G gives 6 components. Of the two A/B'd, swap s02 is fastest in both repeats
  (mean 0.7764 s vs v3's 0.7787 s). **Ship `swaps_v3/swap_s02.json`: −6.8% step time, MFU
  12.25% → 13.16%.** The training config out is the run's command plus
  `--mxfp8_matmul_configs <path>/swap_s02.json`.

E realised only 24% of its predicted saving here, a typical wrapX outcome (`references/matmul-mxfp8.md`,
Pitfalls): the in-graph stage is where this campaign's gain came from.
