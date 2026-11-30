# Method: staged, budgeted config search

## Why staged

A kernel's config space is large. matmul_mxfp8's stock candidate generator yields ~200–700
configs per key once ratio knobs are crossed in; for one 22-key run that's
16,129 items, days on one box. The winners are also often *outside* the stock space. Spend
the budget where it pays:

| stage | items for ~20 keys | measured contribution |
|---|---|---|
| baseline (3 reps) | ~50 | reference |
| stock: ~20–24 configs/key × both buffering modes, ratios off | ~900 | +14% (20/key) to +18% (48/key) |
| neighbors round 1 (≤36/key, top 3) | ~800 | +5% |
| neighbors round 2 (≤16/key) | ~350 | +1.5% |
| neighbors round 3+, only keys still gaining ≥1% | ~150 | +0.3% |
| ratios on the top 3 | ≤100 | wins on 1–3 keys |
| fused pairs (backward ops) | ~200 | fixes per-phase picks that don't combine |
| finals (top 4 + baseline, 3 reps) | ~300 | changes 5–11 of 22 picks |

From three campaigns on the same 22 matmul_mxfp8 keys (2026-10):
- Random search and joint two-parameter grids found nothing (628 items).
- Capped even subsamples of the stock list (cap 16–32) left 0–29% per key.

## Budget and weighting

- Write down hours and items before starting. Rates on one trn3 box with 16 parallel pinned
  jobs: 15–35 items/min. The rate is bound by host-side work per item (operand build, CPU
  reference), so cache operands and references per site.
- Weight each site by its calls/step (manifest) × its baseline time. The few largest sites (MLP
  projections in a transformer) are usually ~70% of the time. Give them extra neighbor rounds.
  In one validation run, the whole remaining gap to the best campaign sat on the three
  highest-weight keys.

Standalone search converges at this plan's budget. A max-effort campaign (all neighbor rounds,
caps ×3, 1,847 measurements) predicted the same saving as the default plan
(76.0 vs 76.1 ms/step). Further gains come from in-graph selection and step-time arbitration
(SKILL.md Step 6), not from more standalone rounds.

## Stop rules

- Per key: stop when a neighbor round improves it by < 1% (same-session noise ≈ 0.6–1%).
- Per campaign: stop at the budget, or when no key improved by ≥ 1% in the last round.

## Noise

- Single samples range from +5% to +200% high, and some configs measure bimodally (one
  existing entry read either 381 or 1,375 µs). A single fast sample is a winner's-curse
  estimate.
- Screening: 1 warm sample per config is enough on trn3, because the engine drops the first
  profiled execution. Finals: the median of ≥ 3 interleaved reps (rep-major order).
- Re-measure the baseline in the same session as the finals. Never compare across sessions,
  boxes or images.

## Failure handling

| status | meaning | action |
|---|---|---|
| `compile_fail` | config illegal for this shape: SBUF overflow `NCC_IBIR229`, a kernel assert `NCC_INKI016` | result; never retry. `rank` groups failures by `err_code`. |
| `wrong_output` | config compiles but is numerically wrong | result; the config is banned for that key |
| `run_fail` | runtime error on a legal-looking config | inspect once, then treat as a result |
| `infra_fail` | device lock, host fault, capture failure | re-queue; never count as tried |

## Judgement points for the agent

- After `stock`, read one or two sites' profiles to decide which knob families the neighbor
  round should favour:
  - DMA bytes vs bandwidth, PE busy vs MX throughput, Vector time on accumulation adds
    (`/neuron-nki-profile-querying` bounds).
  - Classifier labels ("DMA-bound", "compute-bound") are not enough. On these kernels all
    engines read 85–97% busy, while PE MX throughput was only 55–70% of peak.
- Before `finals`, check that every key has ≥ 2 distinct candidates within 3% of its best.
  Otherwise run one more neighbor round for it.
