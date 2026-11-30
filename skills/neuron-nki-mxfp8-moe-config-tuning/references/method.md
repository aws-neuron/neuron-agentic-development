# Method

## Why the per-phase coordinate descent leaves performance behind

A single pass that varies one phase at a time from the kernel default, then merges the per-phase
winners, assumes the phases are independent. They aren't:

- the backward's phases share DMA queues, SBUF and the Pool engine; a phase-4 transpose-mode change
  turned earlier tiling winners into losers on MoE-128E-routed (an earlier per-phase campaign);
- the merged map was never measured as a whole before shipping, only verified at the end.

This skill keeps the context: every neighbor round varies one phase with the others held at the
best measured map (`--seed-context best`), and `fused` measures combinations of the top entries of
the three phases that gained most, plus the greedy all-winners map. Wide knobs (transpose modes)
are a key of their own, so they are re-tried on every new context.

## Why a proxy

Each routed candidate compiles the whole unrolled kernel. Exact-shape screening of ~60 backward
candidates took ~2 h on 12 workers in that earlier campaign, which caps the search at one pass.
The proxy keeps per-block work and compiles ~30x faster, so the same budget screens hundreds of
maps in several rounds; finals re-measure the top 4 per site on the exact call, so a proxy
mis-ranking can cost a little gain but never ships a regression.

## Stages and budget (MoE-128E-routed, one trn3.48xlarge, 28 screening workers)

See `validation.md` for measured counts and times. Stop rule: a key stops when a neighbor round
improves its site by < 1%.

## Noise

Worker timing of ms-scale kernels: same-map spread across devices ~0.5%. Finals use the median of
3 reps, rep-major, with the baseline re-measured in the same session.
