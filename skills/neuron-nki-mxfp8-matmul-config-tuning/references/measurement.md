# Measurement: making standalone timings predict training

## How a job is timed

1. A worker process is pinned to one logical core (`NEURON_RT_VISIBLE_CORES`). It runs with
   `NKI_ENABLE_TRACE_CACHE=0` and runtime inspect on, so the NEFF is dumped.
2. It builds the call's operands (cached per site), applies the candidate the way the
   framework does (through the kernel's resolver overlay), and compiles the kernel into a
   per-job NEFF cache.
3. A single `neuron-explorer capture --profile-nth-exec=2 --num-exec=2*(reps+1)` profiles
   several executions; `neuron-explorer view --output-format summary-json` gives each
   `total_time`.
   - **The first profiled execution is dropped.** The 2nd execution of a fresh load read
     1.5–3.6x high on a quarter to a third of captures; a 2-rep finals once shipped a fake +25%
     win because of it.
   - Executions 4 and later agree within ~1%.
4. The output is checked against the CPU reference (nkilib MXFP8 criteria: allclose with
   atol 0.2×absmax, cos ≥ 0.995, normalised L2 ≤ 0.10).

32 jobs run in parallel on a trn3 box (two per device), and the box compiles too, so the host CPU
is never the bottleneck. Operands and the CPU reference are cached per call signature
(`<results dir>/work/cache/<fullsig>`) and verified on load.

## Compiler parity

Tune inside the training environment. One documented case:
- The training environment had neuronx-cc 2.0.410046; a separate tuning harness compiled with 2.0.417811.
- The older compiler put every PSUM copy of the wrapX w1 forward on the Vector engine.
- A config 1.15x faster in tuning was 1.12x slower in training. Same config, same inputs,
  bitwise-identical output; only the compiled kernel differed.

`doctor` records `neuronx-cc`. `emit` writes it into the provenance file. A tuned JSON is only
valid for that compiler; re-tune when the training environment's compiler changes. The 2.0.410046
behaviour is fixed from 2.0.413789.

## Why standalone can still mis-rank

| effect | symptom | mitigation |
|---|---|---|
| Fused phases interact (shared SBUF/spill state) | per-phase winners lose inside the fused kernel | `fused` stage measures pairs in the fused kernel |
| In-graph inputs are produced by the previous op and share DMA queues with the kernel's spill traffic | a DMA-heavy config (small loads, more bytes) slows in-graph | in-graph A/B + profile revert (below) |
| Cold vs warm | first execution slower | always `--profile-nth-exec=2` |
| Different harness switches (perf-sim compile, DGE notifications) | a ranking that isn't reproducible in training | time the plain call; never `--enable-perf-analysis`-style compiles |

Results from one comparison (2026-10). The contested key was the w1/w3 forward:

| measured by | old config | candidate |
|---|---|---|
| inside training (profile) | 1.19 ms | 1.50 ms |
| this skill's method | 1.27 ms | 1.54 ms |
| a standalone pytest harness on a newer compiler | 1.41 ms | 1.19 ms |

## In-graph validation

1. Predict the step saving: Σ over sites of (baseline − winner) median × calls/step (`emit` prints it).
2. Run the A/B as baseline, tuned, then baseline again (same box, same seed, trace cache off,
   compile caches cleared). Then check:
   - every tuned key logs a hit;
   - loss steps 1–3 match within 5e-4 relative. A changed `TILES_IN_BLOCK_K` reorders the fp32 accumulation; 0–2.7e-4 has been observed, and the bf16 epsilon is 3.9e-3;
   - the steady-state step time is lower than baseline by more than its sd.
3. Take a ~16-layer device profile per candidate (base, v1, v2, v3 from `kct.py variants`).
   - Extract invocations per NKI call site (`nki_call_site_id` in the neuron-explorer parquet
     export). That keeps back-to-back kernels apart, and keeps a fused kernel's internal pauses
     inside one invocation. Older exports without the column: split at gaps (20 µs; 300 µs for
     fused kernels).
   - Trim each invocation to its body. A kernel's first DMA / semaphore instructions are often issued
     while the previous op still runs, hundreds of µs before the body. Drop leading and trailing
     sub-clusters (20 µs gaps) that have no MATMUL_MX and < 200 instructions. Untrimmed, an 8B-class dense decoder's
     wqkv fwd read 506 µs for a 254 µs body.
   - Attribute invocations to sites from the dump's call order (per-layer blocks) and MX GFLOP
     (tuned tilings report up to ~6% fewer MATMUL_MX flops than M×K×N, so match within 8%; dims that are not multiples of 512 report the padded size, up to ~20% more, which is accepted too).
   - Full AC re-runs forward kernels in the backward graph. The dump does not record that, but
     the profile does.
4. `kct.py ingraph` mixes the per-site winners. A/B the mix, then arbitrate with `kct.py swaps`
   when it doesn't beat the `emit` JSON (SKILL.md Step 6).

Per-kernel in-graph time is a proxy, not the objective. A kernel can read slower in-graph and
still shorten the step (its time overlaps other engines). A graph whose time is mostly
collectives or attention turns kernel savings into little step saving. Compare whole-graph time
per variant, which tracked step time within ~½ point; the step A/B is final.

Realised vs predicted varies widely by kernel and recipe: from ~10% to ~85% for the `emit` JSON,
and 60–100% after in-graph selection (`validation.md`). A gap is normal; a regression is not.
