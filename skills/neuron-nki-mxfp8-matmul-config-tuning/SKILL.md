---
name: neuron-nki-mxfp8-matmul-config-tuning
description: |
  Tune the Neuron MXFP8 matmul kernels (nkilib matmul_mxfp8 and matmul_mxfp8_backward) for a
  training run with NO code change: training config in, the same config plus one
  `--mxfp8_matmul_configs <json>` line out, proven faster by step-time A/B. Works for whatever
  MXFP8 recipe the run's config selects (1x32, wrapX, pre-quantized weights, two-GEMM or fused
  backward):
  captures the run's kernel calls, replays them in the training environment, searches tilings in
  stages with correctness checks, selects inside the training graph from device profiles, and
  lets step time decide. Runs on the Trainium instance that trains, in its Neuron SDK
  environment. Use when the user says "tune the MXFP8 kernels for my model", "tune
  matmul_mxfp8 for my training config", "make my MXFP8 run faster without code changes", or
  wants a tuned-config JSON for a torchtitan MXFP8 run. Kernel code is never edited.
argument-hint: "[training command + MXFP8 recipe] [recipes x batch sizes]"
---

# MXFP8 Matmul Config Tuning (no code change)

## How to use (for people)

**1. Where it runs.** On the Trainium instance (Trn3, which MXFP8 needs) that runs your training,
with the Neuron SDK installed and its Python environment active. Tuning and training must use the
same environment: the same tiling compiles differently under another compiler.

**2. Install** NAD for your agent tool (`pip install neuron-agentic-development`, then
`deploy-neuron-agentic-development-to-claude` or `-to-kiro`). The skill installs its own
dependencies on first use (`scripts/setup_env.sh`, see Prerequisites); it asks before installing.

**3. Tell the agent your training run** (in Kiro,
`kiro-cli chat --agent neuron-training-mxfp8-kernel-tuning-agent`; in Claude Code, any session):

| input | example |
|---|---|
| the training command you already run | `./run_train.sh --module <recipe module> --config <your MXFP8 training config>` plus your overrides |
| which MXFP8 recipe the config uses (its `MXFP8LinearConverter` options pick the kernels) | a torchtitan-neuron `*_mxfp8` (NKI 1x32), `*_mxfp8_wrapx` or `*_mxfp8_wprequant` recipe, or your own config's `backend_options` / `prequantize_weights` |
| how you launch it | `torchrun` / `run_train.sh` / your own launcher, and the number of devices it uses |
| (several configs) the list to cover | {wrapX, 1x32 + prequant} × local batch {1, 2} × {SAC, FAC} |

Example prompt:

```
Tune the MXFP8 matmul kernels for my training run with the
neuron-nki-mxfp8-matmul-config-tuning skill. I run
  ./run_train.sh --module <recipe module> --config <my *_mxfp8_wrapx config>
on this instance. Hand back my config with its --mxfp8_matmul_configs line.
```

**4. You get back:**
- a tuned JSON per (recipe, local batch), with a provenance file;
- the training config out: your command plus `--mxfp8_matmul_configs <json>`;
- the A/B numbers: step time and MFU against bracketing baselines, every tuned key `hit=True`,
  loss steps 1–3 matching.

**Budget:** one Trn3 instance. Per recipe and local batch, about 35 min of kernel search plus 15–20
training runs (≈ 2.5–3 h). SAC and full AC of the same recipe and batch share one JSON.

**Requirements:** the run uses the NKI lowering (the default; not an `*_mxfp8_mlir` recipe), and the
environment passes `scripts/setup_env.sh` (Prerequisites). Measured results: `references/validation.md`.

**Try it first:** `samples/dense-decoder-4b-wrapx/` is a frozen campaign that runs Step 6 (in-graph
selection and step-time arbitration) end to end on any machine, with expected results in its README.

The rest of this file is the procedure the agent follows.

## Overview

Find, for every kernel call a run makes, the configuration that is fastest **where it runs**,
prove it is correct, and hand back a tuned-config JSON plus a provenance record. The kernel's
code is never edited. The kernel only reads configuration from arguments the framework already
passes (for `matmul_mxfp8`: an overlay JSON the nkilib resolver applies).

## Core principles

1. **Tune the calls the framework actually makes.** Capture them from a real run (operands,
   dtypes, every keyword argument). Don't reconstruct them from shapes. Arguments that aren't
   in the cache key still change performance (e.g. `use_scale_packing`), and a sweep with the
   wrong ones picks the wrong winners.
2. **Tune in the environment that runs training.** Same instance, same Python environment, same `neuronx-cc`. The
   same tiling can compile to very different code on two compiler versions. A config 1.15x
   faster under one compiler was 1.12x slower under another. `kct.py doctor` records the
   compiler, and every result line carries it.
3. **Measure like the framework runs.** Make the same kernel call, take warm executions
   (drop the first profiled one), pin to a core, turn the NKI trace cache off, and measure fused
   ops as fused ops (pairs of phase configs, not each phase alone).
4. **Search in stages, with a budget, and stop when it stops paying.** A full grid is never
   the plan.
5. **Trust medians of repeats, not single samples.** Single captures can be 5–80% high, and
   some configs are bimodal.
6. **Validate in-graph before shipping.** Even with all of the above, check the end-to-end
   gain. Revert any key that is slower in the training graph.

## Prerequisites

- **A Trainium instance with the Neuron SDK** (`neuronx-cc`, `nki`, `torch-neuronx`, and
  `neuron-explorer` from `aws-neuronx-tools`; see `/neuron-nki-profiling`), with the SDK's Python
  environment active. Everything below runs in that environment; the skill never installs or
  upgrades the SDK. MXFP8 matmuls need Trn3.
- **Dependencies, installed by the skill.** On first use, check and install them into the same
  environment. Ask the user before installing (a torchtitan checkout is a few hundred MB):
  ```bash
  bash scripts/setup_env.sh --dry-run            # what is missing and what would be installed
  bash scripts/setup_env.sh [--torchao <src>]    # install the missing ones; ends with doctor --deps-only
  ```

  | component | needs | default source (`--nkilib` / `--torchao` / `--torchtitan` override it) |
  |---|---|---|
  | nkilib | `experimental/matmul_mxfp8/matmul_mxfp8_tuning.py`: the resolver and its call dump (`MXFP8_NKI_TUNED_CONFIGS_DUMP`) | `pip install nki-library` (source: github.com/aws-neuron/nki-library) |
  | torchao | MXFP8 NKI ops that pass a tuned-config file to the resolver | none: give a pip requirement, git URL or local path |
  | torchtitan | the `--mxfp8_matmul_configs` training-config field | github.com/aws-neuron/torchtitan-neuron |

  A source is a pip requirement, a `git+https://…@<branch>` URL or a local checkout/wheel. Pick the
  nki-library release or branch that matches the installed `neuronx-cc`. The script pins the SDK
  packages so no install moves them, skips components that already pass, and exits 3 with the
  failing check if a source lacks the change. If the user's training already runs in an environment
  that passes `python scripts/kct.py doctor --deps-only`, nothing is installed.
  **Install before the capture and the baselines.** An installed nkilib replaces the kernel source
  training uses too, so every run of the campaign must come after it.
- The training job runs the kernel through its NKI op. For `matmul_mxfp8` that means the
  converter's NKI lowering (the default): the MLIR lowering (`NeuronLowering.MLIR`, the `*_mlir`
  recipes) never calls the resolver, so the capture writes no dump and the tuned JSON never hits.
- **The kernel is chosen by the training config, not env vars.** torchtitan's
  `MXFP8LinearConverter.Config` takes `backend_options=NeuronMXFP8BackendOptions(lowering=...,
  nki=NkiKernelOptions(quant_scheme=..., disable_dma_transpose=..., fused_backward=...))` and
  `prequantize_weights` (table in `references/matmul-mxfp8.md`). The old kernel env vars
  (`MXLINEAR_FUSED_NKI`, `MXLINEAR_FUSED_MODE`, `MXFP8_NKI_FUSED_BWD`, `MXFP8_NKI_1X32`,
  `MXFP8_NKI_FAST_DMA_TRANSPOSE`, `MXFP8_NKI_SPILL_RELOAD`) make torchao raise at import on trn3:
  never set them. `MXFP8_NKI_TUNED_CONFIGS_LOG`, `MXFP8_NKI_TUNED_CONFIGS_DUMP` and
  `NKI_ENABLE_TRACE_CACHE` are still used.
- Scripts: `scripts/kct.py` (engine), `scripts/plugins/<kernel>.py`, `scripts/setup_env.sh`. See
  `scripts/README.md`.

## What the framework provides

This skill owns every tuning decision: what to tune, how much, which candidates to profile, what to
A/B, and what ships, and it hands back the training config with its override. The framework only
has to run its training job in three ways (torchtitan recipes: `references/matmul-mxfp8.md`,
"Framework recipes"):

| run | what | used in |
|---|---|---|
| **capture** | the unchanged training config with the resolver's call dump on (`MXFP8_NKI_TUNED_CONFIGS_DUMP`), compile caches cleared | Step 1 |
| **A/B** | the training config for ~20 steps, with or without a tuned JSON as its override; report step time (mean of steps 10–20), MFU, loss per step and the `MXFP8_AUTOTUNE … hit=` lines | Step 6 |
| **profile** | the same config cut to ~16 layers, a few steps, one profiled step, with a tuned JSON; export the NTFF with `neuron-explorer view -d <session> --output-format parquet --output-file <dir>` | Step 6 |

The tuned JSON reaches the kernels through the framework's override (torchtitan:
`mxfp8_matmul_configs=<json>`), never through code changes.

## Workflow

### Step 1: Capture the calls

Run the real job for 2–3 steps with the dump on. You may run the full A/B length instead, so the
capture doubles as a baseline (the dump is written at trace time), but it runs before the tuning
campaign loads the instance: still bracket the candidates with baselines run just before and after them
(Step 6). For `matmul_mxfp8`:

```bash
export MXFP8_NKI_TUNED_CONFIGS_DUMP=$PWD/tune/dump.jsonl   # rank 0 writes
export MXFP8_NKI_TUNED_CONFIGS_LOG=1 NKI_ENABLE_TRACE_CACHE=0
# clear the compile caches first so every op is traced (wherever the environment keeps them,
# e.g. /tmp/neff_cache /tmp/local_cache /tmp/hlo_cache, or $NEURON_COMPILE_CACHE_URL)
<the user's training command, with all its env flags, unchanged, steps=3>
python scripts/kct.py manifest --dump $PWD/tune/dump.jsonl --out manifest.json
```

`manifest` collapses the dump into call sites. Each site gets:
- `count`: its dump records (trace-time; a compiled forward is often traced 3x);
- `calls/step`: executed calls per training step, from the per-layer blocks of the dump's call
  order (e.g. 64 for a once-per-layer linear in a 64-layer model, 128 for w1/w3, which share a
  site). This is the weight `emit` and `ingraph` use, and the predicted saving's multiplier.

The manifest also stores `call_order`, the site of every dumped call in order. The framework's
in-graph tooling uses it to attribute profiled kernels to sites, with no per-model layer map.

It drops **trace-only sites** automatically: sites whose count is at most a tenth of the median.
These come from DTensor sharding propagation tracing ops at global, un-sharded shapes, and never
execute. Read the WARNING lines it prints, then confirm with `--drop-unsharded <out>x<in>,...`, which drops named
un-sharded weight shapes. `--executed <log>` only removes keys that were never traced. The
MXFP8_AUTOTUNE log is written at trace time, so trace-only keys appear in it too.

Use `--keep-trace-only` to keep them anyway.

Read the table. You should see each layer type's forward op, then the backward:
- **two-GEMM backward** (the default, `fused_backward=False`): two more `matmul_mxfp8` sites per
  linear, dX and dW, computed by the forward op on transposed operands, so their keys look like
  forward keys;
- **fused backward** (`fused_backward=True`, which the pre-quantized recipes set): one
  `matmul_mxfp8_backward` site per linear.

 `calls/step` should be the layer count (×2 for
sites shared by two linears). Under full activation checkpointing it is still the layer count: the
dump doesn't record the forward recompute. Only `ingraph` counts it, through the profile's `n`.

### Step 2: Check the environment

```bash
python scripts/kct.py doctor --expect-compiler <neuronx-cc version the training run uses>
# take the version from the training environment (pip show neuronx-cc in it) or its log; a prefix
# also works (2.0.415950 matches 2.0.415950.0a0+0d7875e6)
```

Optionally `export KCT_IMAGE_TAG=<container image or environment name>` in the shell that runs
Steps 4–5: `run` and `emit` record it in every result line and the provenance file.

Stop on any FAIL: a compiler mismatch, missing devices or profiler, or a dependency (run
`scripts/setup_env.sh`). A WARN on the shell's trace cache means your training A/Bs must set
`NKI_ENABLE_TRACE_CACHE=0`.

### Step 3: Plan the budget

Count the sites and write a budget down. On one Trn3 instance the default `--parallel 32` (two jobs
per device) gives:
- ≈ 35–42 measurements/min when screening ms-scale kernels, ≈ 50–54/min for 0.2–1.2 ms kernels;
- ≈ 55–96/min for finals, which reuse compiled NEFFs.

Parallel 32 and 16 agree within ~1% (84/87 finals configs; max 1.2%).

Size the campaign by its site count: an 8–10-site campaign is ≈ 1,100–1,450 measurements and
23–40 min of tuning (`references/validation.md`).

Each `kct.py run` ends with one line `STAGE_DONE <jobs file>: <n> jobs in …`; poll for that.

**Several training configs** (a matrix of recipes, batch sizes and activation-checkpointing modes):
plan campaigns by key set, not by config.
- Keys encode the recipe and the per-call shape (M = local batch × seq / LNC), so each
  (recipe, local batch) pair is one campaign.
- Activation checkpointing doesn't change the keys. SAC and full AC (FAC) of the same recipe and
  batch share one JSON: tune and select in-graph once (on SAC, the cheaper graph to profile), then
  A/B it under FAC too. For an FAC-only run, profile under FAC: it re-runs the forward kernels.
- `kct.py merge` gives one file per model when the campaigns' entries agree.

Step 6 then needs ≈ 15–20 training runs per campaign: 2 baselines, E, 5–7 profiles, G, a whole
variant, 2–4 swaps, and a repeat of each near-tied candidate (< 1 sd apart). Run times depend on
the model: time one training run and one profile run plus its export, and budget from those. Short on
time: skip the `-p*def` variants unless a fused site's v1–v3 all share one phase entry, but keep
base + v1–v3 + E.

**Don't buy more standalone rounds than Step 4 lists.** The default plan converges: a
max-effort campaign (every neighbor round, caps ×3) predicted the same saving. What's left is
standalone → in-graph transfer, so spend spare time on Step 6 (more profiled variants, step-time
A/Bs). See `references/method.md`.

### Step 4: Search in stages

Each stage is plan, then run, then rank:

```bash
K="python scripts/kct.py"; M=manifest.json; R=results.jsonl
# bash; one jobs file per round, named after --tag if given
stage() { local t=$1; [[ "$*" =~ --tag\ ([^ ]+) ]] && t=${BASH_REMATCH[1]}
          $K plan --manifest $M --results $R --stage "$@" --out jobs_$t.jsonl &&
          $K run  --manifest $M --results $R --jobs jobs_$t.jsonl &&
          $K run  --manifest $M --results $R --jobs jobs_$t.jsonl --retry-infra &&
          $K rank --manifest $M --results $R; }
stage baseline
stage stock
stage seeds --seed-json <earlier tuned.json>[,...]   # optional: warm start (see below)
stage fused                                   # pairs for multi-phase (fused) sites
stage neighbors                               # cap 36/key, seeded from each site's best map
stage neighbors --tag neighbors2 --per-key-cap 16   # keys that gained < --stop-gain (1%) are skipped
stage ratios
stage fused --tag fused2
$K rank --manifest $M --results $R --per-key 5 --tried
```

**STOP here: checkpoint before finals.** Read the `--tried` table (each knob's value counts per
key). On the high-weight keys, were the plugin's priors tried well enough (matmul_mxfp8:
exact-divisor `tile_n`, balanced `BLOCK_M`)? If not, run an extra neighbor round on those sites,
and re-pair a fused site whose phase it improved:

```bash
stage neighbors --tag neighbors3 --per-key-cap 120 --stop-gain 0 --sites <ids>   # if needed
stage fused --tag fused3 --sites <ids>                                          # if neighbors3 improved a fused site
```

Then:

```bash
stage finals                                  # top 4 + baseline, 3 reps, rep-major
```

Run the stages in this order. `--tag` keeps rounds apart in `rank`; a third neighbors round
only pays on high-weight keys.

**Warm start.** If any tuned JSON exists for this run or a similar one, add it as seeds. That
covers a different compiler or SDK release, a neighbouring batch size, or an older campaign. Seeds are
re-measured here, in this environment, never trusted. Neighbours expand around a seed winner.
If the seed is within ~1% of the finals winner on every key, A/B the seed before profiling variants:
on pre-quantized 14B- and 8B-class runs a seed from another compiler release was already the in-graph optimum.

**When tuning stops paying.** A converged campaign (E within noise of the seed, or < 2% on an untuned run)
means the step is bound elsewhere. Don't add search rounds; profile the step against its BF16 twin
(`neuron-nki-profiling`, `neuron-nki-profile-querying`) and report the non-kernel buckets: exposed
collectives, layout copies around the NKI calls, attention, loss. Diff instruction time per source
file between the two profiles: an op that is cheap in BF16 but expensive next to an NKI call (for
example an interleaved-pair RoPE after the QKV matmul, lowered to element-granular DMA) is a compiler
or model-code issue that no tiling fixes.

| stage | what |
|---|---|
| `baseline` | the kernel's default per site, 3 reps |
| `stock` | ~20–24 plugin-sampled configs per key × both buffering modes, ratio knobs off. A key shared by two sites (e.g. a forward key that is also a fused dX key) is screened once. Most of the gain comes from here. |
| `seeds` (optional) | entries from earlier tuned JSONs (same run under another SDK release, a similar run, the previous release), screened like stock. Fused sites get each file's full pair and each phase alone. Keeps earlier wins the search space misses. |
| `fused` | multi-phase sites: top-k × top-k phase pairs measured in the fused kernel. Per-phase winners don't always combine. |
| `neighbors` | one-move neighbours of each key's top 3 (the plugin's moves, ordered by its priors). For fused sites, one phase varies while the other is held at the site's best pair (`--seed-context best`). |
| `ratios` | the plugin's ratio knobs on the top 3 only (matmul_mxfp8: `strided_copy_swizzle_1x32_ratio` 0.5 / 0.75 / 1.0 on K-by-F dW keys, `psum_copy_in_ratio` 0.25 on `dgt_fast` keys). Plans 0 jobs for keys with no ratio knob (two-GEMM 1x32 `pe_1x32_pe_1x32` and prequant `pe_1x32_prequant` keys have neither `dgt_fast` nor a K-by-F operand). On pre-quantized runs fractions shipped on 2 of 4 dW keys, so run it there. |
| `finals` | top 4 + baseline per site, ≥ 3 reps, rep-major interleave; changes many picks, each by ~1% |

After every run, read `rank`'s failure groups (status, `err_code`, phase):
- `compile_fail` (SBUF overflow `NCC_IBIR229`, kernel asserts `NCC_INKI016`) is a result;
- `wrong_output` is a result, and bans that config for the key;
- re-queue `infra_fail` with `run --retry-infra`.

Use your judgement between stages:
- Read the top configs, and the profile of one or two sites (`/neuron-nki-profile-querying`), to
  decide where the next round's budget goes.
- Don't run random search or joint multi-knob grids; they found nothing in practice.

### Step 5: Write the tuned config

```bash
python scripts/kct.py emit --manifest manifest.json --results results.jsonl --out tuned.json --min-gain 0.01
```

It takes the median winner per key from finals, uses fused-pair winners for backward keys, and
weights shared keys by calls/step, and prints the predicted saving per training step. A key is omitted when the gain is under `--min-gain`, so
it keeps the kernel default. It also writes `tuned.provenance.json` (compiler, environment tag, library
versions, per-key baseline vs winner medians, n).

### Step 6: Validate in-graph, select in-graph, and let the step decide (required)

Standalone finals can't tell near-ties apart (within ~2%), and on some sites a near-tie decides
the in-graph result. In training, a fused-backward kernel's inputs come from the previous op, and
they share DMA queues with its spill traffic. Even per-kernel in-graph times are only a proxy:
a kernel can read slower in the profile yet shorten the step, because its time overlaps other
engines. A whole graph can also be bound by something other than the tuned kernels (collectives,
attention), so kernel savings there barely move the step. **The training step decides between
candidates.**

1. **A/B the real job with the `emit` JSON (E).**
   - Run baseline, tuned, baseline again: same instance, same fixed seed (torchtitan `--debug.seed <n>`),
     trace cache off.
   - Read every run with `python scripts/titan_ab.py <run>/titan.log --baseline <b1> <b2>`: step
     time and sd (steps 10–20), MFU, loss 1–3 relative to the baseline, and the hit / miss key sets.
     Quote step times from `titan_ab.py` only; other parsers (e.g. a harness summary that averages
     from an earlier step) read a few ms differently.
   - Every tuned key must log a hit. `hit=False` should list only keys left at default and the
     trace-only keys `manifest` dropped, which never execute. (matmul_mxfp8: the trainer's
     "tuned matmul configs … on <N> linears" line, N = every MXFP8 linear, and one
     `MXFP8_AUTOTUNE … hit=` line per key.)
   - Loss steps 1–3 within 5e-4 relative. Configs that change the reduction blocking reorder the
     fp32 accumulation, so they aren't bit-identical. Later steps drift.
   - Steady-state step time must beat both baselines by more than its sd.
   - Compare the saving with `emit`'s predicted saving per step (Σ (baseline − winner median) ×
     calls/step). Under full AC, expect realised > predicted (110–112% on a 14B-class run): the
     dump doesn't see the forward recompute, so `emit` counts forward sites once.
2. **In-graph selection (G).** Do it whenever the manifest has fused (multi-phase) sites, or when
   E realises < ~½ of its prediction. **Stop rule:** skip it when E realised ≥ 90% of its predicted
   saving and beat both baselines by > 5 sd; ship E. On a 4B-class SAC uBS2 1x32-prequant run, E
   realised 94% (−7.6%), and in-graph selection cost ~2 h of profiles to tie E within 0.15%.
   ```bash
   $K variants --manifest $M --results $R --top 3 --phase-default --extra-variant E=tuned.json \
       --out-dir variants/
   # base.json, v1..v3.json, E.json (the emit JSON itself), plus v1-p0def / v1-p1def
   # (v1 with each fused site's dX / dW at default)
   # framework side: one ~16-layer device-profile run per variant -- always base, v1, v2, v3 and E
   # (framework recipe: references/matmul-mxfp8.md). Export each profile before the next run, which
   # may clear profile_traces/. The export can stay up as a server after writing the parquet:
   setsid timeout 1800 neuron-explorer view -d <session> --output-format parquet \
       --output-file <dir> > <dir>.view.log 2>&1 &
   # wait until <dir>.view.log contains "ctrl-c to exit" (the parquet is complete), then
   pkill -f "output[-]file <dir>"   # bracket: never matches this shell's own command line
   python scripts/ingraph_times.py --manifest $M --profile base=<dir> --profile v1=<dir> ... --out T.csv
   # <dir> = the --output-file dir (its single *_session_* sub-directory is found automatically)
   # per-site in-graph kernel times (variant,site_id,ingraph_us,n) + each variant's whole-graph time
   $K ingraph --manifest $M --variants variants/variants.json --times T.csv --out tuned_ingraph.json
   ```
   `ingraph_times.py` needs no model knowledge, but it is matmul_mxfp8-specific (it reads the
   kernel's nkilib source paths and MATMUL_MX instructions); another kernel's plugin needs its own. It splits invocations by NKI call site, trims
   each to its kernel body (drops the early-issued DMA / sync instructions before it), and attributes them from the manifest's call order and the sites' MX GFLOP, including full AC's
   forward recompute, which the dump never records.
   - Every site should get `n` = profiled layers × calls per layer.
   - A variant that prints `matches no call block; skipped` has no times. `ingraph_times.py`
     retries such a variant once at `--gflop-tol 0.1` (tuned tilings report a few % fewer
     MATMUL_MX flops than the exact or padded size); if sites are still missing, `ingraph` fails (base included) rather than
     keeping defaults silently.
   - `v1` equals the `emit` JSON only without shared-key conflicts, which is why E is profiled
     as its own variant. When `variants` prints `v1 has no shared-key conflicts`, skip profiling E.
   - The compiler can reorder kernels inside a backward layer (e.g. dW before dX), and the kernel
     pads K to 512, so profiled MX GFLOP can be up to ~20% above the key's M×K×N. The attribution
     accepts both: it matches each layer's sites in any order, preferring the dump order, against
     exact or padded GFLOP.
   - Sites with the same GFLOP in one layer (two-GEMM: a linear's dX and dW; same-shape linears)
     are told apart only by order. If the variants change only one of them, the attribution is
     safe. Otherwise check the per-site `n` and times, and treat their split as uncertain.
   - **If base still fails to attribute,** write T.csv yourself (`variant,site_id,ingraph_us`
     is all `ingraph` needs, plus `n` per site if you know it). Give each site its own `n`: a
     pooled `n` for same-GFLOP sites is detected and `ingraph` falls back to calls/step.

   Per site, `ingraph` keeps whichever measured map (default included) is fastest in the graph,
   but only when the gain is larger than that site's profile noise: the spread of the same map's
   readings across variants (often 10–45%). Inside the noise it keeps the default and prints
   `keep default (inside noise)`; `--ignore-noise` turns this off. Where no map ran in two
   variants (common without fused sites), the noise is unmeasured and `--noise-floor` (3%)
   applies; the line says `floor: unmeasured`. Picks between v1–v3 a few % apart are inside
   that noise too, so the step A/B decides them.
   Layers repeat, so one profile run per variant scores every site at once. Only measured maps
   are candidates.
   - `--phase-default` covers "revert one phase", and `--extra-variant name=file.json` adds a
     hand-made mix.
   - If T.csv has an `n` column (profiled invocations), it weights shared keys. That counts
     executions the dump never saw, e.g. full AC's forward recompute.
   - **Profile base + v1–v3 + E.** The in-graph winner of a site is often the standalone rank-2 or
     rank-3 map; base + v1 alone leaves that gain behind.
3. **Arbitrate by step time.** A/B G as in 1, plus the whole variant with the shortest graph time
   (and any within ½ point of it; `ingraph_times.py` prints each variant's whole-graph time, which
   needs `ExecutionInfo*.parquet` in every export and tracked step time within ~½ point). E was
   profiled as a variant, so it is one of these candidates too.
   - The fastest step among E, G and the whole variants is the **base**. Wherever the base and
     another candidate (usually E vs G) disagree on some sites, run swaps from the base, even when
     it already wins (per-kernel in-graph times can mis-rank a component):
     ```bash
     $K swaps --manifest $M --base <base>.json --other <other>.json --out-dir swaps_<base>/
     # swaps_<base>/swap_<sites>.json: the base with one component taken from the other (heaviest
     # first), plus swap_all.json
     ```
     A/B the heaviest one or two, and keep the fastest step.
   - **Near-ties** (< 1 in-run sd apart): run ≥ 3 interleaved repeats each and compare the means
     against the repeat-to-repeat sd. `titan_ab.py`'s sd is step-to-step jitter within one run;
     run-to-run repeatability was ~5× tighter on a 14B-class run. Still tied: ship E (simplest
     provenance).
4. Ship the winner with its provenance file(s) and the A/B numbers, and hand back **the training
   config out**: the input config plus the override pointing at the JSON (torchtitan:
   `--mxfp8_matmul_configs <json>`, or
   `"mxfp8_matmul_configs": "<json>"` in a config entry's overrides). Name the
   file for its key set (e.g. `<model>_tp<T>_lbs<B>_seq<S>_<recipe>.json`), on storage every rank
   reads; configs that differ only in activation checkpointing share it.

Sites to watch: fused multi-phase sites and any kernel whose operands come straight from another
op in the graph. Their standalone rank-1 map is often slower in-graph while a rank-2/3 map wins;
the plugin reference lists the known cases. Measured E / G / shipped results:
`references/validation.md`.

## Gates (don't skip)

- [ ] Calls captured from a real run (Step 1); kwargs come from the dump, not from memory.
- [ ] Same environment / compiler as training (`doctor`).
- [ ] Dependencies pass `doctor --deps-only` (installed by `scripts/setup_env.sh`).
- [ ] Every shipped entry passed correctness on its exact call.
- [ ] Winners picked by median of ≥ 3 interleaved reps.
- [ ] Fused ops chosen as pairs inside the fused kernel.
- [ ] In-graph A/B done. With fused sites, in-graph selection (base + v1–v3 + E profiled) was run
      (unless the Step 6.2 stop rule applies), and the shipped JSON is the fastest step among the
      A/B'd candidates (E, G, swaps).

## Gotchas

- **A miss is silent** apart from the hit log: always check `hit=False` before quoting a number.
- **The baseline may already be tuned.** A key the JSON doesn't hold falls back to nkilib's
  built-in autotune cache, and the `baseline` stage measures that cache. `tuned.provenance.json`
  marks such keys with a non-null `builtin_entry`. When most keys have one, the campaign competes
  with an earlier campaign. Tell the user before quoting an expected speedup, and expect Step 6 to
  matter. Example: a 32B-class dense TP4 SAC uBS2 1x32-prequant run had a built-in entry for all
  10 keys. Standalone, the campaign gained 4.7-23.6% per site; in-graph, E was 1.2% slower than
  the baseline. Large in-graph gains come from keys without a built-in entry.
- **Tune the backward the run uses.** A JSON tuned with the fused backward doesn't serve a
  two-GEMM run (different calls, different keys), and the reverse. Changing `fused_backward` means
  a new capture and campaign.
- **Mixed layer types** (e.g. dense first-k layers, then MoE): `calls/step` assumes every layer
  repeats the same block, so a site that only some layers run is weighted by the smallest repeat
  count. Check the manifest table and weigh such sites by hand.
- **One JSON per key set.** A JSON for another TP, batch or recipe just misses; nothing errors.
- **The JSON is read on every rank** at the first lookup: put it on storage every rank sees.
- **A hand-edited entry isn't validated** before the kernel; a bad tiling fails at trace time with
  a kernel assert. Run it through `kct.py` (legality + correctness) instead.

## Plugins

| plugin | kernels | framework hook |
|---|---|---|
| `matmul_mxfp8` | nkilib `matmul_mxfp8`, `matmul_mxfp8_backward` | torchao MXFP8 NKI ops → `resolve_matmul_mxfp8_configs` overlay. torchtitan: `mxfp8_matmul_configs=<json>` |

- Knobs, legality and what has won for matmul_mxfp8: `references/matmul-mxfp8.md`.
- Adding a kernel: `references/adding-a-plugin.md`.

## Related skills

- `/neuron-nki-profiling`, `/neuron-nki-profile-querying`: measurement and bottleneck reading inside
  a stage.

## References

- `references/method.md`: staged search, budgets, stop rules, noise.
- `references/measurement.md`: how jobs are timed, compiler parity, in-graph validation and
  why standalone timing can mis-rank.
- `references/matmul-mxfp8.md`: the matmul_mxfp8 plugin (keys, knobs, legal values, priors,
  pitfalls).
- `references/output-format.md`: tuned JSON and provenance formats.
- `references/validation.md`: measured results (models, cells, E vs G vs shipped) and the evidence behind the rules.
- `references/adding-a-plugin.md`: plugin API.
- `samples/dense-decoder-4b-wrapx/`: a frozen campaign for running Step 6 end to end without a device.
