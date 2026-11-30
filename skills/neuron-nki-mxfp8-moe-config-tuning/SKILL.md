---
name: neuron-nki-mxfp8-moe-config-tuning
description: |
  Tune nkilib's MXFP8 MoE kernels (blockwise_mm_fwd_mxfp8 gate/up + down, blockwise_mm_bwd_mxfp8
  phases 1-4, kernel-wide knobs) for a torchtitan-neuron run: training config in, the same config
  plus the MXFP8 experts converter's `tuning_path=<json>` out, proven by step-time A/B. Captures the
  run's MoE calls (and routing), replays them through torchtitan-neuron's ops, searches all phases
  in stages with correctness checks, picks finalists on the exact call, lets step time decide.
  Training config, numerics and loss chunking stay fixed. Dense (neuron_ep) and routed experts,
  bf16-weight and pre-quantized, SiLU or biased clamped-Swish experts, 1x32 or wrapX; routed block
  size stays torchtitan-neuron's. Example tuned JSONs for four SimpleFSDP MoE configs (8-39% step
  time). Use for "tune the MoE kernels for <model>", "MXFP8 MoE tuning JSON", "make my MoE MXFP8
  run faster", "per-phase / per-block-size MoE tuning".
argument-hint: "[training command + MoE MXFP8 recipe]"
---

# MXFP8 MoE Kernel Config Tuning

## How to use (for people)

**1. Where it runs.** On the Trn3 instance that runs your training, in its Python environment
(same `neuronx-cc`, nkilib and torchtitan-neuron). Kernel timings and even legality change
across compilers; a harness on another fleet or compiler tunes a different kernel.

**2. Tell the agent your training run:**

| input | example |
|---|---|
| the training command | your `torchrun ... -m torchtitan.train --module ... --config ...` (e.g. a 128-expert MoE cut to 6 layers, TP4 FSDP16 EP64, SAC, SimpleFSDP, MXFP8 NKI experts) |
| the experts converter | `NeuronMXFP8GroupedExpertsConverter.Config(quant_scheme="1x32"|"wrapX", prequantize_weights=...)` from the recipe |
| (optional) an existing tuning JSON | a JSON for the same or a similar run (e.g. from `examples/`): it is re-measured as a seed |

**3. You get back:** `tuned.ntt.json` (the converter's `tuning_path` file) with
`tuned.provenance.json`; the training config out (the command plus how `tuning_path` is set);
step time and loss of baseline / tuned / baseline from the same instance.

**Budget (one trn3.48xlarge):** ~70 min of kernel search for MoE-128E-dense-EP (6 layers, EP64
dense experts; two sites, ~470 measurements), plus ~4-6 training runs (~20 min each). Measured
results: `references/validation.md` (round 1: 1x32 step -40%; round 2: wrapX + full-count search,
another -7% step, 1.80x vs untuned 1x32).

**Fixed for every run:** the training config, numerics and loss chunking stay as given (Scope rules).

Model labels used below (MoE-128E-dense-EP, MoE-128E-routed, MoE-32E-biased-swish, MoE-64E-shared)
describe the measured models by their traits; `references/validation.md` defines them.

The rest of this file is the procedure the agent follows.

## Core principles

General kernel-tuning principles, applied to a kernel whose phases interact:

1. **Tune the calls the run makes.** Capture them (shapes, block size, routed/dense, quant scheme,
   static/dynamic blocks) from a real run, and replay them through torchtitan-neuron's own ops
   (`mxfp8_moe_fwd` / `mxfp8_moe_bwd` with `tuning=<the JSON text>`), so the kernel config is built
   by the framework's own `parse_tuning` -> `_fwd_config` / `_bwd_config`. Every set knob is
   checked to reach the kernel config (`hits`).
2. **Tune in the training environment.** Same instance image, same compiler, same nkilib.
3. **The phases interact: search them jointly.** One-phase-at-a-time from the default
   (coordinate descent from one point) misses wins that only appear on top of another phase's
   change (e.g. phase-4 DMA transposes turn tiling winners into losers). Every neighbor round
   holds the other phases at the best measured map, and the `fused` stage measures combinations
   of the top entries of the phases that gained most.
4. **Routed only: screen cheap, decide exact.** A routed kernel unrolls ceil(T*top_k/B)+E blocks; the exact
   MoE-128E-routed backward compiles for ~20-30 min. Screening runs on a proxy call with E/8 experts and T/8
   tokens: the same rows per expert, so each block does the same work, ~8x fewer blocks. Finals
   re-measure the top maps on the exact call.
5. **Medians of interleaved repeats, never single samples.** Finals: >= 3 reps, rep-major.
6. **Correctness on every job.** Each output is compared with the kernel's default-config output
   (cosine >= 0.9995, rel <= 2%) and an fp32 CPU reference (error <= 1.25x the default's).
7. **The training step decides.** A kernel saving can be off the critical path; A/B the shipped
   JSON against bracketing baselines, and check the converter log line and the loss.

## Scope rules (fixed, apply to every run of this skill)

The tuned run must be the user's run, faster. Three things must not change:

1. **The training config.** TP, FSDP, EP, CP/PP, activation checkpointing, local and global batch,
   sequence length and steps are the user's. They set the work per step, so a faster layout is a
   different benchmark. Report a layout idea as a note; never A/B it as the result.
2. **Numerics.** Keep nkilib's FP32 accumulation of the routed top-k sums and gradients (no bf16
   accumulation dtype in the JSON), the fp32 gradient reduce-scatter, the recipe's quant scheme and
   the compiler's numerics flags. Every Step 5 run must match the baseline loss (steps 1-3 within
   5e-4 relative).
3. **Loss chunking.** Keep `--loss.num_chunks` and the chunked-loss implementation as configured,
   even where the profile shows the per-chunk lm_head re-gather (Step 4f).

**Compiler flags (optional lever).** Flags documented for your Neuron SDK release that change
scheduling (not numerics) are worth an A/B. Keep them only if the step-time A/B confirms them, and
record them with the JSON. Append them to the recipe's flags (torchtitan-neuron:
`--enable-mixed-precision-accumulation --enable-saturate-infinity --auto-cast=none`), which stay;
check the compile log. Baseline and tuned use the same string, also in the shell that runs
`kct.py run` (workers inherit it). Check whether the run already sets `NEURON_CC_FLAGS`, and A/B the
flags alone as well as with the tuned JSON, so each lever's share is known.

**Levers in scope, beyond the JSON** (numerics-identical; hand them back with the JSON):

| lever | where | measured |
|---|---|---|
| In-place routed weights (no per-call weight transposes) | torchtitan-neuron, routed 1x32 default | Step 4d2: -6.6 ms/layer of transposes |
| SAC saves NKI kernels that contain collectives (the neuron_ep dispatch/combine all-to-all-v is not re-run in the recompute), if your torchtitan-neuron version does this | torchtitan-neuron activation checkpointing | MoE-128E-dense-EP: 0.770 -> 0.665 s (-13.6%, on top of one loss chunk), loss identical |
| The routed block size | NTT's default; `routed_block_size` in the JSON (Step 4d) | MoE-128E-routed TP4: 256 / 1024 slower than the default 512 |
| The compiler flags above | env | reported ~5% on MXFP8 runs; A/B it |
| Pre-quantized expert weights (own arm, own campaign) | converter `prequantize_weights` | MoE-128E-routed TP4: lost to the fused path (4.76 vs 4.55 s) |

Check the SAC save in a profile: `scripts/step_profile.py cc` must show no extra `ALLTOALL_V` in the
recompute (MoE-128E-dense-EP 6 layers: 24 per step, not 36).

## Prerequisites

- A Trainium (Trn3) instance with the Neuron SDK installed and the training environment's Python
  active. The skill runs where your training runs; it never provisions machines.
- **Set up once:** `bash scripts/setup_env.sh --dry-run` reports what is missing (nkilib with the
  MXFP8 MoE kernels, torchtitan-neuron with the MoE ops and `tuning_path`); show the user the plan,
  then run it without `--dry-run` to install into the same venv. It never changes the Neuron SDK, is
  safe to re-run, and prints `RESOLVED:KCT_PYTHON=<python>` when every check passes.
- nkilib with per-block-size MoE phase configs (`<phase>_block_configs`; the forward
  TILES_IN_LOAD_K knob needs a newer nkilib) and torchtitan-neuron (NTT below) with the experts
  converter's `tuning_path`.
  **`python scripts/kct.py doctor` checks both and that NTT's MoE module imports**: an environment
  whose NTT is newer than its nkilib fails the import. Then put a matching nkilib source first on
  PYTHONPATH for both tuning and training.
- Scripts: `scripts/kct.py` (engine), `scripts/kct_worker.py`, `scripts/plugins/moe_mxfp8.py`,
  `scripts/moe_capture/sitecustomize.py` (capture + `tuning_path` default + routing counts),
  `scripts/moe_routing.py` (replay routing), `scripts/titan_ab.py`, `scripts/ingraph_moe.py` and
  `scripts/step_profile.py` (profile analysis).

## Workflow

### Step 1: Capture the calls

```bash
export KCT_MOE_DUMP=$PWD/tune/dump.jsonl       # rank 0 appends one line per kernel call
export PYTHONPATH=<skill>/scripts/moe_capture:$PYTHONPATH NKI_ENABLE_TRACE_CACHE=0
<the training command, unchanged, steps=3>       # or the full A/B length: it doubles as baseline 1
python scripts/kct.py manifest --dump tune/dump.jsonl --out manifest.json \
    --calls s00=<fwd>,s01=<bwd>,s00t1=<fwd>,s01t1=<bwd> --full-count [--tails]   # dense
#   routed: add --proxy 8
```

The hook wraps the kernels inside NTT's ops and reads the op's own arguments; nothing in the
framework changes. **Never derive the shapes from the config instead**: on MoE-128E-dense-EP the
experts run unsharded (F = 1536), not the I/TP = 384 a config reading gives, and a JSON tuned for
384 fails to compile in the graph (`NCC_IBIR251`, validation.md). If a launcher starts `torchrun`
for you, put `scripts/moe_capture` first on the PYTHONPATH of the shell that starts it (every rank
inherits it). A compiled run traces each MoE layer's forward several times (forward, full-AC
recompute) and the backward once per graph; `manifest` dedupes them into one forward and one
backward site per layer shape (routed sites also get a proxy, `s00p`, `s01p`). Set `--calls`: the
dump can't see how often a compiled graph runs each call (forward = layers x (1 + AC recompute),
backward = layers).

Dense receive counts: the kernel runs the `num_static_block` blocks always, and dynamic blocks
only as far as the live receive count reaches; the replay can't read that count from the graph.
The base site replays a balanced load (static blocks only). `--full-count` (use it by default) adds
a site with every block of the receive buffer live (an overloaded expert; an untrained router
overloads most). On MoE-128E-dense-EP the in-graph kernels ran near full capacity: emit predicted
59 ms of step saving from the balanced sites alone and 505 ms with the full-count sites (measured
~630 ms), and a forward `down` entry that won at the balanced count lost 6% at full count.
`--tails` adds one site per shortened-last-block size. They share the block-size keys, so emit
picks entries that are good across counts; tails get their own keys (Step 4c2).

### Step 2: Check the environment

```bash
python scripts/kct.py doctor --expect-compiler <the training run's neuronx-cc version>
```

Stop on any FAIL.

### Step 3: Search in stages

```bash
K="python scripts/kct.py"; M=manifest.json; R=results.jsonl
stage() { local t=$1; [[ "$*" =~ --tag\ ([^ ]+) ]] && t=${BASH_REMATCH[1]}
          $K plan --manifest $M --results $R --stage "$@" --out jobs_$t.jsonl &&
          $K run  --manifest $M --results $R --jobs jobs_$t.jsonl --timeout 2400 &&
          $K run  --manifest $M --results $R --jobs jobs_$t.jsonl --timeout 2400 --retry-infra &&
          $K rank --manifest $M --results $R; }
stage baseline                               # 3 reps (routed: on the proxy sites)
stage stock                                  # per phase: block-count grid; wide: every transpose-mode combo
stage seeds --seed-json <existing tuned.json, converted with scripts/moe_json.py to kct keys>   # optional
stage fused                                  # top gainers combined + the greedy all-winners map
stage neighbors                              # one move per phase, others held at the best map
stage neighbors --tag neighbors2 --per-key-cap 12
stage ratios                                 # psum_copy_in_ratio, strided-copy ratio, TILES_IN_LOAD_K (fwd)
stage fused --tag fused2
stage finals                                 # exact call: baseline + top 4 maps, 3 reps, rep-major
```

- Dense: every stage runs on the exact call (a MoE-128E-dense-EP backward candidate compiles in ~3 min; 32
  run in parallel). Routed: screening stages plan on the proxy sites, `finals` on the exact sites
  with the proxy's top maps (`--exact` screens on the exact call); the exact routed backward
  compiles for ~20-30 min, so give finals `run --timeout 2400`.
- Each job is timed by `neuron-explorer` from its kernel NEFF fed the site's real operands
  (`input<i>.npy`, written by `prepare`): the kernels read receive counts / block tables, so
  generated inputs or wall-clock timing of the op (which adds output allocation: 5.4-8.1 ms vs
  4.31 ms on device for an H=4096, F=384 dense backward) time something else.
- `fused` is where the backward gain is: per-phase winners from the default context
  (`stock`) gave -29.5%, their combination -72.6%, and neighbor/ratio rounds around the combined
  map another -7.3% (validation.md). Don't stop after `stock`.
- To compare with an existing JSON in the same session: `scripts/moe_json.py to-kct --manifest
  $M --ntt <their.json> --out theirs.kct.json`, then `stage finals --include-json theirs.kct.json`.
- Failures are results: `compile_fail` (SBUF, kernel asserts, NCC_*), `wrong_output` (bans the
  map), `run_fail` (e.g. `OverlayMiss`: a knob that never reached the kernel config).
- A stage that plans 0 jobs has converged (the stop rule), not failed.
- Routed proxy scale: `--proxy 8` for 128 experts, `--proxy 4` for 32 (MoE-32E-biased-swish).
- Dense: after `finals`, add a `stage finals --tag cross --include-json <each count site's top
  backward maps>` round, so each count site's best backward is measured on the other sites.

### Step 4: Write the tuning JSON

```bash
$K emit --manifest $M --results $R --out tuned.json --min-gain 0.01
# tuned.json       {kct key: entry}            (engine format, for variants/swaps/seeds)
# tuned.ntt.json   {"forward": ..., "backward": ...}   -> the converter's tuning_path
```

**Emit can drop a whole direction.** Emit ships a shared key only if one map wins on every site
that uses it. With `--full-count` + `--tails` on MoE-128E-dense-EP, the balanced backward site
(-74%) and the full-count tail site (-69%) wanted different maps, the weighted cross kept the
defaults, and `tuned.ntt.json` had forward keys only (step 1.243 -> 1.237 s); `kct.py variants
--top 3` (shared-key conflicts go to the heavier site) gave 0.717 s with v1. When emit leaves a
direction at its defaults despite large per-site gains, A/B the variants (Step 5), not the emit output.

### Step 4b: Recipe arbitration (dense; only with the user's OK)

Default: keep the recipe's `quant_scheme`: 1x32 and wrapX quantize differently, so a switch changes
numerics (Scope rule 2). Run this step only if the user allows a scheme change, and report it as a
separate result. Routed experts: keep 1x32 (routed wrapX ran 8.2 s/step vs 4.6 s for tuned 1x32 on
MoE-128E-routed TP4, validation.md round 4). The scheme decides more than the tilings do: on MoE-128E-dense-EP untuned wrapX was
7% faster than untuned 1x32, and tuned wrapX beat tuned 1x32 by 5% of step time with per-call
standalone times within 3% (validation.md): wrapX's in-graph penalty is smaller. So for a dense MoE run, if allowed:

1. Run the training once untuned per scheme, with the capture on
   (`KCT_MOE_QUANT_SCHEME=<scheme>` + `scripts/moe_capture` on PYTHONPATH forces the converter's
   scheme without a recipe change); keep both dumps.
2. Campaign the scheme with the faster untuned step first (keys carry the scheme, so the two
   campaigns never mix); campaign the other only if the first misses the goal.
3. Ship the faster tuned step; hand back the scheme with the JSON (`quant_scheme=` and
   `tuning_path=` on `NeuronMXFP8GroupedExpertsConverter.Config`).

### Step 4c: Tune where the critical path runs

With neuron_ep every rank waits at the all-to-all for the slowest rank, so the step is set by the
most loaded expert's calls, not the balanced ones: in-graph profiles showed ~4 ms backward calls on
most layers and one ~44 ms near-full-capacity call. Run the search on the full-count sites
(`--full-count`, `plan --sites <the full-count ids>`: `s00t1,s01t1` only without `--tails`, see
Step 4c2) and warm-start it from the balanced campaign's tuned JSON and variants (`stage seeds
--seed-json`). Add `--tails` sites: an overloaded call always ends with a shortened 1024/2048-row
block, which otherwise runs kernel defaults (titan.log: `tuned entries used: [4096]`).

### Step 4c2: Dense experts: tune the tails

A dense (neuron_ep) call always runs its `num_static_block` whole blocks, then dynamic blocks as far
as the live receive count reaches. When the count is not whole blocks, the last dynamic block is
shortened to the smallest `tail_sizes_for(B)` size that holds the remainder (nkilib
`mxfp_utils/mxfp8_utils/_dyn_blocks.py`: B/4, B/2, rounded up to whole tiles, two tiles when the
block splits across the cores; B=4096 -> 1024, 2048). The tail key is that padded size, not the
remainder: 1500 leftover rows run the `"2048"` entry. Each tail size runs its own
`<phase>_block_configs["<tail rows>"]` entry; NTT passes one per tail size, at the kernel default
when the JSON has none. The most loaded rank (the one that sets the step, Step 4c) ends on a tail
on most layers, so an untuned tail runs kernel defaults on the critical path. Routed calls have no
tails: their live count is whole blocks.

**Sites.**
- `manifest --tails` adds one site per tail size at the balanced count plus one shortened block
  (`valid_rows = num_static_block * B + tail`). Its keys are the whole-block keys `@<B>` (shared
  with the base site) plus that tail's `@<tail>` keys. Each tail site has its own baseline (defaults
  at the same count), so a tail gain is never measured against the whole-block baseline, and finals
  cross the shared whole-block keys so emit can pick one entry per key.
- **Site ids are positional**: `t1, t2, ...` are the tails in ascending order, then the full-count
  site. With `--tails --full-count` at B=4096: `s00t1` = 1024 tail, `s00t2` = 2048 tail, `s00t3` =
  full count. Step 1's `--calls s00t1=...` and Step 4c's `plan --sites s00t1,s01t1` assume no
  `--tails`; read the ids off the manifest table.
- `--tails` silently adds nothing when the capture has no `num_valid_tokens` or the nkilib on the
  path lacks `tail_sizes_for` (the plugin swallows the import error). Check that the manifest lists
  the tail sites before planning.
- A tail site's `calls` defaults to 1 with a warning, since how often a tail runs depends on
  routing. Set it with `--calls`. The base site's count is the upper bound (every layer's call ends
  on that tail).
- A tail is one block of the call (2 static + 1 here), so its gain is a small share of the site's
  time: keep finals at >= 3 reps and don't ship a tail entry inside the reps' spread.
- Forward: a shortened block is split across the two cores (so is a lone block; the unpaired last
  whole block still runs the whole-block config). A forward tail entry is keyed by tail rows but
  each core runs half of them (1024 -> 512 rows per core), so its best tiling differs from the whole
  block's. The backward runs every row on both cores.

**1x32 weight-layout lock (NCC_IBIR251).** Backward phase 1 (down weight) and phase 2 (gate_up
weight) quantize their weight once in the whole blocks. A tail block in the dynamic loop reuses that
quantized weight only if nkilib's `same_weight_layout(tail, whole)` holds
(`moe_mxfp8/_config_helpers.py` `_WEIGHT_LAYOUT_FIELDS`; the JSON-settable ones are `tile_k`,
`tile_n`, `TILES_IN_BLOCK_N`, `TILES_IN_BLOCK_K`, `TILES_IN_LOAD_N`, `TILES_IN_LOAD_K`,
`enable_scale_packing`). Otherwise 1x32 re-quantizes the raw weight with the static-offset K-by-F
`dma_transpose` inside the loop, and neuronx-cc rejects that: `[NCC_IBIR251] Static DMA that is in
a dynamic loop can only read from Internal tensor, but it reads from Input tensor` (`_load_apis.py`,
`load_tile_PE_Swizzle_1x32`). wrapX doesn't hit this: the shipped wrapX JSON sets phase1 n2k2 and
phase2 n4k3 at `"4096"` with no tail entries and ran e2e.
- The loop is compiled for every tail size whatever the replayed count, and a tail the JSON doesn't
  set runs its default entry. So under 1x32, a whole-block phase1/2 entry that changes any layout
  field from the tails' default fails to compile on every dense site, balanced and full-count
  included. That accounts for the `NCC_IBIR251` compile failures on phase-1/2 tilings in
  validation.md. Both shipped 1x32 phase1/phase2 `"4096"` entries keep N = K = load-N = 1 (the
  kernel's one-tile-per-block default) and change only the M blocking, which fits: the search can't
  reach anything else.
- The fix is to lock the tails: every phase1/phase2 tail entry takes the whole block's layout fields
  and keeps its own `TILES_IN_BLOCK_M` / `TILES_IN_LOAD_M`. Locked maps reach wider tilings. A
  hand-locked MoE-128E-dense-EP 1x32 JSON with phase1 `"4096"` m8n2k2 and phase2 m8n4k2, and the `"1024"` /
  `"2048"` entries locked to the same tile_k / tile_n / N / K / load-N, compiled and ran e2e. In an
  eager check, phase1 m32 with the tails on the same tile_n compiled with 0 raw-weight loads in
  dynamic blocks; a mismatched tile_n gave 32 and failed.
- **The engine locks.** The plugin's `lock_tails` runs inside `framework_json`, so every job's
  tuning text and every emitted / converted `*.ntt.json` carry, for each dense 1x32 phase1/2 whole
  block entry, tail entries for every `tail_sizes_for(B)` size with its layout fields (nkilib
  defaults fill whatever a map leaves unset; tails keep their own M fields). A whole-block layout
  move is therefore measured and shipped with its tails moved too, and a tail move on a layout field
  is overridden by the whole block's. The hit check runs on the locked map. Checked against nkilib
  defaults: whole-block-only maps get the same locked tails as the hand-locked JSON above.
  `results.jsonl` / `tuned.json` keep the unlocked entries (what the search chose).
- A hand-edited NTT JSON goes through the lock too when converted (`moe_json.py to-kct`, then any
  stage or `to-ntt`); writing one by hand for the e2e skips it, and a mismatch fails the e2e compile
  ~10 min into a cold start.

**What to expect (MoE-128E-dense-EP, 1x32).** Whole-block winners don't carry over to tails:
tune them as their own keys. A per-phase tail campaign, backward on top of a tuned whole block:
phase3 -13 / -16% (1024 / 2048), phase4 ~-6%, phase2 -2 / -4%, together -20 / -29% (call at that
count: 14133 -> 3273 us, 15567 -> 3526 us vs kernel defaults). Forward: gate_up `"2048"`
`spill_reload: false` -1.4%; the 1024 tail and both down tails kept defaults. This skill's round 2
(validation.md): backward at 9216 / 10240 rows 5092 / 6463 -> 4078 / 4791 us, -1.3..-2.0% step.
Confirm in titan.log that `tuned entries used:` lists every tail size you shipped.

### Step 4d: Routed experts: keep NTT's block size (manual override only)

Don't tune the routed block size B. NTT picks it from the call's shape: half the rows a balanced
expert gets (`tokens * top_k / num_experts / 2`), snapped to `ROUTED_BLOCK_SIZES` (MoE-128E-routed
TP2: 256, TP4: 512). That is the right default when the token distribution is unknown, and a
tuning run can't learn it: the capture run's routing (random init, a few steps) is not the
trained model's. Each expert pads its last block, so a B tuned on balanced routing over-pads
skewed experts. Run the campaign at NTT's B and leave `routed_block_size` out of the JSON.

**Manual override, if you know the token distribution** (router statistics or an in-graph
profile of the real run): set the forward tuning's `"routed_block_size"` (one of
`ROUTED_BLOCK_SIZES`, both directions). Phase block configs are keyed by B, so capture and run the campaign at that B (a JSON
tuned at 256 never applies at 512), then check titan.log for `tuned entries used: [<B>]`. Larger
blocks spread each block's weight load + transpose + quantize over more rows, at the cost of
more padding. Reference point, MoE-128E-routed TP2 standalone, balanced routing, default phase
configs:

| B | forward | backward | sum |
|---|---|---|---|
| 256 (NTT's default) | 7.74 ms | 25.74 ms | 33.48 ms |
| 512 | 5.61 ms | 21.00 ms | 26.61 ms (-20.5%) |
| 1024 | 6.62 ms | 21.86 ms | 28.48 ms |

The MoE-128E-routed TP2 result (`references/validation.md`) used a manual B=512. To seed a campaign at a new B,
re-key the old B's winners (`stage seeds --seed-json` takes any JSON keyed at that B).

### Step 4d2: Routed experts: stop the framework transposing the weights

Check the in-graph profile for `neuronxcc/private_nkl/transpose.py` on `transpose(all-gather)`
HLOs before more kernel tuning. For models that store expert weights backward-natural
(MoE-128E-routed, MoE-32E-biased-swish), an NTT that passes forward-natural views of those
parameters makes the op's `.contiguous()` transpose every all-gathered expert weight every layer,
again in the SAC recompute. MoE-128E-routed TP2: 159 ms of a 592 ms forward graph, 27% (~6.6
ms/layer), more than the attention kernel; after B and tilings were tuned, 256 -> 512 kernel
savings of ~4 ms/layer bought only 0.03 s/step. Current NTT passes routed 1x32 parameters as
K_BY_F instead, always (no tuning field); on an older NTT the transposes stay and no tuning removes
them. The K_BY_F load costs +0.5 ms/layer (5.62 -> 6.15 ms standalone) and moves the best gate_up
tiling (m4n3k4 -> m4n3k2), so tune the forward on an NTT that has it. Profile of that +0.5 ms
(standalone B=512): PE transposes -67% (MATMUL 4.62 -> 1.51 ms), then stalls on the per-expert
runtime-offset weight DMAs issued from GpSimd (EVENT_SEMAPHORE 0.75 -> 1.69 ms, TENSOR_SCALAR_ADDR
0.15 -> 0.55 ms); a kernel follow-up (hardware DGE or prefetching the next block's weights) should
make in-place faster than forward-natural.

### Step 4e: Profile the tuned step (required; routed and dense)

Tuned routed kernels drop off the critical path fast (Step 4d2). After each lever, take a device
profile of the run: torchtitan's profiler (`--profiling.enable_profiling`) with
`NEURON_PROFILE_DEVICE=1` (without it you get only system and host traces), traces under `<dump
folder>/profile_traces`, plus the run's NEFFs from the NEFF cache so neuron-explorer can resolve
them; `neuron-explorer view --output-format parquet`, then `scripts/ingraph_moe.py <parquet dir>`.
Per graph it lists MoE fwd/bwd, attention, dense MXFP8 linears and other NKI kernels with their
in-graph times. Spend effort on the critical path: at MoE-128E-routed TP2 that was the compiler
transposes (4d2), not the kernels; the dense attention projections were 2.5% of the forward graph.

All of 4d2 + Step 3 at a manual B=512 under K_BY_F, MoE-128E-routed SAC TP2 FSDP32 uBS2: 5.828 ->
4.038 s/step (-30.7%), `references/validation.md`.

### Step 4f: Decompose the whole step before more kernel tuning (required)

The MoE kernels are rarely most of the step. Before another campaign round, split the profiled
step (same capture and parquet export as Step 4e) with `scripts/step_profile.py`:

```bash
python scripts/step_profile.py execs <parquet dir>      # every NEFF execution of the step, by NEFF
python scripts/step_profile.py cc <parquet dir>         # collectives per graph: op, group, bytes, bus BW
python scripts/step_profile.py timeline <parquet dir> <fwd exec> <bwd exec>   # exclusive time per category
```

`timeline`'s `idle` is time with no compute instruction running: the engines wait, almost always on
a collective; read it next to `cc`. On MoE-128E-dense-EP (0.89 s/step after kernel tuning) the MoE
kernels were ~6% of the step; what was left sat outside the kernels:

| found | where | lever | step |
|---|---|---|---|
| 8 small executions between the fwd and bwd graphs: per-chunk lm_head all-gather + fp32 reduce-scatter (~165 ms) | `execs`, `cc` | loss chunking: out of scope (Scope rule 3); report it | not applied |
| 36 `ALLTOALL_V` per step, 12 of them in the SAC recompute (~107 ms) | `cc` | SAC saves NKI kernels with collectives (Scope rules levers) | 0.770 -> 0.665 s |
| remaining all-to-all-v: ~7 ms per 64 MiB dispatch, 35-39 ms combines waiting on the overloaded rank | `cc`, `timeline` idle | routing balance, FP8 dispatch; not a tiling | open |

Routed results and capture gotchas: `references/step_decomposition.md`.

### Step 4g: Routed experts: parallelism and batch are fixed

Kernel tuning can't buy what the layout costs: routed experts win with fewer, larger calls (no
expert TP, larger local batch). That changes the work per step, so it is out of scope (Scope rule
1): report it as a note only. Reference, MoE-128E-routed on one node: SAC TP2 FSDP32 uBS2 4.04 s
(4.09% MFU) vs FAC TP1 FSDP64 uBS4 8.77 s for 2x the tokens (8.26% MFU).

### Step 5: Step-time A/B (required)

Run baseline, tuned, baseline on the same instance (trace cache off, compile caches cleared),
>= 20 steps, step time = mean of steps 10-20:

- tuned run: `NeuronMXFP8GroupedExpertsConverter.Config(..., tuning_path=<tuned.ntt.json>)` in the
  recipe, or `KCT_MOE_TUNING_PATH=<tuned.ntt.json>` with `scripts/moe_capture` first on PYTHONPATH
  when the recipe can't pass it (e.g. a launcher builds the recipe for you);
- titan.log must say `Converted the NKI MoE experts to <scheme> MXFP8 kernels, tuned by <path>`
  and `MXFP8 MoE <dir>.<phase>_block_configs: ... tuned entries used: [<B>]` for every tuned phase;
- loss steps 1-3 within 5e-4 relative of the baseline;
- steady-state step time must beat both baselines by more than their sd.
- step time comes from `scripts/titan_ab.py` (steps 10-20) only; other parsers, such as a
  harness summary that averages from an earlier step, read a few ms differently.

**The baseline may already be tuned.** If the baseline's titan.log already says `tuned by <path>`
(the recipe or launcher sets `tuning_path` to a checked-in JSON), the campaign competes with that
JSON, not with the kernel defaults. A/B `tuned.ntt.json` against the run as configured first, before
any other lever: swap it in as `tuning_path` (or the file the entry points to), keep the bracketing
as-configured baselines, and add one untuned arm (`{}`) to show what the existing JSON buys. Finals
close to the seed standalone don't settle it. Ship only if the step beats the as-configured
baselines. Example: a 20B-class 32-expert biased-Swish TP2 SAC run already used a tuned JSON
(untuned 5.453 s, as configured 4.227 s); a fresh campaign converged to the same maps and measured
4.220 s in-graph, so the as-configured JSON stays.

Then select in-graph (required): A/B `kct.py variants --top 3` (whole variants v1..v3; two
sites, so cheap) and keep the fastest step, then swap one component at a time (forward vs backward
map, tails on/off) from the fastest. On MoE-128E-dense-EP the standalone rank-1 map was not the
in-graph winner (rank 2 won by 0.7%), and a forward map worth 0.8 ms/layer standalone was worth ~14
ms/step in-graph. Measured dead ends (don't spend runs on them):
`spill_reload: false` everywhere (+5% step), phase-3/4 DMA transposes on the tuned map (neutral),
the compiler opt level of the replay (-O1 vs -O2: identical kernel times) and graph-internal
operands (same ranking).

## Replay details by expert type and mode

`references/moe_results_table.md` has untuned vs tuned results for four SimpleFSDP MoE configs;
`examples/README.md` lists their tuned JSONs (tuned on one neuronx-cc and nkilib: re-tune for
another kernel or compiler version, use them only as `stage seeds`). The replay handles:
- pre-quantized experts (`-pq` keys) and replay routing (`moe_routing.py`, `manifest --site-kwargs`)
  from the routing-count capture (`KCT_MOE_ROUTING_DUMP`, `KCT_MOE_ROUTING_STEPS=N` for steps 1..N only,
  so the same untuned run can serve as the capture and the A/B baseline); see Gotchas;
- biased clamped-Swish experts (MoE-32E-biased-swish): captured gate/up + down biases, the activation and the three clamps go through NTT's ops; the
  fp32 golden follows NTT's formula (Swish x*sigmoid(1.702x), biases before the clamps, gate clamped above, up
  both sides, down bias scaled by the router score); bias gradients are checked;
- **backward weight layout as captured**: NTT's mxfp8_moe_bwd reads each weight in place, F_BY_K when the
  model stores expert weights backward-natural and passes permuted views of them (MoE-128E-routed,
  MoE-32E-biased-swish; `gate_up_natural` / `down_natural` on the bwd record), K_BY_F otherwise (models
  that store expert weights K_BY_F, e.g. MoE-64E-shared; neuron_ep dense). Replaying every call K_BY_F would
  tune a kernel path the backward-natural models don't run in training; re-capture if a dump lacks the fields;
- kernel ifmaps in the kernel's parameter order (biases by keyword would otherwise mis-bind NEFF inputs) and
  fp8 operands written as their uint8 bit pattern;
- `emit`'s choose() keeps up to 32 maps per site plus the baseline, so it finds a consistent combination
  even with 4 dense count sites sharing keys.

## Gates

- [ ] Calls captured from the real run; manifest keys re-derive.
- [ ] `doctor` PASS on the training environment.
- [ ] Every shipped entry passed correctness on the exact call, with `hits` all true.
- [ ] Finals: >= 3 interleaved reps on the exact call, baseline included.
- [ ] Step-time A/B with bracketing baselines, converter log line, loss check.
- [ ] Dense: tail sites in the manifest; under 1x32, every shipped phase1/2 tail entry on the whole
      block's weight layout; titan.log `tuned entries used:` lists every shipped tail size.

## Gotchas

- **The environment can ship an NTT newer than its nkilib** (the MoE module fails to import, or
  routed calls fail at trace with `[NCC_INKI016] num_valid_tokens (hardware dynamic block loop)
  requires single_expert_dense=True`): overlay a matching nkilib (a copy of the installed one with
  the `experimental/{matmul_mxfp8, mxfp_utils, mlp_mxfp8, moe_mxfp8, moe, quantize_mxfp8}` dirs
  replaced) first on PYTHONPATH for the capture, the tuning and every A/B run, and record it in the
  provenance.
- **Clear compile caches between A/B runs.** Besides /tmp/neff_cache, /tmp/local_cache and
  /tmp/neuron_backend, delete /tmp/torchinductor_* (TORCH_CACHING_PRECOMPILE packages),
  /tmp/hlo_cache and /tmp/nki_*, and give each run its own NKI_COMPILE_CACHE_URL. Otherwise a run
  loads another run's graphs (NCC_EVRF059, `AttributeError ... SimpleFSDPNeuronMXFP8FusedLinear_1`),
  or a tuned run silently reuses untuned kernels.
- **Block configs are keyed by block rows.** One JSON serves every MoE layer of that shape; a
  model with two MoE layer shapes that share a block size needs the larger-weight shape's entry.
- **Tails (dense experts):** `--tails` shifts the full-count site ids, and under 1x32 the phase1/2
  tails must keep the whole block's weight layout or the kernel fails with NCC_IBIR251 (Step 4c2).
- **A harness-legal tiling can still fail in the e2e graph** (NCC_IBIR251 seen on the MoE-128E-dense-EP
  backward): the step-time A/B is the final legality check; revert the offending phase entry.
- **Routed proxy:** NTT's block-table builder (`indexed_flatten`) needs T % 8192 == 0, so the plugin
  builds the tables on CPU in its layout and cross-checks NTT's builder on the exact call.
- **Routed block size follows the parallelism.** NTT picks `routed_block_size` from tokens per rank
  (MoE-128E-routed TP2: 256 rows, TP4: 512), so a JSON keyed `"512"` is silently unused at TP2
  (titan.log: `tuned entries used: []`). Re-capture per config; the key's tag (`-B256`) shows it.
- **Routed dynamic loop:** routed calls pass the live rows and a static prefix (`num_static_block`);
  the plugin replays both from the block tables, plus the backward op's zeroed gradient buffers.
  Check `doctor`: an nkilib older than the routed rewrite runs NTT's new op against old kernels.
- **Routed backward is PE-bound on operand transposes** after tuning (MoE-128E-routed TP2: 13.8 of
  22.9 ms PE per core in `_load_k_by_f_pe`); the DMA alternatives are `*_t_swizzle_mode` (`dgt`, `dgt_fast`).
- **Comparable baselines.** A run that loads a seed checkpoint and one that starts from random init
  have different loss (not step time). Compare loss only between runs with the same init; a "tuning
  changed step-1 loss" alarm was this. Untuned step times also move with the launcher (checkpoint,
  tokenizer, warm start): compare untuned vs tuned on the same instance.
- **One instance, one driver.** Every runner frees the cores at start; two sessions sharing an
  instance kill each other's runs. Use a lock file on the instance and prefix run tags.
- **Replay routing (routed sites).** Default: random and balanced (uniform top-k). Set it with
  `manifest --site-kwargs <file>` from `scripts/moe_routing.py`: `force-balance` (torchtitan's
  `debug.moe_force_load_balance` round-robin; every expert exactly T*k/E rows) or `counts` (the
  per-expert counts of a real run, from `KCT_MOE_ROUTING_DUMP=<file>` on the capture run: the hook
  diffs each MoE layer's `tokens_per_expert_E` around `forward_backward_step`; `counts` divides out
  AC recomputes and keeps the median-live-block layer). The routing changes the live blocks (and so
  how many blocks the dynamic loop runs), never B or `num_static_block` (NTT derives both from the
  shape). The proxy keeps the per-expert spread (every 8th expert of the sorted counts).
- **Pre-quantized experts** (`prequantize_weights=True`, routed 1x32): the capture records NTT's
  `mxfp8_moe_{fwd,bwd}_prequantized` calls; the replay builds the encodings with NTT's own
  `_quantize_both_orientations` and calls those ops. Keys carry `-pq`, so a pre-quantized and a
  bf16-weight campaign never share results.
- **nkilib test-harness defaults are not NTT's** (`spill_reload=False`, PE swizzle on every backward
  operand). Compare a kernel change against the tuned baseline through NTT's op (the plugin),
  not against the harness default.

## References

- `references/method.md`: why joint search, the proxy, stage budgets.
- `references/moe-mxfp8.md`: the plugin's keys, knobs and what acts per mode.
- `references/validation.md`: model labels and measured results (MoE-128E-dense-EP; MoE-128E-routed TP2/TP4).
- `references/moe_results_table.md`: same-node untuned vs tuned for the 4 SimpleFSDP MoE configs.
- `references/routed_moe_tp2_report.md`: how the MoE-128E-routed TP2 -30.7% was reached, step by step.
- `references/step_decomposition.md`: whole-step decompositions and the non-kernel levers they found.
- `examples/README.md`: the example tuned JSONs, their configs and compiler versions.
