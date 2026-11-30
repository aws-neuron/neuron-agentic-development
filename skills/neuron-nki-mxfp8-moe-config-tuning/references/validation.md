# Validation

## Model labels

The measured models are named by their traits, here and in every other file of this skill:

| label | experts | hidden | expert FFN | expert placement / traits | measured layouts |
|---|---|---|---|---|---|
| **MoE-128E-dense-EP** | 128, top-8 | 4096 | 1536 | dense per rank under expert parallelism (neuron_ep), EP64; measured as a 6-layer cut | TP4 FSDP16 EP64 |
| **MoE-128E-routed** | 128, top-8 | 2048 | 768 | routed: all experts on every rank; expert weights stored backward-natural | TP2, TP4 |
| **MoE-32E-biased-swish** | 32, top-4 | 2880 | 2880 | routed; gate/up/down biases, clamped Swish (x*sigmoid(1.702x)); weights stored backward-natural | TP2 |
| **MoE-64E-shared** | 64 routed, top-6, + shared experts | 2048 | 1408 | routed; expert weights stored K_BY_F-native | TP4 |

## MoE-128E-dense-EP 6 layers, EP64 TP4 SimpleFSDP, MXFP8 (1x32) dense experts (2026-11-04)

MoE-128E-dense-EP, 6 layers, TP4 FSDP16 EP64, SAC, SimpleFSDP, torch.compile, MXFP8 NKI experts; one
trn3.48xlarge, neuronx-cc 2.0.420725, with a newer nkilib as an overlay (the installed nkilib
predated the MoE block configs its NTT imports).

**Captured calls** (moe_capture): forward and backward, dense, D=4096, **F=1536**, one local
expert, receive buffer 65536 rows = 16 blocks of 4096, `num_static_block`=2. Deriving the shape
from the config gives I/TP=384; the run never makes that call.

### Kernel search (one campaign, 32 parallel jobs, ~66 min, 474 measurements)

Per call, device time (neuron-explorer on the kernel NEFF with the site's real operands), balanced
receive count (8192 rows = the static blocks):

| stage | forward µs | backward µs | notes |
|---|---|---|---|
| baseline (kernel defaults) | 1538 | 12331 | |
| stock (each phase alone, from the default) | 971 | 8688 | gate_up -36.9%; phase1 -11.5, phase2 -29.5, phase3 -21.9, phase4 -11.3% |
| greedy merge of stock's per-phase winners | 971 | 3376 | = per-phase coordinate descent, on the right call |
| fused (top-gainer combinations) | 952 | 3376 | |
| neighbors (one move, others at the best map) | 952 | 3250 | |
| ratios (strided-copy, psum ratio) | 952 | 3132 | phase3 strided_copy_swizzle_1x32_ratio=1.0 |
| fused2 | 952 | 3168 (best map unchanged) | |
| **finals (exact call, 3 interleaved reps)** | **951 (-38.2%)** | **3131 (-74.6%)** | reps within ±0.3% |
| a JSON tuned for the config-derived shape (F=384) | - | **compile_fail NCC_IBIR251** (3/3) | |

- Compile failures are results: 145 of 474 jobs (SBUF `NCC_IBIR229`, and `NCC_IBIR251` "static
  DMA in a dynamic loop reads an Input tensor" on many phase-1/2 K-by-F tilings). The replay hits
  the same IBIR251 the e2e graph does, so no shipped map can fail in the graph for that reason.
- Joint search over the greedy merge: -7.3% on the backward (3376 -> 3131 µs).

### Step time (20 steps, mean of steps 10-20; same compiler and overlay; two instances, A and B)

| run | instance | s/step | vs baseline | MoE tuning hit |
|---|---|---|---|---|
| baseline | B | 1.5634 (sd 0.0095) | | defaults |
| JSON tuned for the config-derived shape (F=384) | B | - | **fails to compile** (NCC_IBIR251, backward) | |
| tuned (emit) | A | 0.9338 (sd 0.0089) | **-40.3%** | all 6 phase entries used |
| tuned, second run | A | 0.9318 (sd 0.0077) | -40.4% | all 6 |
| tuned (early best map, before ratios) | B | 0.9351 (sd 0.0082) | -40.2% | all 6 |
| v2 (finals rank 2) | B | 0.9381 (sd 0.0093) | -40.0% | all 6 |
| greedy merge of per-phase winners (coordinate descent, right call) | B | 0.9464 (sd 0.0085) | -39.4% | 5 |
| **shipped: emit over balanced + full-count sites** (round-1 JSON, superseded by `examples/moe-128e-dense-ep64_tp4_1x32.ntt.json`) | A / B | **0.9325 / 0.9336** | **-40.3% / -40.2%** | 5 (fwd gate_up + bwd 1-4) |
| baseline 2 / 3 | A / B | 1.5614 / 1.5618 | -0.1% / -0.0% | |

Baselines agree within 0.1% across instances and time. The joint search beats the greedy merge by
13.5 ms/step (1.4%; > 1 sd of either run) and the shipped JSON is 1.67x faster per step than
the defaults.

Loss: step 1 identical, step 2 2.5e-5 relative, step 3 1.1e-3 (a chaotic random-init run; the
curves meet again by step 20: 3.318 vs 3.322).

### Full receive capacity (`--full-count`, all 16 blocks live), finals medians of 3

| | forward µs | backward µs |
|---|---|---|
| default | 14065 | 99142 |
| greedy merge | 7296 | 33164 |
| balanced-count emit | 7743 | 31551 (-68.2%) |
| shipped (emit over both counts) | 7296 | 31551 |

With both counts in the manifest, emit predicts 505 ms/step saved (measured ~630 ms); from the
balanced sites alone it predicted 59 ms.

The step gain is ~10x emit's balanced-count prediction of 59 ms because the replay times a balanced receive count
(2 static blocks), while the random-init router overloads experts, so the in-graph kernels run
most of the 16 blocks; every block runs the tuned tilings. Use `--full-count` to tune and check
at full capacity too. A trained (balanced) router would see a smaller, but still per-block, gain.

## Lessons folded into SKILL.md

1. Capture the call; never derive it (F=1536 vs 384).
2. Replay must include the dynamic block loop: a harness that times whole static blocks at
   another shape missed the IBIR251 legality failure.
3. Time the NEFF with real operands; wall-clock timing of the op is off by output allocations.
4. Search jointly: the combination stage is where the backward gain is, and neighbor/ratio rounds
   around the combined map add 7%.
5. Forward is worth tuning on the real call (-38%); "defaults are best" came from the wrong shape.

## Round 2 (2026-11-04): +5% target on the same config — critical path, tails, recipe arbitration

Same compiler/overlay; two more instances, C and D. Reference = round-1 shipped JSON (1x32, balanced + full count).

| run | instance | s/step | vs round-1 JSON (same instance) |
|---|---|---|---|
| round-1 JSON (1x32) | C | 0.9355 | |
| 1x32, full-count campaign emit (fc2) + tails | C | 0.9233 | -1.3% |
| 1x32, finals rank 2 (v2) + tails | C | 0.9168 | -2.0% |
| 1x32 v2 variants: phase-4 dma / no tails / round-1 bwd / fwd swaps | C/D | 0.9171-0.9262 | -1.0..-2.0% |
| 1x32 `spill_reload: false` (bwd / all) | D/C | 0.9645 / 0.9756 | +3.1% / +4.3% |
| wrapX untuned | D | 1.4495 | (vs 1x32 untuned 1.562: -7.2%) |
| **wrapX, full-count campaign (stock+fused)** (JSON not shipped) | C | **0.8696 / 0.8710** (2 runs) | **-7.0% / -6.9%** |

Loss steps 1-3 (wrapX vs 1x32 baseline): 12.09532/8.95827/16.25570 vs 12.09531/8.95908/16.25587.
Vs the untuned 1x32 run of round 1 (1.562 s) the shipped wrapX JSON is 1.80x per step.

Findings:
- In-graph (rank-0 device profile of the round-1 JSON): most layers' MoE backward ~4 ms, one ~44 ms
  near-full-capacity call; EP all-to-all makes every rank wait for it. The 44 ms call runs the same
  instructions as standalone full count (614k vs 598k) but 1.38x slower; engine assignment of
  copies differs (Vector-only in-graph). Not explained by compiler opt level (-O1/-O2 identical
  standalone), graph-internal operands (+2.9 ms constant) or spill traffic.
- Full-count search (1x32): fwd 7296 -> 6475 us, bwd 31551 -> 30427 us; tails (1024/2048-row last
  blocks, previously defaults): bwd at 9216/10240 rows 5092/6463 -> 4078/4791 us. Step: -1.3..-2.0%.
- wrapX: untuned already -7% step; standalone tuned per call ~ 1x32 (bwd 29.7 vs 30.4 ms, fwd 6.6
  vs 6.5 ms), but -5% more step time: the in-graph penalty is the scheme's, so arbitrate the recipe
  by step time (SKILL.md Step 4b).

## MoE-128E-routed SAC TP2 FSDP32 EP1 uBS2 GBS64, routed 1x32 (2026-11-06)

MoE-128E-routed, SAC, TP2 FSDP32 EP1, uBS2 GBS64, SimpleFSDP, torch.compile, MXFP8 1x32 routed NKI
experts; one trn3 node, neuronx-cc 2.0.427162. Step = mean of steps 10-20 (titan_ab.py); runs with
random init (seed-checkpoint runs give the same untuned step, 5.824 vs 5.828, and their own
bitwise-reproducible loss).

| run | NTT | s/step | vs untuned | loss steps 1-3 |
|---|---|---|---|---|
| untuned (B=256 by NTT's heuristic) | before `routed_block_size` | 5.8275 | | 12.40439 / 12.39526 / 12.37420 |
| B=256: tuned bwd | same | 4.4877 | -23.0% | identical step 1 |
| B=256: tuned fwd + bwd | same | 4.4614 | -23.4% | identical step 1 |
| pre-quantized weights + the same JSON | same | 4.8061 | -17.5% | |
| B=512, untuned (`routed_block_size`) | with `routed_block_size` | 5.3737 | -7.8% | 4e-6 |
| B=512 + tuned (B=256 bwd winners re-keyed) | same | 4.4282 | -24.0% | 6e-6 |
| B=512 + tuned + fwd gate_up | same | 4.4295 / 4.4328 | -24.0% | |
| + weights in place (fwd reads the params K_BY_F, no transpose; then an opt-in field, now always on) | same | 4.2049 | -27.8% | |
| **+ re-tuned bwd p1/p2/p4 m4 + fwd gate_up m4n3k2 under K_BY_F** (`examples/moe-128e-routed_tp2_sac_b512_inplace.ntt.json`) | same | **4.0377** | **-30.7%** | 12.40430 (4e-6) |

Kernel level (exact call, this skill's replay): bwd 54.49 -> 25.14 ms per call at B=256 (-53.9%); fwd
6.91 -> 6.39 ms (-7.5%). B=512 (standalone checks): fwd 5.62 / bwd 16.25 ms tuned.

What decided it (in-graph device profile, Step 4e): after the kernel tuning the MoE
kernels were no longer the critical path (B=512 kernel -4 ms/layer bought 0.03 s/step). The forward
graph's largest item was compiler transposes (`neuronxcc/private_nkl/transpose.py`, `transpose(all-gather)`):
27% of the forward graph, ~6.6 ms/layer, materialising the FSDP-gathered expert weights from the
parameter layout (backward-natural [E,D,2,F]/[E,F,D]) into the forward kernel's [E,F,2,D]/[E,D,F]. The
forward kernel already reads K_BY_F weights in place; NTT now passes the parameters straight through
for routed 1x32 (+0.5 ms/layer kernel cost, -6.6 ms/layer transpose).

The NTT features used here, both now in NTT: the forward tuning field `routed_block_size` (block size,
both directions), and routed 1x32 weights always passed in place (K_BY_F weight descriptors, no permute
copy). The block-size lookup in the traced `mxfp8_routed_moe` is
`torch.compiler.assume_constant_result` (Dynamo cannot trace json).

Dead ends: pre-quantized weights with the bf16-tuned JSON (+0.35 s); dense attention-linear tuning
(0.6 ms/layer of the step); a B=512 JSON tuned at TP4 (fwd gate_up hurts at I_TP=384).

**Confirmation runs (same instance, 2026-11-06, mean steps 10-20):**

| run | step (s) | loss step 1 |
|---|---|---|
| untuned, NTT before these features | 5.8275 | 12.4044 |
| untuned, NTT with the features as opt-in fields, no JSON (control) | 5.8265 | 12.4044 |
| best (b512 + weights in place + tilings) | 4.0377 | 12.4043 |
| best, repeat | 4.0349 | 12.4043 |
| best + attention-kernel cache | 4.0454 | 12.4043 |

With no JSON, the features (then opt-in) left the baseline unchanged. NTT has since made in-place weights the routed 1x32 default; untuned with that default is not measured. The tuned result reproduces within 0.01 s (-30.7%). The attention cache is neutral. The device profile of the final config failed to start (`Failed to start NRT profiling:4`, with NEURON_RT_PROFILE_BUF_INSTRUCTION_MB=2048); the earlier profiles used smaller buffers.

## Round 4 (2026-11-07/08): framework levers and nkilib version on top of the tuned JSONs

neuronx-cc 2.0.427162; an nkilib that sums the routed top-k output and the gradients in FP32 HBM; NTT
with in-place routed weights. Reference = an earlier set of tuned JSONs on the same stack. Mean of
steps 10-20. Rows marked *out of scope* change numerics or the loss (Scope rules 2-3 in SKILL.md):
reported as evidence, never shipped by this skill.

**MoE-128E-dense-EP, 6 layers, EP64 TP4 SimpleFSDP:**

| run | s/step | vs reference |
|---|---|---|
| reference 1x32 JSON | 0.8975 | |
| strided_copy_swizzle_1x32_ratio 1.0 / 0.5 on bwd phases 3/4, or all phases | 0.894-0.897 | neutral |
| round-2 wrapX JSON | 0.8782 | -2.2% |
| wrapX + lm_head gathered once in the chunked loss (*out of scope*) | 0.8138 | -9.3% |
| same + bf16 accumulation (*out of scope*) | 0.8211 | neutral on dense |
| a round-4 wrapX campaign JSON (standalone bwd -70% at full capacity), same loss change | 0.8233 | worse in-graph than round 2's |
| wrapX + gather-once + SAC saves NKI collective kernels + `--loss.num_chunks=1` (*out of scope*) | **0.6802** | -24.2% |
| same with 8 loss chunks | 0.7129 | -20.6% |

Profile (reference config, one core): busy ~28% of the 886 ms step; the backward graph is 511 ms with
180 ms busy (the EP all-to-all waits on the most loaded rank); 16 standalone all-gather /
reduce-scatter graphs (157 ms) are the eager chunked loss re-gathering lm_head per chunk under
SimpleFSDP. Step decomposition: `step_decomposition.md`.

**MoE-128E-routed TP4 FSDP16 SimpleFSDP, routed 1x32:**

| run | s/step | vs reference (4.649 s) |
|---|---|---|
| in-place weights + re-tuned bwd (this skill) | 4.581 | -1.5% |
| + gather-once loss (*out of scope*) | 4.548 | -2.2% |
| + bf16 accumulation (*out of scope*) | 4.150 | -10.7% |
| + SAC collective save + `--loss.num_chunks=1` (*out of scope*) | 4.112 | -11.5% |
| pre-quantized experts: reference JSON minus TILES_IN_LOAD_K / after-optimizer schedule / own campaign JSON | 4.999 / 5.021 / 4.762 | slower than the fused path |
| `routed_block_size` 1024 / 256 (default tilings) | 5.185 / 5.311 | NTT's default 512 is right |
| routed wrapX, untuned | 8.205 | trap: arbitrate the scheme on dense experts only |
| block-rows forward output (kernel writes block rows, NTT gathers top-k) | 5.435 / 5.494 | slower in-graph; the [N*B, H] block-row buffer is the cost |

**MoE-128E-routed TP2 FSDP32 (round 3's config):** the round-3 JSON runs 4.437 s on the FP32-accumulation
nkilib (4.038 s on the earlier one; fwd +7%, bwd +16% at the old tilings): re-tune on the nkilib you
train with. Re-tuning there recovers it standalone (bwd 22.6 ms vs 22.2 ms with bf16 accumulation at the
old tiling), but the step moved only 4.435 -> 4.408 s.

Standalone (exact call): MoE-128E-routed TP4 pre-quantized fwd 10.81 -> 9.67 ms, bwd 50.07 -> 26.41 ms;
fused in-place bwd 42.1 -> 25.7 ms; the forward is insensitive to tilings (the read-modify-write
output scatter on the software DGE is 58% of the forward graph). MoE-128E-dense-EP bwd with a phase-1
row split: 12.41 -> 11.27 ms (-9%) at the default config, but every phase-1 config tried then fails the
in-graph compile (NCC_IBIR251).

Output scatter bound (MoE-128E-routed TP4, best stack above, 4.112 s): removing the scatter (wrong
numerics) gives 3.599 s (-22.6% vs reference); an exact slot output (each (token, k) row to its own
slot by plain indirect DMA, NTT sums top-k) gives 4.294 s. The per-row indirect (software DGE) DMA is
the cost whichever way the rows are written; no tuning knob reaches it.

Dead ends: strided copy on dense; dense phase-1 split (in-graph compile); routed wrapX; block size
256/1024; pre-quantized experts at TP4; block-rows forward output; on-chip FP32 dW sums (+12% bwd);
PSUM K-accumulation (every phase's K fits one block at tuned tilings).

## Release validation (2026-11-11): MoE-128E-routed TP4, a fresh campaign with the released scripts

These runs follow SKILL.md Steps 1-5 as released: `setup_env.sh --dry-run` and `doctor` (all PASS, nothing to
install), capture, `moe_routing.py counts`, manifest with `--calls s00=96,s01=48 --proxy 8 --site-kwargs`,
the stages, finals and emit. The campaign took 40 min on one node. It is frozen as the eval case
`evals/neuron-nki-mxfp8-moe-config-tuning/data/MOE-128E-ROUTED-TP4`.

The run is MoE-128E-routed, TP4 FSDP16 EP1, SimpleFSDP, full AC, uBS4, GBS64, seq 4096, 1x32 bf16 weights,
B=512, neuronx-cc 2.0.428545. Each row is 30 steps, step time = mean of steps 10-20 (`titan_ab.py`):

| run | s/step | vs untuned |
|---|---|---|
| BF16 (no MXFP8) | 6.215 | |
| MXFP8 untuned (empty tuning JSON), before | 5.066 | |
| **MXFP8 + this campaign's `tuned.ntt.json`** | **4.654** | **-8.1% (1.088x); 1.34x vs BF16** |
| MXFP8 untuned, after | 5.064 | |
| MXFP8 + the checked-in JSON (earlier multi-round campaigns) | 4.637 | -8.5% |

- Loss steps 1-3 are bit-identical across the MXFP8 runs. `titan_ab.py` lists all 4 shipped backward phase
  entries as used; the untuned runs use none.
- The forward gained +0.9% standalone, below `--min-gain 0.01`, so it kept its defaults.
- The backward gained 40.7% standalone. The predicted saving was 959 ms/step; 411 ms appeared in-graph (43%).
- One 40-minute campaign comes within 0.4% of the checked-in JSON's step time (its 4 backward entries also all used).
