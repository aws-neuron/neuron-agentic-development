# Step decomposition and the non-kernel levers (2026-11-07/08)

After the kernel campaigns of rounds 1-3 (`validation.md`) the MoE kernels were no longer most of either
model's step. This round split both steps from device profiles (`scripts/step_profile.py`, SKILL.md
Step 4f) and went after what was left. neuronx-cc 2.0.427162, one trn3 node, random init, step = mean
of steps 11-20, every A/B on the same instance. Model labels: `validation.md`.

MFU here is torchtitan's MXFP8 MFU: model FLOPs / (4 x the 158 TF/s BF16 peak), so 10% = 63 TF/s per rank.

Several levers below change the training config, the numerics or the loss chunking. Under the skill's
Scope rules they are reported as notes, never shipped as the tuned result; they are marked *out of scope*.

## Capturing the profile

Same capture as SKILL.md Step 4e (torchtitan's profiler with `NEURON_PROFILE_DEVICE=1`, then
`neuron-explorer view --output-format parquet`). Gotchas:

- Set only `NEURON_PROFILE_DEVICE=1`. Large `NEURON_RT_PROFILE_BUF_*_MB` buffers can fail with `Failed to
  start NRT profiling:4`.
- The default instruction buffer holds ~7.5M instructions, so a 48-layer joint fwd+bwd graph is truncated
  after ~1 s (the first layers are still representative). Check the export's warnings for dropped
  notifications: a truncated tail looks like a DMA-only gap.
- `neuron-explorer view` needs the session's NEFFs as a flat `neffs/*.neff` directory inside the session
  (the torchtitan profiler stores them as `profile_traces/neffs/<xx>/<yy>/`).

```bash
python scripts/step_profile.py execs <parquet dir>                 # NEFF executions of the step, by NEFF
python scripts/step_profile.py cc <parquet dir>                    # collectives per graph
python scripts/step_profile.py timeline <parquet dir> <exec> ...   # exclusive time per category; idle = waiting
python scripts/ingraph_moe.py <parquet dir>                        # in-graph time per kernel family
```

## MoE-128E-dense-EP, 6 layers, EP64 TP4 FSDP16 SAC SimpleFSDP, wrapX dense experts

Profile of the round-2 tuned step (0.870-0.890 s), rank 0, 848.8 ms of device time:

| what | ms | how found |
|---|---|---|
| backward graph | 489.9 | `execs` |
| forward graph | 180.4 | `execs` |
| 8 x (lm_head all-gather 3.7 + fp32 reduce-scatter 6 + 1 + compute), between the graphs | ~165 | `execs`: 8 executions of the same small NEFFs; `cc` "other" |
| of the graphs: EP `ALLTOALL_V` (64 ranks) | 431 (fwd 107, bwd 324) | `cc` |
| of the graphs: MoE kernels | ~53 | `ingraph_moe.py` |
| of the graphs: attention kernels | ~38 | `ingraph_moe.py` |
| forward graph with no compute instruction running (`idle`) | 123 of 180 | `timeline` |

36 all-to-all-v per step: forward dispatch + combine per layer (12), the same 12 again in the SAC
recompute, and 12 backward adjoints. A 64 MiB dispatch takes ~7 ms (8 GB/s bus bandwidth); backward
combines take 35-39 ms on 4 of 6 layers because every rank waits for the overloaded expert's backward
kernel (random-init router).

| change | kind | s/step | MFU | HBM |
|---|---|---|---|---|
| round-2 tuned wrapX JSON | | 0.890 | 2.58% | 9.64 GiB |
| + `--loss.num_chunks=1` (*out of scope*: loss chunking) | config | 0.770 (-13.5%) | 2.98% | 10.52 GiB |
| + SAC saves NKI kernels that contain collectives | framework | **0.665 (-25.3% total)** | **3.46%** | 11.25 GiB |

Step-1 loss 12.46684 in all three. The SAC change: every NKI kernel reaches the SAC policy as one
`nki_kernel_wrapper` higher-order op, so the neuron_ep dispatch/combine kernels were recomputed while
`all_to_all_single` is saved; the policy now saves any NKI kernel whose specialized config has
collectives. Numerics are unchanged (the saved outputs are what the recompute would produce); memory
rises by the saved receive buffers. If you implement it yourself, read `has_collectives` from the
specialized kernel config: the op's own `has_collectives` argument is the caller's default above
functionalization and is always False there (a first version that read it changed nothing). Check it in
`step_profile.py cc`: 24 `ALLTOALL_V` per step on this model, not 36.

Still open (the all-to-all is now ~half the step): MXFP8 dispatch (the dense kernel quantizes x along H,
so the dispatch could carry FP8 + E8M0 instead of BF16), balanced routing for benchmarking
(`--debug.moe_force_load_balance`), and `NEURON_RT_DBG_MAX_A2AV_BLOCK_SIZE` (8 vs 32 MiB: no change).

2026-11-08 follow-up: standalone, a dispatch at this size (64 MiB send per rank, balanced) takes 1.24 ms
(~54 GB/s); in the step it takes 6.4-10 ms with no collective overlapping it. With a random-init router
one rank receives ~8x the balanced payload (363-512 MB), so the time is set by that rank's link and by
waiting for its full-capacity expert call (bwd 29.2 ms, fwd 6.5 ms). After the SAC fix the all-to-all is
357 of 631 ms of device time. The remaining levers are routing balance and FP8 dispatch, not kernel tilings.

## MoE-128E-routed, routed 1x32 experts

The SAC TP2 FSDP32 uBS2 config (4.04 s tuned, 4.09%) is bound by per-call fixed costs. Device profile of
its first ~1 s (the 48-layer joint graph overflows the instruction buffer): FSDP all-gathers of the bf16
expert weights over the 32-rank group (30 GB per forward, 322 ms of collective time, ~180 ms with no
compute running), MoE forward kernels 5.4 ms/layer, attention 1.75 ms/layer, routing
(`find_nonzero_indices` + `indexed_flatten`) 0.7 ms/layer.

Layouts (*out of scope*: the layout is the user's; reported as notes; TP2-tuned JSON, B=512 unless noted):

| layout | s/step | MFU | HBM |
|---|---|---|---|
| SAC TP2 FSDP32 uBS2 | 4.04 | 4.09% | 23.2 GiB |
| SAC TP1 FSDP64 uBS2 | OOM | | |
| SAC TP2 FSDP32 uBS4 | OOM | | |
| FAC TP1 FSDP64 uBS4 | 9.29 | 7.79% | 16.3 GiB |
| FAC TP1 FSDP64 uBS4, `--loss.num_chunks=1` | OOM (16k x vocab fp32 logits) | | |
| FAC TP1 FSDP64 uBS4, TP1-tuned JSON | 8.77 | 8.26% | 16.3 GiB |
| + `--loss.num_chunks=4` | 8.71 | 8.31% | 18.8 GiB |
| + bf16 gradient reduce-scatter (numerics-changing) | 8.34 | 8.68% | 16.9 GiB |
| FAC TP1 FSDP64 uBS8 (B=1024 by NTT's heuristic, untuned) | OOM at step 2 | | 17.0 GiB at step 1 |
| FAC TP1 FSDP64 uBS4, pre-quantized experts (with or without pre-quantized linears) | NaN loss at step 1 | | |

BF16 at FAC TP1 uBS4 is 11.77 s (6.15% on the same MXFP8-peak scale): MXFP8 is 1.27x there.

TP1 campaign (capture of the FAC TP1 uBS4 run, T=16384, I=768, B=512; proxy screening, exact finals, 3
reps): forward 14.29 -> 12.37 ms per call (-13.4%), backward 121.1 -> 43.7 ms (-63.9%) against the kernel
defaults; in the step 9.29 -> 8.77 s (-5.6%) against the TP2 JSON, step-1 loss identical. The JSON is
not in `examples/`.

nkilib version matters: the numbers above use an nkilib with BF16 cross-block sums. An nkilib whose MoE
kernels sum dW, bias grads and the forward top-k output in FP32 HBM (read-modify-write) runs the same TP1
step in 9.55 s (+8.9%, 7.58% MFU), loss identical to 5 digits. Raising the on-chip FP32 dW budget from 32
to 40 KiB/partition changes nothing at TP1 (one expert's dW needs ~72 KiB). Re-tune on the nkilib you
train with.

Device profile of the TP1 FAC uBS4 layout (8-layer slice, tuned JSON, 4 loss chunks; 1.84 s of device
time): backward graph 1019 ms, forward graph 312 ms, the 4 eager loss chunks ~443 ms (bf16 lm_head GEMMs
over a ~152k vocabulary, ~0.5 s per step whatever the layer count, ~6% of the 48-layer step). Forward per
layer: MXFP8 MoE kernels 17.4 ms (12.4 ms standalone: ~40% in-graph penalty), `attention_cte` 10.2 ms
(~34% of the causal-attention BF16 roofline at 16k tokens/rank), fp32 router 2.8 ms, routing tables 1.9
ms, RoPE 1.5 ms; engines idle only 11 ms of 312 (FSDP all-gathers hidden at uBS4). With its backward and
the full-AC recompute, attention is about a quarter of the step: the next levers are the attention
kernel and the MoE in-graph penalty, not MoE tilings.

The remaining FSDP traffic at TP1 FAC uBS4 is per layer ~1.2 GB of bf16 expert all-gather twice (forward
+ full-AC recompute) and a 2.4 GB fp32 reduce-scatter. Pre-quantized expert weights would cut the
all-gathers ~4x, but that path produced NaN at step 1 at TP1 (it ran at TP4), and a bf16 gradient
reduce-scatter changes numerics.

Block size: the kernels accept only powers of two (128-4096), so the padding-free 640 (TP2) needs a kernel
change; standalone, B=512 beat 1024 at TP2 (bwd 15.6 vs 18.8 ms) and tied it at TP1 (fwd 13.4 ms); 2048 lost.

## What other MoE training stacks do, and what maps here

- **Bigger calls, no expert TP.** Published GPU recipes for this class of routed MoE run micro-batch 4-8,
  TP1, small EP, with fixed per-rank token budgets, graph capture, a fused grouped MLP and overlap. Same
  lesson here: TP1 uBS4 FAC is 1.9x the MFU of TP2 uBS2 SAC.
- **Fixed cost per block / per call matters more than peak FLOPs.** TPU grouped-matmul kernels load each
  weight tile once and pipeline across experts; the routed kernels here reload, re-transpose and
  re-quantize the expert's weights for every block (an expert-loop kernel path that reuses them did not
  win at B=512).
- **Quantize both orientations once, at the producer.** The routed backward's fp32 PE transposes of
  phases 3/4 are the largest kernel item left; emitting the token-axis FP8 copies in the forward /
  phase-1 drains is the structural fix (kernel work, not tuning).
- **FP8 dispatch, BF16 combine** for EP, and **save the dispatch for the backward** (the SAC change above).
- **Benchmark routing:** published MoE throughput numbers mostly force balanced routing; with a
  random-init router the MoE-128E-dense-EP critical path is the most loaded rank.
- **Measured MXFP8 MoE gains elsewhere are modest:** about 1.2-1.3x end to end on GPUs, ~1.15x for one
  MoE layer, ~1.12x FP8 over BF16 on TPU. 10% of the 4x-BF16 MXFP8 peak is ~40% of BF16 peak.

## Negative results (2026-11-08)

- FP32 HBM accumulation costs the routed kernels fwd +7% / bwd +16% at the old tilings (MoE-128E-routed
  TP2: step 4.037 -> 4.435 s); re-tuning recovers it standalone (bwd 22.6 vs 22.2 ms) but in the step
  only 4.435 -> 4.408 s.
- On-chip FP32 dW sums: +12% bwd. PSUM K-accumulation: no effect at tuned tilings (every phase's K fits
  one block). Spill guards in the forward / backward: neutral.
