# Example tuning JSONs

Each file is a `tuning_path` file for `NeuronMXFP8GroupedExpertsConverter.Config`, written by `kct.py emit`
or `kct.py variants` for one measured run. Results: `references/moe_results_table.md`,
`references/validation.md` and `references/routed_moe_tp2_report.md`.

Model labels:

| label | traits |
|---|---|
| MoE-128E-dense-EP | 128 experts, top-8, hidden 4096, expert FFN 1536; experts dense per rank under expert parallelism (neuron_ep), EP64; 6-layer cut |
| MoE-128E-routed | 128 experts, top-8, hidden 2048, expert FFN 768; routed (all experts on every rank) |
| MoE-32E-biased-swish | 32 experts, top-4, hidden 2880, expert FFN 2880; gate/up/down biases, clamped Swish (x*sigmoid(1.702x)) |
| MoE-64E-shared | 64 routed experts, top-6, + shared experts, hidden 2048, expert FFN 1408; expert weights stored K_BY_F-native |

All runs: one trn3 node, SimpleFSDP, torch.compile, sequence length 4096, MXFP8 NKI experts.

| file | model | layout (TP / FSDP / EP, AC, uBS) | scheme / weights | block rows | neuronx-cc |
|---|---|---|---|---|---|
| `moe-128e-dense-ep64_tp4_1x32.ntt.json` | MoE-128E-dense-EP | TP4 / FSDP16 / EP64, SAC, uBS1 | 1x32, bf16 weights (also serves the pre-quantized-linears arm) | 4096 + tails 1024, 2048 | 2.0.428545 |
| `moe-128e-routed_tp2_sac_b512_inplace.ntt.json` | MoE-128E-routed | TP2 / FSDP32 / EP1, SAC, uBS2 (GBS64) | 1x32, bf16 weights read in place; sets `routed_block_size: 512` | 512 | 2.0.427162 |
| `moe-32e-biased-swish_tp2_bf16w.ntt.json` | MoE-32E-biased-swish | TP2 / FSDP32 / EP1, SAC, uBS2 | 1x32, bf16 weights | 512 | 2.0.428545 |
| `moe-64e-shared_tp4_bf16w.ntt.json` | MoE-64E-shared | TP4 / FSDP16 / EP1, SAC, uBS4 | 1x32, bf16 weights | 1024 | 2.0.428545 |

One JSON per expert layout, plus the routed result of `references/routed_moe_tp2_report.md`. More routed
JSONs (TP4 and TP2, with their campaigns) ship as the eval cases'
`evals/neuron-nki-mxfp8-moe-config-tuning/data/*/tuned.ntt.json`.

Tilings are specific to the compiler, nkilib and torchtitan-neuron versions they were tuned with (and to
the block size, which follows the parallelism: a JSON keyed `"512"` is unused at a config whose block
size is 256). For another compiler or kernel version, or another model or layout, re-tune: use these
files only as `stage seeds` (`scripts/moe_json.py to-kct`, then `stage seeds --seed-json`), and compare
by step time (SKILL.md Step 5).
