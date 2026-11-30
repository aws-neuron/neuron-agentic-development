# Output format

## tuned.json

The framework's tuned-config file: a JSON object `{key: entry}`, written one entry per line and
sorted by key, so diffs between runs stay readable.

```json
{
  "3200x8192x5120_pe_1x32_kbyf_pe_1x32_kbyf": {"TILES_IN_BLOCK_K": 4, "TILES_IN_BLOCK_M": 13, "TILES_IN_BLOCK_N": 2, "TILES_IN_LOAD_M": 13, "TILES_IN_LOAD_N": 2, "spill_reload": true, "tile_k": 512, "tile_m": 128, "tile_n": 512},
  "4096x5120x6400_dgt_fast_pe_wrapx_kbyf": {"...": "..."}
}
```

- **Keys:** the kernel's own cache keys, re-derived by the plugin from the dumped call. Never
  hand-built.
- **Entries:** only fields the kernel's resolver passes as arguments. For matmul_mxfp8 that is
  tile_m/k/n, TILES_IN_BLOCK_M/N/K, TILES_IN_LOAD_M/N, spill_reload, psum_copy_in_ratio and
  strided_copy_swizzle_1x32_ratio.
- **Omitted keys:** a key whose best config didn't beat the kernel default by `--min-gain` is
  left out, so the kernel keeps its built-in behaviour for that call.
- **Scope:** one file per run (model × parallelism × micro-batch × recipe). Entries for shapes
  the run never calls are harmless and simply unused.

## tuned.provenance.json

Written next to the tuned file, and shipped with it.

| field | content |
|---|---|
| `global.neuronx_cc` | `neuronx-cc` version the measurements used (from every result line; must be one value; with several compilers the first is kept and `global.neuronx_cc_all` lists them, with a WARNING) |
| `global.neuronx_cc_at_emit` | compiler of the box that ran `emit` |
| `global.image` | environment tag: container image or environment name (`--image-tag`, `KCT_IMAGE_TAG`), if given |
| `global.libraries` | torch, torch-neuronx, nki, nkilib, torchao versions and paths |
| `global.tuned_on_host`, `global.date` | where and when |
| `keys.<key>` | shipped entry, the kernel's built-in cache entry, the stage it came from, and per site: kernel, count, calls/step, baseline and winner medians and n |
| `components` | per group of sites linked by shared keys: calls/step-weighted baseline vs winner, gain, shipped |
| `predicted_step_saving_ms` | Σ shipped (baseline − winner) × calls/step, in ms per training step |
| `manifest`, `results`, `stages`, `min_gain` | inputs of the emit |
| `skipped_sites` | sites with no shippable result, and why |

`ingraph` writes the same file next to its output, with `sites.<id>` holding every variant's
in-graph time, the winner, and its in-graph vs standalone numbers.

**Re-tune when `compiler` differs from the training environment's `neuronx-cc`.** The same entry
can compile to different code under another compiler version.

## results.jsonl

One line per measurement; it is the source of truth. `rank` and `emit` only read it:

`{job_id, site_id, stage, rep, entries, latency_us, status, err, compiler_version, ts_start,
ts, core, cap, check, neff, reused_neff, compile_s, wall_s, eng, hits}`

`status` is one of `ok | compile_fail | wrong_output | run_fail | infra_fail`. The file is
append-only, and `run` is resume-safe.
