# kct: kernel config tuning scripts

`kct.py` is the engine and `kct_worker.py` the per-job subprocess. `plugins/<kernel>.py`
holds the kernel-specific parts; `plugins/matmul_mxfp8.py` is the first plugin.
`ingraph_times.py` turns device profiles of the training job into per-site in-graph times for
`kct.py ingraph` (needs pandas + pyarrow). `titan_ab.py` summarises A/B runs from their `titan.log`
(step time and sd over steps 10–20, MFU, loss 1–3, tuned-key hits). Python 3, stdlib only on the
host side. The worker needs the Neuron SDK (torch, torch-neuronx, nki, `neuron-explorer`) plus
nkilib, torchao and torchtitan with the tuned-config support; `setup_env.sh` checks and installs
the last three.

Run everything on the Trainium instance, inside the Python environment that runs training, so jobs
compile with the training compiler.

`setup_env.sh [--dry-run] [--python PY] [--nkilib SRC] [--torchao SRC] [--torchtitan SRC]`: checks
the dependencies with `kct.py doctor --deps-only`, installs only the failing ones into that
environment (SDK packages pinned), re-checks, and prints `RESOLVED:KCT_PYTHON=<python>`. A source is
a pip requirement, a `git+https://…@<branch>` URL or a local path. Exit 0 ready, 2 no Neuron SDK /
pip failure, 3 still missing.

## Quick start

```bash
S=<skill>/scripts; W=$PWD/kct; mkdir -p $W && cd $W
bash $S/setup_env.sh                                     # once: dependencies (non-interactive; --dry-run previews)

# 0. capture the calls: run the real job for 2-3 steps with the dump on (rank 0 writes it)
MXFP8_NKI_TUNED_CONFIGS_DUMP=$W/dump.jsonl MXFP8_NKI_TUNED_CONFIGS_LOG=1 <training command>

python $S/kct.py doctor --expect-compiler 2.0.415950      # prefix of the training environment's `pip show neuronx-cc` Version; must PASS
python $S/kct.py manifest --dump dump.jsonl --out manifest.json

R=results.jsonl; M=manifest.json
step() {  # step <stage> [plan args...]
  python $S/kct.py plan --manifest $M --stage "$@" --results $R --out jobs_$1.jsonl
  python $S/kct.py run  --manifest $M --jobs jobs_$1.jsonl --results $R      # --parallel 32 by default
  python $S/kct.py rank --manifest $M --results $R
}
step baseline
step stock
# step seeds --seed-json previous_tuned.json   # optional: measure an existing tuned JSON as candidates
step fused                                     # pairs from stock, so neighbours start from the best pair
step neighbors                                 # one phase varied, the other held at the best pair
step neighbors --tag neighbors2 --per-key-cap 16   # skips keys whose last round gained < --stop-gain (1%)
step ratios
step fused --tag fused2
step finals

python $S/kct.py emit --manifest manifest.json --results $R --out tuned.json --min-gain 0.01
```

## Subcommands

| command | what it does |
|---|---|
| `doctor [--expect-compiler V] [--image-tag T] [--out doctor.json] [--deps-only]` | neuronx-cc version, torch/torch-neuronx/nki/nkilib/torchao paths and versions, torchtitan's `--mxfp8_matmul_configs` hook, the nkilib resolver and dump hook, torchao NKI ops, `neuron-explorer`, device count, and that workers run with `NKI_ENABLE_TRACE_CACHE=0`. Exits 1 on any FAIL. A compiler mismatch is a FAIL: do not tune on it. `--deps-only` checks just the packages and plumbing (no devices or profiler) |
| `manifest --dump D [D...] --out M [--executed LOG] [--drop-unsharded W] [--keep-trace-only]` | Dedupes dump records into sites (`id`, `kernel`, `operands`, `kwargs`, `keys`, `count`, `calls`, `fullsig`) and prints a table. `count` = identical records (trace-time). `calls` = executed calls per training step, from the periodic (per-layer) blocks of the call order; it is the site's weight (`count` when the order has no repeating block). The manifest also keeps `call_order` (kept site id per dumped call, in order) for in-graph attribution (`ingraph_times.py`). `fullsig` hashes kernel + operands + kwargs, so two sites that share a key but differ in another argument stay separate. The plugin re-derives every key from the dumped kwargs and drops sites whose keys don't match the dump or whose operand layout it can't synthesise. |
| `plan --manifest M --stage S [--results R] --out J` | Writes jobs `{job_id, site_id, phase_entries: {key: entry\|null}, rep, stage}`. `null` = kernel default. Never re-plans a phase-entry map that already has a non-infra result (except baseline/finals, which are re-measured on purpose). |
| `run --manifest M --jobs J --results R [--parallel 32] [--cores auto] [--reps 1] [--timeout 900] [--workdir DIR]` | Executes jobs, one subprocess per job, pinned via `NEURON_RT_VISIBLE_CORES`. Resume-safe: job_ids already in `R` are skipped (`--retry-infra` re-runs those that only have `infra_fail`). Prints items/min at the end. |
| `rank --manifest M --results R [--stage S] [--per-key N]` | Per site: baseline median, best median, gain; per stage: jobs, measurements, minutes, items/min, statuses; failures grouped by type and message. |
| `emit --manifest M --results R --out tuned.json [--min-gain 0.01] [--min-n 3] [--stages finals2]` | `--stages` takes stage names or job_id tags: the default `finals` already pools every finals round (`finals2`, `finals_ref`, ...: their jobs all have stage `finals`); a tag (`finals2`) selects only that round, so `--stages finals,finals_ref` is redundant. Picks winners by median over `finals` results and writes `tuned.json` (one entry per line, sorted) and `tuned.provenance.json`. |
| `swaps --manifest M --base G.json --other E.json --out-dir D` | Step-time arbitration between two tuned JSONs of one campaign (typically `ingraph` vs `emit`): for every component (sites linked by shared keys) on which they differ, `D/swap_<sites>.json` = G with that component from E, plus `swap_all.json`; printed heaviest (calls/step) first. A/B them; ship the fastest step. |
| `merge --tuned A.json B.json ... --out model.json` | One tuned JSON from several campaigns (e.g. recipe x batch size of one model). Keys encode shape and recipe, so campaigns rarely share keys; a shared key must have the same entry in every file, else it fails and names the key (then ship one file per cell). |

### Manifest filters

- Trace-only sites are dropped **by default**, with a loud WARNING naming them. A site is flagged when
  its count is <= median count / 10 (traced once per compile vs. executed once per layer); the
  reason also names an un-sharded weight match when there is one (its `[out, in]` is another,
  10x-more-frequent site's weight with one dim multiplied by an integer, the TP degree). An eager
  dump where every count is 1 drops nothing. `--keep-trace-only` keeps them (still warned).
  Confirm with `--executed` or `--drop-unsharded` when you have the training log.
- `--executed LOG [LOG...]`: files of executed keys, either `MXFP8_AUTOTUNE ... key=<key> ...` log
  lines or dump/JSONL lines with `keys`. Sites none of whose keys appear are dropped as trace-only.
  This is the simplest way to remove trace-time calls on un-sharded shapes.
- `--drop-unsharded 25600x5120,5120x25600`: drop sites whose linear weight `[out, in]` is one of
  these (the un-sharded model dims that only appear while tracing).
- `--keep REGEX` / `--drop REGEX`: keep only / drop sites whose id, kernel, fullsig or any key
  matches.
- `--keep-invalid`: keep sites the plugin flags as untunable (they will fail in `run`).

### Stages (`plan --stage`)

| stage | jobs | knobs |
|---|---|---|
| `baseline` | the all-default map per site, `--reps` (default 3) | `--base-overlay tuned.json` makes an existing tuned JSON the baseline |
| `stock` | plugin-sampled configs per key, other phases at default | `--per-key-cap` (matmul_mxfp8: 48 = 24 tilings x spill on/off) |
| `seeds` | optional, after `stock` (or first, when a tuned JSON from the same or a similar run exists): every distinct map buildable from `--seed-json a.json[,b.json]` for the site's keys. Single-phase sites: `{key: entry}`. Multi-phase sites: each file's full map plus each of its phases alone with the others at default. Entries the plugin's `legal()` rejects (including `TILES_IN_LOAD_K`) are skipped and printed. Jobs and results carry `seed_src` (the file name(s)); results count as screening results, so `fused`, `neighbors` (which expand around a seed winner) and `finals` use them, and `rank` prints `from seeds: <file>` for a winning seed map | `--seed-json` (required) |
| `neighbors` | one-move neighbours of each key's top `--top` (3), taken under the cap by interleaving (family x seed) groups so no knob family is starved; the plugin orders each family by prior (matmul_mxfp8: balanced block counts and exact-divisor tile_n first, then nearest to the seed). On multi-phase sites the other phase is held at the site's best measured map (`--seed-context best`, default; `default` = kernel default) | `--per-key-cap` (36); `--tag neighbors2` for later rounds; `--stop-gain 0.01` skips a key whose last neighbors round improved its site by < 1% |
| `ratios` | the plugin's ratio knobs on the top `--top` (3) | |
| `fused` | multi-phase sites only: top-k x top-k phase pairs (`--top`, default 4, plus the default) measured in the fused kernel. Each phase's top-k comes from the best-pair context first, then the default context, then (for a shared key) its owner site's ranking | `--tag fused2` for a second round |
| `finals` | per site: baseline + top `--top` (4) by screening latency, `--reps` (default 3), rep-major order. For keys shared by several sites (e.g. a forward key that is also a prequant dX key), each site also gets the other sites' picks for that key (`--cross-cap`). | `--tag finals2` to re-run |

Keys shared by several sites (a prequant forward key that is also a fused dX key) are screened
once, in the site with the fewest phases; the other sites get them through `fused` and `finals`.
`--screen-shared-everywhere` restores per-site screening. Jobs carry `tag` (job_id prefix) and
`varies` (the phase keys the job changes vs. its context), which `rank` and the stop rule use.

### How a job runs

1. `run` builds and caches each site's operands and fp32 CPU reference once
   (`<workdir>/cache/<fullsig>/`, a `prepare` worker per site; pre-quantized operands are quantized on
   device with torchao's `quantize_mx_nki`). The cache records the fullsig and shapes and is rebuilt
   on any mismatch. `--workdir` defaults to `<dir of --results>/work`, so two campaigns never share
   job dirs, NEFFs or operands.
2. A `job` worker (`NKI_ENABLE_TRACE_CACHE=0`, a per-job `TORCH_NEURONX_NEFF_CACHE_DIR` so it
   compiles fresh and the NEFF is easy to find, dump env removed) loads the
   operands, applies the job's entries through the kernel's resolver overlay exactly as the
   framework does, runs the call once, checks it against the reference and reports the kernel
   NEFF.
3. `run` profiles the NEFF on the same core with one `neuron-explorer capture --profile-nth-exec=2
   --num-exec=2*(reps+1)` call, drops the first profiled execution (the 2nd execution of a fresh load
   read 1.5-3.6x high on a quarter to a third of captures), and appends one result line per remaining
   execution, from `total_time` in `neuron-explorer view --output-format summary-json`.
4. If an earlier job already compiled the same (site, phase entries), its NEFF is re-captured
   instead of recompiled (`--no-reuse-neff` turns this off). This makes baseline/finals reps cheap.

Result line: `{job_id, site_id, fullsig, stage, tag, varies, rep, entries, latency_us, status, err,
err_code, err_msg, compiler_version, ts_start, ts, core, cap, check, neff, reused_neff, compile_s,
wall_s, eng, hits}`, with `status` one of `ok | compile_fail | wrong_output | run_fail | infra_fail`.
Kernel validation failures (`kernel_assert`, `NCC_INKI*`, `lower_func failed`) and compiler errors
are `compile_fail` even when torch-neuronx raises them from the dispatch. `err_code` is the first
`NCC_*` code (from the exception, else the worker log) or the exception type; `err_msg` is that one
line with torch-neuronx's `cache_key=...` repr stripped. `rank` groups failures by
`(status, err_code, varied phase)` and prints per-round (`tag`) jobs, busy minutes and items/min, the
best map of every site with all phases (`default` for null), and each neighbors round's gain per key. Each `run` also appends its
environment (compiler, library paths, host, image) to `<results>.env.jsonl`; `emit` copies it into
the provenance file.

### In-graph selection (`variants` -> profiles -> `ingraph`)

Standalone finals can't separate near-ties (0-2%) that differ by 6-13% in-graph, notably on fused
backward kernels. To pick by in-graph time instead:

```bash
python $S/kct.py variants --manifest M --results R --top 3 --phase-default \
    --extra-variant E=tuned.json --out-dir V/
#   V/base.json, V/v1..v3.json, V/E.json, V/v1-p0def.json, V/v1-p1def.json, V/variants.json
# run a 16-layer device profile of each V/<variant>.json in the training job, export parquet, then
python $S/ingraph_times.py --manifest M \
    --profile base=<dir> --profile v1=<dir> ... --out T.csv               # works for any framework's profile
python $S/kct.py ingraph --manifest M --variants V/variants.json --times T.csv --out tuned_ingraph.json
```

- `variants`: variant `v<i>` takes every site's i-th best finals map by median (its best map if it
  has fewer finalists); `base` is all defaults. A shared key is written once per variant (the
  heavier site's pick); `variants.json` records each site's `picked` map, the `entries` it actually
  runs with, any `conflicts`, its rank and standalone medians.
- `--phase-default` adds, for multi-phase (fused) sites, v1 with one phase at the kernel default:
  `v1-p<j>def` sets phase j of every fused site at once (each site's kernel is read separately in
  the profile, so one variant covers all sites unless they share a key; `--phase-default per-site`
  writes `v1-<site>-p<j>def` instead). Use it when a site's top maps all share a phase entry, which
  the `v<i>` variants then never vary.
- `--extra-variant name=file.json` adds a hand-made tuned JSON (e.g. "v1 with this dX reverted");
  it is recorded in `variants.json` like the generated ones, with its finals median where measured.
- The extractor needs no model knowledge: the manifest's `call_order` gives each graph's per-layer
  call sequence (forward; backward, with full AC's forward recompute), and the sites' MX GFLOP
  (from their keys) line profiled invocations up with it. A framework without such a tool writes
  T.csv by any means; `ingraph` only needs `variant,site_id,ingraph_us`.
- `ingraph`: T.csv has columns `variant,site_id,ingraph_us` (median over layers). Per site the
  options are the distinct maps it ran with across variants. Sites sharing keys are chosen jointly by
  calls/step-weighted in-graph time (as in emit). A map that ran in several variants (e.g. a site whose
  v1 equals its default) is scored by the median of its readings, the baseline included. A group
  keeps the default unless it beats the
  `--baseline-variant` (default `base`) by `--min-gain`. `tuned_ingraph.provenance.json` lists, per
  site, every variant's in-graph time, the winner, and its in-graph vs standalone numbers.
- Only measured maps are candidates. To try "keep this site's dX entry, revert its dW", add a
  variant JSON that does it, and a row for it in T.csv and `variants.json`.

### emit rules

- Per site, the options are the `finals` phase-entry maps with at least `--min-n` passing reps,
  scored by their median.
- Sites that share a key are chosen jointly. emit minimises `sum(calls x median)` over consistent
  choices (one entry per key), so fused-pair winners set the backward keys, and a forward key that
  collides with a dX key is resolved by the calls/step-weighted total. emit and ingraph print the predicted saving per training step (`predicted_step_saving_ms` in the provenance).
- A group ships only if it beats its all-default baseline by at least `--min-gain`; otherwise its
  keys are omitted (kernel default).
- `tuned.provenance.json` holds, per key, the entry, the built-in cache entry, and per site the
  baseline and winner medians and n. Globally it holds neuronx-cc (from the results), image tag
  (`--image-tag`, `KCT_IMAGE_TAG` or the run env), library versions and paths, host and date.

## Plugin API (`plugins/<kernel>.py`)

```python
KERNELS = ("matmul_mxfp8", "matmul_mxfp8_backward")    # dump 'kernel' values handled
FIELDS = {...}                                          # knob -> description / legal values
def site_phases(site) -> list[str]                      # keys the site resolves (1 fwd, 2 bwd)
def baseline_entry(key) -> dict | None                  # the kernel's built-in cache entry
def candidates(site, stage, ranked, args) -> list[dict[str, dict | None]] | None
    # stock / neighbors / ratios; None = let the engine handle the stage (baseline/fused/finals)
    # ranked = {"context": {key: entry|None}, "owned": set(keys),
    #           "by_key": {key: [{"entry", "latency_us", "median_us", "n"}...]}, "tried": {key: set(sig)}}
    # return maps that differ from context in one owned key
# optional: entry_legal(site, key, entry) -> (ok, why)  # used to filter seed-file entries
def prepare(site, cache_dir) -> dict                    # build + cache operands and CPU reference (device)
def build(site, cache_dir) -> ctx                       # operands on device + reference
def call(ctx, entries) -> list[tensor]                  # the framework's call with entries as the resolver overlay
def check(ctx, output) -> dict                          # {"passed": bool, ...metrics}
# optional: describe(site), validate_site(site) -> [problems], weight_dims(site), filled_defaults(site)
```

## Tests

CPU only, no device:

```bash
python3 -m unittest discover -s scripts/tests -v
# plugin tests need nki + nkilib; point at a source tree if they are not installed:
KCT_NKILIB_SRC=<nki-library checkout>/src/nkilib_src python3 -m unittest discover -s scripts/tests -v
```
