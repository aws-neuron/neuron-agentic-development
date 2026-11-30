# Traps & recovery

Ranked roughly by how often they bite in real efforts. The index in SKILL.md
lists these by symptom.

## "No available shared memory broadcast block" is (usually) not a hang

```
INFO shm_broadcast.py:... No available shared memory broadcast block found in 60
seconds. This typically happens when some processes are hanging or doing
time-consuming work (e.g. compilation ...)
```

Almost always this is **benign long compilation** (7–25 min/graph for dense
models; can be multi-hour for MoE), not a deadlock. **Do not kill a Neuron
compile.** Distinguish the cases:

- **Compiling (benign — wait):** worker processes show CPU% > 100%
  (`ps aux | grep -E 'Worker_TP|neuronx-?cc'`); the NEFF count in the compile
  cache is growing; `neuronx-cc` compiler pass names advance in the log
  (`SubgraphForkPass → ModuleForkPass → coloring_allocator → code generation`).
- **True hang/deadlock:** no CPU on workers, no NEFF growth, or the run is wedged
  retrying `shm` after an earlier `Allocation Failure`.
- **Multi-rank checkpoint contention:** many ranks reading a large sharded
  checkpoint from a slow/near-full shared filesystem can stall in `read()` so a
  rank never reaches warmup. Stage the checkpoint to node-local disk
  (`/tmp`, `/dev/shm`) before launch.

**Timeouts are a ceiling, not the failure detector.** Long compiles need the
platform timeouts raised (the driver defaults `VLLM_ENGINE_READY_TIMEOUT_S`,
`VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS` and `VLLM_NEURON_BARRIER_TIMEOUT` to 43200 s, and
MoE may need `VLLM_NEURON_COMPILATION_TIMEOUT` raised), but a generous ceiling is how a
wedged bring-up quietly eats the session. Detect failure from **absent log progress**:
the driver's `safe_serve.py wait` uses a 3600 s operator deadline plus `--stale 900`
(no log growth for 15 min = wedge). When launching by hand, always pair the server
with `safe_serve.py wait --stale`, and size `--timeout` from the measured cold-compile
time of the first launch (much shorter for a warm repeat). When a timeout does fire,
read the governing variable name **from the error message** rather than raising
another one, and check the compile cache kept its artifacts before relaunching.

## Profiler buffers can't allocate (silent no-NTFF)

Symptom: generation succeeds but the output dir is tiny and the log shows
`nrt_profile_notification_subscribe_nc failed` / `Failed to allocate ... profiler
buffers` / `status=4 Allocation Failure`. The driver classifies this as `failure.json`
class `oom`, stage `profiler_buffer` ([failure_handback.md](failure_handback.md)).
Never change the serving config to fix it:
shrink the profiler buffers, profile fewer ranks, or take a system-only capture, per
[serve_profiling.md → Making room for the profiler](serve_profiling.md#making-room-for-the-profiler-on-large-models).

**Standalone `neuron-explorer capture` (Method 2) can hit the same failure** when the NEFF's
IO alone nearly fills HBM: capture exits non-zero with no NTFF and logs
`Failed to allocate 128.000MB (alignment: none, usage: profiler buffers)`, followed by a
memory table whose "Tensors" column is close to the per-core HBM. The KV cache is baked
into the NEFF's IO at the size the server picked when it compiled the graph, so the
footprint depends on the vllm-neuron version's KV budget, not on the route: the same MoE
prefill config compiled with a newer vllm-neuron sized the KV pool ~48% larger (equal on
the XLA and native routes) and its NEFFs no longer fit beside the profiler buffers, while
NEFFs compiled by the older version captured cleanly. Compare `inputs_and_weights_size_bytes`
in a summary, or the server's "KV cache size" log line, to see which case you are in. There
is no `--gpu-memory-utilization` to lower at capture time. A recompile with a smaller KV
pool is a serving-config change (new KV shape), so offer it to the caller, per the rule
above: on vllm-neuron with the headroom budget, `VLLM_NEURON_RESERVED_HEADROOM_GIB=8.0` (what
CI sets for this case). That brought the MoE prefill NEFFs under the limit, captured cleanly,
and left device time unchanged, because the KV pool size does not change prefill compute.
Without a recompile: let large IO tensors share one buffer:

```bash
neuron-explorer capture -n <neff> -s profile.ntff --profile-nth-exec=2 \
  --single-io --single-io-threshold=16777216   # tensors <=16 MB keep their own buffer
```

Outputs become numerically meaningless (weights and caches alias), so data-dependent work —
MoE routing, dynamic block loops — no longer reflects real inputs. Use the timing for
fixed-shape regions only, and confirm MoE timing with a Method 1 serve capture.

## Status 1005 "Execution Locked"

Symptom: `/start_profile` returns 200, but the worker logs `nrt_inspect_begin ...
Executions are in flight` and `Failed to start profiler: status=1005 Execution Locked`
(or `Failed to stop profiler` with the same status), and no files are written. Under
async scheduling a delayed start, a delayed auto-stop or a mid-decode `/stop_profile`
landed while an execution was in flight. Fix: relaunch with `delay_iterations=0,
max_iterations=0`, and send start and stop both on an idle server
([arming table](serve_profiling.md#capturing-steady-state-decode)).

## Capture is non-empty but recorded the wrong NEFF

Symptom: `validate_capture` passes on files, but the trace holds a barrier graph or
another bucket, or a correct capture fails the target check because the trace names the
NEFF by a different hash. See SKILL.md → *Verify the capture before handing it off*
(target hash).

## First captured execution is cold (`delay_iterations=0`)

Symptom: the first round is 2-3× the steady round, with a long first BARRIER or
AllGather. Use `delay >= 1` for timing, or reject the round with
`capture_checks.cold_capture_verdict`
([arming table](serve_profiling.md#capturing-steady-state-decode)).

## Truncated executions and the INSTRUCTION buffer

Symptom: the device trace stops while the system trace continues, or a device execution
has fewer instructions (or a shorter span) than the runtime recorded for it. Two causes:
- **The INSTRUCTION buffer filled.** By default it holds 2^23 instructions per profiled
  core (measured 8,388,4xx-8,388,5xx in five captures), whatever the window. The ingest
  log then warns "Notifications were dropped from buffer types EVENT, INSTRUCTION". A
  graph larger than the buffer (gemma-4-31B TP16 prefill: 8.86 M) is never recorded
  whole; raise `NEURON_RT_PROFILE_BUF_INSTRUCTION_MB`
  ([making room](serve_profiling.md#making-room-for-the-profiler-on-large-models)).
- **Async arming.** The profiler starts and stops while an execution is in flight, so
  the first and last executions are partial. A `max_iterations=1` window on a prefill
  role is reached at dispatch: measured 2.5 M and 3.7 M of 8.86 M instructions in two
  runs, with `ExecutionInfo` start/end NaN. Such a window often does not ingest at all
  (`neuron-explorer`: `Can't find subgraph "sg01" in NEFF`, 2 of 4 measured runs), so
  `profile_run.py --validate` fails a prefill window armed with `max_iterations > 0`,
  and `--arm-prefill --context` refuses to arm one.

The NTFF grows with the window until a buffer fills, then its size follows the buffer
sizes (measured 4.75-4.90 GB at the defaults, 5.30 GB with `EVENT=256`, 6.10 GB with
`INSTRUCTION=512`; one complete prefill 3.44 GB, the cut `max=1` windows 1.43 and 2.01 GB), so the
size alone proves nothing. Pass instruction counts, the runtime span (`exec_span_ms`;
for a NaN `ExecutionInfo` span, the matching `nc_exec_running`) and the server's buffer
env to `cold_capture_verdict`, which marks these executions `truncated`, including a lone
execution that is the largest in its capture. Do not average them.

## NTFF ingest panics with `Unknown Block ID`

Symptom: `neuron-explorer view --ingest-only` panics with `Unknown Block ID` on a
nonempty NTFF. A shrunk `CC_CORE_*` buffer always causes it, but it also hits some
captures with the default `CC_CORE_*` sizes: on one gemma4 decode server with
`H2D_DMA=0, DMA=32, THROTTLE=16`, 2 windows panicked in two explorer builds and another
window ingested. Take another window on the same server (no relaunch) before changing
buffers; if that panics too, use the system-only ingest fallback of the analysis skill.

## A request sent straight to the prefill server kills its engine

Symptom: on a DI deployment, a normal multi-token request sent directly to the
`kv_producer` server crashes its EngineCore (`sample_tokens called without a pending
execute_model step`, or a `fail_on_recompile` error). Send requests through the proxy.
A direct reference request to prefill must use `max_tokens=1`
([DI role](serve_profiling.md#profiling-a-di-deployment)).

## Stale NIXL handshake after a prefill restart

Symptom: after the prefill server restarts, proxied requests hang, or the decode server
fails every handshake with `NIXL_ERR_BACKEND` while the bench reports 0 successful
requests and exits 0. The old decode server's `/start_profile` also stops answering
(logged "Starting profiler…", no response after 10 min), so a proxied `/start_profile`
hangs instead of returning 500. Restart prefill and decode together, tearing decode down
by its runfile. A decode-only restart is safe and re-handshakes.

## Session NTFF too large to ingest

`max_iterations=50` can produce a 4.8–5 GB NTFF; `neuron-explorer view
--ingest-only` then runs 2+ hours at ~40 GB RSS and may silently emit **0-byte
parquet**. Keep windows small (`max_iterations≈5`, with arming chosen per
[serve_profiling.md → Capturing steady-state decode](serve_profiling.md#capturing-steady-state-decode)).
Budget roughly 30-35× the NTFF size in host RAM for ingest (measured: 1.58 GB NTFF →
~48 GB, 6.1 GB → ~200 GB), and about 30 min for 5 GB on a busy trn2. If
ingestion produces 0-byte parquet, the NTFF was too large — re-profile
smaller.

## Compile-time HBM OOM (`NCC_EOOM002`)

```
[ERROR] [NCC_EOOM002] Maximum peak HBM usage of NN GB exceeds HBM limit of
24.00 GB for Trn2 ...
```

Oversized I/O tensors (large context × seqs), or a **stale compile-cache entry**
from a smaller/older test config being reused (e.g. a 1-layer/217K-block entry
driving a giant KV allocation). The driver records it as `failure.json` class `oom`,
stage `compile`, with the peak and limit from this line.

**Fix it yourself only by clearing a stale cache entry** — see
[Clearing the compile cache](#clearing-the-compile-cache) for how to find the path the
stack actually reads and confirm the clear worked. This is often the real cause.

If a clean cache still OOMs, every remaining fix changes the compiled graph or the
operating point, so it is a **new configuration**, not a repair of this run:

- shrink `max_model_len` (e.g. 64K → 16K → 8192), `max_num_seqs` or `max_num_batched_tokens`;
- `kv_cache_dtype: fp8` to halve the KV footprint (only if the precision contract allows it);
- tune `gpu_memory_utilization`;
- `VLLM_NEURON_MIN_KV_BUDGET_GIB` (e.g. 0.5 / 0.1) lowers the KV-budget floor;
  `VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION` (default 0.30, must be in (0, 1]) caps the
  GMU-scaled budget. Both are real `vllm_neuron` env vars — but confirm they exist in your
  installed version before relying on them (`grep -r <name>
  $VLLM_NEURON_DIR/vllm_neuron/envs.py`); their availability has changed across versions.

**Under a campaign controller, report these as options and stop** (`failure.json` lists
them in `payload.options`). The controller rejects a submission whose config differs from
the granted one, and batch changes are the orchestrator's capacity experiments.
**Standalone**, you may try one, but the result is a different operating point: give it a
new run name, and never report it as the originally requested run.

## Method 2 fails on MoE / large-TP models

Two hard blockers make offline capture unusable for these models — **use Method 1**:

- `neuron-explorer capture` on a TP=32 NEFF crashes because it can't reconstruct
  the baked-in replica groups:
  `Assertion 'group_id < ctx->replica_groups.size()' failed`.
- `NEURON_RT_INSPECT_*` device profiling alters the graph so MoE / indexer NKI CTE
  kernels' internal activations exceed the 8-slot activation-table limit:
  `[NCC_INLA001] ... the number of activation tables must be <= 8`.

## DGE notification overflow on MoE session capture

Session-mode capture **with** DGE notifications on a MoE decode graph can flood
the notification queue: `notification queue overflow ... Too many notifications
generated during execution`. Standalone `neuron-explorer capture --enable-dge-notifs` of
MoE **prefill** NEFFs also fails (rc=1); capture those without `--enable-dge-notifs`. Leave
DGE off for session capture of MoE decode (Method 1's serve path does not enable DGE). A live
serve capture of MoE **prefill** with `NEURON_RT_ENABLE_DGE_NOTIFICATIONS=1` exported before
`vllm serve` did work (no overflow): it slowed TTFT by ~15% but barely moved device time, and
it is the only way to see glue DMA copy times, since without it a DGE copy shows only its
issue instruction. Note: DGE-on capture on a
dense model can also hang with tight KV configs (fp8 + large batch + tight block
pool) — enable it only for the isolated `neuron-explorer capture` step if needed.

## Orphaned device-holding workers after a killed/failed run

Killing the parent leaves survivors in a **different process group** — not just TP
workers, but also `neuronx-cc` compiler subprocesses, `EngineCore`, `DPEngineCoreProc`,
and `run.py`-named processes. Next launch fails with `The PyTorch Neuron Runtime
could not be initialized` / `nrta status=5` / `WorkerProc initialization failed`.

> The isolation recipes (`run_profile_decode.sh` / `run_profile_prefill.sh` →
> `profile_run.py`) launch and tear down through `safe_serve.py`, which SIGKILLs the
> server's own recorded process group on every exit path (normal completion, timeout,
> exception, Ctrl-C). A recipe run that ends by any of those routes does **not** strand
> these workers. The manual recovery below is for servers killed by other means (a hard
> `kill` of the launcher, an OOM-killer, a crashed shell) where no recorded runfile
> teardown ran — and, when a runfile does exist, prefer
> `python3 safe_serve.py teardown --runfile <that run's runfile>` (recorded-PGID only)
> over the substring `pkill` below.

```bash
S=<skill-dir>/references/safe_serve.py
python3 $S teardown --runfile <run>.json     # SIGKILL the server's OWN isolated group only
neuron-ls                                     # cores held by your run should show PID = NA
fuser /dev/neuron*                            # confirm the device drained
# a poisoned cache can also block re-launch — clear it per "Clearing the compile cache"
```

**Collective-bootstrap hang after a kill.** Even with no device holders listed, a
mid-execution kill can leave collective state half-torn-down; the next launch then
hangs with most ranks connected and a few never arriving, retrying against a long
default timeout. If the log shows ranks waiting on bootstrap with no progress for a
few minutes, the launch is stuck: tear it down, re-verify the device as above, and
retry. Do not wait out (or raise) the bootstrap timeout. If it recurs after a clean
teardown, the device may need a reset or the instance a reboot.

If a run was NOT launched through `safe_serve.py`, identify survivors by their shared PGID
(never by a name pattern) and signal only that group, after confirming it is not your own:

```bash
ps -eo pid,pgid,args | grep -E 'run.py|Worker_TP|neuronx-?cc|EngineCore|DPEngineCoreProc'
MYPGID=$(ps -o pgid= -p $$ | tr -d ' ')     # this shell's group — must NOT be targeted
kill -KILL -- -<their_PGID>                  # only after confirming <their_PGID> != $MYPGID
```

Do NOT kill all vllm processes indiscriminately — other runs may be active on
different device partitions, and a wrong target can kill your own session.

## Safe launch and teardown

**Launch every server through `references/safe_serve.py` and tear it down by its recorded
process group.** This prevents a real incident in which a `pkill -f` / bare `kill -9 -<PGID>`
teardown killed the agent's own session and unrelated users' runs (a `nohup cmd &` child
inherits the launcher's process group; a negative-PGID SIGKILL and a box-wide `pkill -f` then
reach things you did not mean to kill).

`safe_serve.py` runs the server via `setsid`, so it leads a NEW session whose PGID equals its
own PID and is **guaranteed distinct** from the caller; teardown signals only that recorded
PGID and **refuses** if it equals the caller's group. `teardown` is also the
**kill-after-capture** lever for the `cleanup_dist_env_and_memory()` teardown-hang: SIGKILL the
isolated group the moment the trace flushes, before the hang-prone `empty_cache` path runs.

```bash
# safe_serve.py imports the neuron_agentic_development package. On a host without it (e.g. a
# vLLM-Neuron image), put the package's parent dir on PYTHONPATH; do not copy modules.
S=<skill-dir>/references/safe_serve.py     # run `python3 $S selftest` once
RUN=$NEURON_PROJECT_ROOT/agent_artifacts/tmp/<run_name>.run.json
LOG=$NEURON_PROJECT_ROOT/agent_artifacts/tmp/<run_name>.server.log

# 1) launch in an isolated session (everything after `--` is the vllm command):
python3 $S launch --runfile "$RUN" --log "$LOG" -- \
    vllm serve "$HF_HOME/<model>" --host 127.0.0.1 --tensor-parallel-size <TP> ...   # + profiler config

# 2) wait for readiness (a benign compile keeps writing the log; a wedge does not):
python3 $S wait --runfile "$RUN" --health http://localhost:8000/health \
    --timeout 1500 --log "$LOG" --stale 900

# 3) arm/stop the profiler and drive load as usual (curl /start_profile, bench, ...)

# 4) kill-after-capture: SIGKILL the server's OWN isolated group the instant results flush:
python3 $S teardown --runfile "$RUN"       # immediate SIGKILL of the recorded PGID only
python3 $S status  --runfile "$RUN"        # confirm gone; then neuron-ls / fuser /dev/neuron*
```

Copy launch and capture scripts to local disk before a long run. Editing or re-syncing a
script on an NFS- or S3-backed home while bash runs it fails mid-run with
`error reading input file: Stale file handle`.

## Compile-cache poisoning after a failed compile

A failed kernel compile can write a `.done`-marked broken artifact into the
(possibly shared) compile cache; subsequent runs — even byte-identical known-good
source — pull the poisoned entry and re-fail with the same error, making it look
like "everything is broken." **After any failed compile, purge the cache before
re-testing** (per [Clearing the compile cache](#clearing-the-compile-cache)), and run a
clean control to distinguish a state problem from a source problem.

## Clearing the compile cache

There is more than one cache root, and the one you clear may not be the one the stack
reads. The vllm-neuron cache defaults to `~/.cache/vllm/neuron/compile_cache` but moves
to `/tmp/vllm_neuron_wdir_$USER/neuron/compile_cache` when `$HOME` is on NFS, and
`VLLM_CACHE_ROOT` overrides both. A `rm -rf` on a path that doesn't exist exits 0, the
retry reads the untouched real cache, the same failure comes back, and it gets
misread as "clearing didn't help, so it's a real compiler bug."

- **Resolve the path from code, not from this doc:** call the accessor the stack uses
  (`get_neuron_compile_cache_dir()`, the same one the NEFF auto-copy uses), and print
  it into the run log before the first compile.
- **Pin it:** export `VLLM_CACHE_ROOT` explicitly in the launch environment rather than
  inheriting a default that varies by home directory and filesystem.
- **Assert the target exists before deleting**, and fail loudly if it doesn't:
  ```bash
  C=<resolved cache dir>
  [ -d "$C" ] || { echo "cache dir $C does not exist — wrong root?"; exit 1; }
  rm -rf "$C"
  ```
- **Verify the next launch was actually cold.** A cold compile takes minutes per graph;
  if a "fresh" launch reaches warmup in warm-cache time, it found a cache you didn't
  clear. Judge cache hit/miss from the cache directory (artifact count/size before vs
  after), never from a "compiling model" banner, which appears on warm and cold paths
  alike. Don't abort a launch on that banner alone.
- **A cache key coarser than your edit reuses stale artifacts.** Editing a vendored /
  NKI kernel body may not change the high-level graph hash the cache is keyed on, so
  the run re-serves the old NEFF. Clear or bump the cache after any edit below the key's
  granularity, and confirm the NEFF hash in `manifest.json` changed.

## Instruction-tuned models capture empty generations

Use `/v1/chat/completions` so the chat template applies; budget
`prompt_tokens + max_tokens` against `--max-model-len`. Covered under SKILL.md →
*Warm up, then bracket the profiled window*.
