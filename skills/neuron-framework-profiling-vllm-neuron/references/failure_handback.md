# Failure hand-back (`failure.json`)

When a run fails, `profile_run.py` writes `<profiles>/<run_name>/failure.json` and then
re-raises, so the run still exits non-zero. The file says why the run failed, in the
shape a campaign `AgentSubmission` needs. A successful run deletes any `failure.json`
left by an earlier attempt. Code: [`failure_record.py`](failure_record.py) (vocabulary,
record) and [`serve_log.py`](serve_log.py) (log signatures). Worked examples:
[`failure_handback.example.json`](failure_handback.example.json).

## Mapping to a campaign submission

The controller requires `failure: {class, message, command}` (non-empty strings) on every
`blocked`/`failed` submission and has no further profile-specific schema. Copy:

| `failure.json` | Submission field | Note |
|---|---|---|
| `status` | `status` | `blocked` needs a decision or grant from the caller; `failed` is diagnosable from the artifacts |
| `failure.class` / `.message` / `.command` | `failure` | `command` is the exact `vllm serve` argv |
| `payload` | `payload` | `failure_kind` duplicates `failure.class` for consumers that read only the payload |
| `artifacts` | `artifacts` | Wrap each path in the controller's artifact object |
| `next_actions` | `next_actions` | Campaign capability IDs, not free text |
| `serve_config` | **not** `requested_config` | `requested_config` is copied from `task.inputs.config`; admission rejects any other value |

## Failure classes

| `failure.class` | `status` | `next_actions` | Raised when |
|---|---|---|---|
| `oom` | blocked | `parallelism_plan`, `compiler_debug` | A known OOM signature is in serve.log (see stages below) |
| `compile_failed` | failed | `compiler_debug` | A neuronx-cc `[NCC_XXXXnnn]` error, not an OOM |
| `startup_failed` | failed | `compiler_debug` | The server never became ready and the log has no known signature |
| `config_clamped` | blocked | `parallelism_plan` | The engine reports serving values other than the requested ones (see `effective_serve.json`) |
| `config_invalid` | failed | — | `serve_config` has a key the driver cannot launch with; nothing was launched |
| `precision_mismatch` | blocked | — | Requested and observed precision disagree |
| `arming_failed` | blocked | `profile` | Decode arming never fired (`--decode-fallback none`, or the isolated fallback also failed to arm) |
| `capture_missing` | failed | `profile` | The run finished but a requested trace is missing, with no profiler-OOM signature |
| `unclassified` | failed | — | Anything else. Read the serve log; don't guess a cause |

The driver never writes `repeated_failure`. That decision belongs to the agent: after two
attempts with the same signature it stops and hands back (agent prompt, *Self-fix vs.
escalate*).

## OOM stages (`payload.oom_stage`)

First match wins; profiler-buffer is checked first because its lines also contain the
generic `Allocation Failure` text.

| Stage | Signature in serve.log | Can the profiling agent fix it alone? | `payload.options` (for the caller) |
|---|---|---|---|
| `profiler_buffer` | `usage: profiler buffers`, `nrt_profile_notification_subscribe_nc failed`, `Failed to start profiler … Allocation Failure` | **Yes, partly:** fewer profiled ranks (`neuron_cores`) or `activities: ["system_profile"]`; neither recompiles. Hand back only if those don't fit the purpose of the capture | `gpu_memory_utilization`, `num_gpu_blocks_override`, `max_num_seqs` |
| `compile` | `NCC_EOOM002` (`Maximum peak HBM usage of X GB exceeds HBM limit of Y GB`) | Only by clearing a stale cache entry (traps.md → *Clearing the compile cache*) | `max_num_seqs`, `max_model_len`, `max_num_batched_tokens`, `tensor_parallel_size` |
| `load` | `Could not load the model status=4 message=Allocation Failure` | Only if orphaned processes hold device memory (traps.md → *Orphaned device-holding workers*) | `tensor_parallel_size`, `gpu_memory_utilization`, `kv_cache_dtype` |
| `kv_alloc` | `No available memory for the cache blocks`, `… larger than the maximum number of tokens that can be stored in KV cache` | No | `gpu_memory_utilization`, `num_gpu_blocks_override`, `max_num_seqs`, `max_model_len`, `kv_cache_dtype` |
| `unknown` | `status=4 message=Allocation Failure`, `Failed to allocate N MB`, `out of memory` | No | `gpu_memory_utilization`, `max_num_seqs`, `tensor_parallel_size` |

Every option changes the compiled graph or the operating point. **The profiling agent
reports them; it does not apply them.** Under a campaign controller, a submission whose
config differs from the granted one is rejected, and batch changes are the orchestrator's
capacity experiments. `kv_cache_dtype` is an option only if the campaign's precision
contract allows it.

`payload.memory_evidence` carries what the log states: `peak_gb`/`limit_gb` from
`NCC_EOOM002`, the failed allocation request, and for profiler-buffer OOM the profiler's
per-core need.

## Effective-config check (`effective_serve.json`)

After the server is ready and before anything is measured, the driver reads back what the
engine reports and writes `effective_serve.json` (`requested`, `observed`, `problems`,
`warnings`, `unverified`). It fails with `config_clamped` when:

- `max_model_len`, `tensor_parallel_size`, `data_parallel_size` or `max_num_seqs` (the model
  runner's `max_num_reqs`) differ from `serve_config`, or
- vllm-neuron's scheduler caps concurrency below the workload's concurrency
  (`max_num_seqs (A) exceeds worst-case KV cache capacity (B concurrent requests …).
  Effective concurrency will be capped at B`). The requested operating point cannot be
  served, so measuring it would report a different run as the requested one.

A cap that still fits the workload's concurrency is a warning, recorded but not fatal. A
line the log does not contain is listed under `unverified`, never treated as a mismatch:
log wording varies across releases.

## Adding a signature

Add the pattern to `serve_log.py` (copy it from a real log), add a test with that log line
to `tests/framework-profiling/test_failure_handback.py`, and update the tables above. A new
class also needs an entry in `failure_record.FAILURE_CLASSES` and an example here.
