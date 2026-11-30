# Model-optimization ↔ kernel-loop integration (single top-level orchestrator)

`neuron-framework-optimization-agent` is the **single top-level orchestrator**.
It launches every other agent as a **leaf** (depth-1), because kiro-cli forbids a subagent
from spawning sub-subagents. The kernel loop is therefore **not a nested agent** — it is a
*procedure the top-level orchestrator runs itself*: it runs the kernel-level analyses, calls
`neuron-nki-writer-agent`, and runs the deterministic scaffold scripts.

**Two run modes (Step 2), one loop.** In the DEFAULT `autobridge` mode this procedure is the
`kernel_optimize` stage of the full campaign, and its `finalize` hands off to
vendor → integrate → validate against the model. In `standalone` mode (`integration.mode:
"standalone"` in the job) the SAME procedure runs on its own — NO model, NO `framework_loop.py` —
and its `finalize` is the LAST gate. Everything below describes the procedure itself; the mode
only changes what happens AFTER `finalize`.

Leaves never call each other. The pattern is: **leaf returns data → orchestrator passes it
into the next leaf's prompt**. The orchestrator is the data bus.

```
neuron-framework-optimization-agent   (TOP LEVEL: subagent + framework_loop.py + measure.py + scaffold)
  ├─ parallelism-planner-agent            (plan)
  ├─ hardware-entitlement-agent           (entitlement)
  ├─ framework-profiling-vllm-neuron      (profile: capture NEFF/NTFF/systrace)      ─┐ MODEL level
  ├─ framework-profile-analysis-vllm      (analyze: detect kernels, emit brackets)   ─┘ (vLLM-neuron)
  ├─ (orchestrator) analyses              (implement: analysis)   ─┐ KERNEL level (NKI, per selected kernel)
  └─ neuron-nki-writer-agent              (implement: edit)       ─┘
```

Model-level profiling/analysis is **vLLM-neuron**; it feeds the **NKI** analyses and the writer
at kernel level. The crew allowlist is set in the agent spec (`toolsSettings.crew.availableAgents`).

---

## The stage data contract (analysis leaf → kernel loop)

At the `analyze` stage the `framework-profile-analysis-vllm-neuron` leaf detects each kernel
in the model profile and returns, per kernel, a **`kernel_target` record**.

> **VERIFIED at model level (granite4-8b, reduced k=2, run-id granite4-8k1k-leg-reduced).**
> Kernel-level source attribution DOES survive into a model-level vLLM-neuron profile via
> **`Instruction.nki_source_location`** — 4,880,447 / 8,372,384 rows (58.3%), 235 distinct
> locations spanning `nkilib/core/{mlp,attention,qkv,output_projection,embeddings,...}`.
> **Requires the compile-time debug flags** `XLA_IR_DEBUG=1 XLA_HLO_DEBUG=1
> NEURON_FRAMEWORK_DEBUG=1` (attribution is baked into the NEFF at compile) plus
> `NEURON_RT_INSPECT_*` and `VLLM_NEURON_WORKER_TERMINATION_TIMEOUT>=60` for the flush.
> **`KernelInstructions` / `KernelStackFrames` / `FrameworkNode` are ABSENT** at model level
> (as they were at kernel level), and `stack_frame_ids` / `hlo_name` / `kernel_instruction_name`
> come back NULL. **So the bracket generator MUST key on `Instruction.nki_source_location`
> (+ `bir_debug_info_source_location`, identical), NOT those tables.** ~42% of instruction
> time is compiler-generated (null nki_source_location) — attribute it via
> `bir_instruction_name` (94.8% populated) or label it "compiler-generated", never fabricate.

The orchestrator selects one kernel (the binding op with source headroom) and turns it into a
**`kernel_loop_job`** for step 6.

### `kernel_target` (one per kernel — emitted by the analysis leaf in `autobridge`, or supplied DIRECTLY in a `standalone` job)

```json
{
  "kernel_name": "mlp_tkg",
  "source_files": ["src/nkilib_src/nkilib/core/mlp/mlp_tkg/mlp_tkg_gate_up_projection.py"],
  "device_time_ns": 72636,
  "pct_of_wall": 0.55,
  "binding_op": "weight-HBM",
  "binding_evidence": "DMA busy 77.5% of wall; MBU 68%; TE starved 54.7%; 21.1MB weights read (profiler_db/Instruction.parquet + DmaPacketAggregated.parquet)",
  "source_addressable": true,
  "regime": "bs1 single-token decode",
  "shape": {"vnc": 1, "b": 1, "s": 1, "h": 4096, "i": 12800, "dtype": "bfloat16"},
  "test_file": "test/integration/nkilib/core/mlp/test_mlp_tkg.py",
  "node_prefix": "TestMlpTkgKernel::test_mlp_tkg_unit",
  "require_tokens": ["vnc-1","b-1","s-1","h-4096","i-12800","dtype-bfloat16"]
}
```

Rules the analysis leaf must honor:
- `binding_op` + `binding_evidence` **cite the profiler artifact** (G4). No capture ⇒ no
  mechanism claim.
- `source_addressable=false` for kernels bound by pure weight/KV-HBM bandwidth at the served
  batch (route those to the **config sweep / batch**, step 5 — NOT the kernel loop; see the
  mlp_tkg bs=1 case where no in-kernel edit cleared 2%).
- `require_tokens` are DESCRIPTIVE shape tokens only — never a fix.

### `kernel_loop_job` (built by the orchestrator, consumed by the step-6 loop)

This is the **single declarative surface** for a kernel-loop run. It folds the three NAKOS
config blocks — `collect` / `analyze` / `optimize` — into this contract:

```json
{
  "kernel_name": "mlp_tkg",
  "repo": "/path/to/disposable-knkl",
  "node": "<validated by propose_node_bracket.py --collect-only>",
  "target": "trn2",
  "regime": "bs1 single-token decode",
  "context": "served at bs=1; hypothesis-to-confirm (do NOT assume): weight-HBM bound",
  "binding_op": "weight-HBM",

  "integration": {"mode": "autobridge"},

  "collect":  {"profiler_db": null},
  "analyze":  {},
  "optimize": {"n_iters": 5, "max_stall": 5, "accept_margin": 0.02, "k_local": 1}
}
```

Who reads which block:
- **`optimize`** → `kernel_loop.py baseline --config <job.json>` (loop knobs; a FLAT job-spec
  with these keys at top level is still accepted as a fallback).
- **`collect`** → `analyze_local.py --job <job.json>`: `collect.profiler_db` is the profile INPUT
  (a path to an ingested profiler_db, e.g. an autobridge Stage-3 model capture; or null => the
  baseline `measure.py` capture). **The device profile is REQUIRED** — no source-only mode; if none
  resolves, `analyze_local` FAILS. The **qor data** (`qor_separated` + `stalls`) is **always generated
  internally** by the local compiler run (`collect_perf_data_local.py`) — never an input, never
  optional, no flag.
- **`analyze`** → `analyze_local.py --job <job.json>`: region analyses ALWAYS apply when the
  profile is present (analysis is always full); `region_analysis` is a deprecated no-op.
- **`integration.mode`** → `kernel_loop.py baseline --config <job.json>`: `standalone` (the loop's
  `finalize` is the LAST gate; no model) or `autobridge` (the DEFAULT when absent; `finalize` hands
  off to `framework_loop.py complete kernel_optimize`). The core fields above are MODEL-NEUTRAL; model
  data (`model_dir` / `flag` / `equivalence` / `served_config`) lives in the `integration` block ONLY
  when `mode: "autobridge"`.
- `regime` / `context` are read from the job by `analyze_local.py` when not passed on the CLI.
Explicit CLI flags always take precedence over the job blocks.

`node` is produced by `propose_node_bracket.py` (status must be `unique`). If status is
`none`, the model shape has **no test vector** — the deliverable is "add a parametrize row"
(you cannot invent `tpbSgCyclesSum`), not a fabricated node. A full worked file is
`example_kernel_loop_job.json` in this directory.

---

## Step 6 (kernel_optimize): the inlined answer-blind kernel loop

For the selected `kernel_loop_job`, the orchestrator runs, in its OWN control flow:

```
S=<kiro>/kernel_loop_scaffold.py ; A=<kiro>/analyze_local.py ; REPO=<job.repo>
BASE=$(git -C $REPO rev-parse HEAD)

# 0. safety gate: disposable checkout only; record BASE
# 1. baseline (SOLE oracle) — ONE bring-up profiles ALL execs; cycle_stats IQR-filters the N samples
python3 <kiro>/measure.py --repo $REPO --node "$NODE" --target trn2 --log /tmp/m_base.log
#    reports {cycles(max-core IQR-avg), n_samples, cycles_min/max, cycles_spread, qcd_max, per_core}.
#    Inspect qcd_max/cycles_spread: if they exceed the accept margin the node is too noisy to resolve
#    a win at that shape (the reducer already dropped IQR outliers). Use `cycles` as --base-cycles.

# 2. analyze — run the analyses WITH descriptive context (answer-blind)
#    The device profile is REQUIRED and analysis is ALWAYS full. analyze_local resolves the
#    profiler_db from collect.profiler_db (INPUT) or, when null, AUTO-INGESTS the profile measure.py
#    left on disk (out-*/file.neff + out-*/infer_result/*.ntff), and adds the profiler_db-backed
#    region analyses (bottleneck/gap/offload/efficiency) ON TOP OF cost+compute. The qor data
#    (qor_separated + stalls) is ALWAYS generated internally by collect_perf_data_local.py (local
#    separated/unseparated compiler passes), opening separation/roofline/sharding + dma-order.
#    NO source-only: if no profiler_db can be resolved, analyze_local FAILS (non-zero) and the loop STOPS.
python3 $A --repo $REPO --node "$NODE" --measured-cycles <base> --job <job.json> \
   [--regime "$REGIME" --context "$CONTEXT"]      # -> dispatch_specialists + dispatch_context
#    (--job folds the collect/analyze blocks; CLI flags override. -> answer-blind context)
#    orchestrator: run each analysis (SKILL.md Step 6a); collect distinct FIX sentences (top-K)

# 3. worktrees (one per fix, off BASE)
python3 $S worktrees --repo $REPO --base $BASE --ids fix_a fix_b ...

# 4. implement — subagent neuron-nki-writer-agent per fix, scoped to its worktree src/,
#    compile-gate, commit.  (agent step; NOT scripted)

# 5. authoritative re-measure each committed candidate (diff-guard built in)
python3 $S remeasure --repo $REPO --base $BASE --worktree $REPO/.attempts/loop_fix_a \
   --node "$NODE" --target trn2 --log /tmp/m_fix_a.log     # -> {passed,cycles,noop}

# 6. verdict + confirm
python3 $S verdict --base-cycles <base> --margin 0.02 --candidates '<json of remeasures>'
#    Each measure.py `cycles` is already an IQR-filtered average over N profiled execs from ONE
#    bring-up (cycle_stats), so a lone run-to-run outlier cannot be banked as a win. If
#    ACCEPT_PENDING_CONFIRM: re-measure that candidate once more (a fresh N-sample bring-up) and
#    pass its `cycles` to inner_gate confirm; accept only if it ALSO clears the bar. A win is real
#    only if base-vs-candidate `cycles` differ by more than the node's dispersion — check qcd_max /
#    cycles_spread: if the gap is within the samples' spread, it is not a win.

# 7. finalize
python3 $S finalize --repo $REPO --base $BASE --winner-sha <winner|"">
```

Then **land the winner into the model's kernel source and re-profile the full model**
(loop back to `profile`) — a kernel win counts only if the model E2E metric also moves
(two-part validation). This requires the model's kernels to compile from the **same KNKL
tree** being optimized.

### Invariants
- **Determinism (D19):** `measure.py` (run by the orchestrator / scaffold) is the ONLY
  source of pass/fail and cycles. Writer/analysis self-reported numbers are ignored.
- **Answer-blind:** analyses use only descriptive `--context`/`--regime`; the
  orchestrator never names a fix, shard axis, or "answer".
- **Analysis findings are ENFORCED, not trusted (`kernel_loop.py record-analyze`):** a non-stall
  analyze must cite an EXISTING findings file per analysis
  (`--specialist-findings '[{"specialist":..,"findings_path":..}]'`, each path checked on disk) and
  must COVER `analyze_local`'s `dispatch_specialists` (`--applicable-from`, else refused unless
  `--accept-partial "<reason>"`). You cannot record an analysis you did not run, and you cannot
  silently run fewer than the profile supports. `--recs 0` = explicit stall.
- **Binding-op + headroom selection**; bandwidth-bound-at-bs1 kernels go to the config sweep.
- **Gate order** stays enforced by `framework_loop.py`; step 6 opens only after `model_optimize`.

## Scripts (canonical home: the skill's `scripts/`; also deployed to `~/.kiro`)

These are vendored next to `framework_loop.py`
in `neuron-framework-optimization/scripts/` (the canonical, co-packaged home),
mirrored into the packaged artifacts, and deployed to
`~/.kiro/skills/neuron-framework-optimization/scripts/`. They also remain in this
plugin dev tree (`nkilib_agentic_dev_plugin/orchestrator/kiro/`) as the editable source. They
operate on any KNKL checkout via `--repo`, so they no longer require a KNKL-plugin-relative
path; `kernel_loop_scaffold.py` finds `measure.py` as a sibling.

| Script | Role |
|---|---|
| `framework_loop.py` | outer 7-stage AutoBridge gate (co-located) |
| `kernel_loop.py` | passive loop-control gate; `--config <job.json>` reads the `optimize` block |
| `measure.py` | deterministic on-device oracle (pass/fail + CycleCount **ticks@1000/ns**). ONE bring-up profiles **all execs** (via `-p multiexec_profile_plugin`) and reduces every `show_session_*.json` through `cycle_stats` (**IQR-filtered average**, max across cores) → robust `cycles` + `qcd_max`/`cycles_spread`, so a run-to-run outlier can't be banked as a win |
| `cycle_stats.py` | skill-owned clone of the harness show_session parser + IQR-filtered-average reducer (pure stdlib; no `nkilib_testing` import) — the versioned oracle reduction |
| `multiexec_profile_plugin.py` | pytest plugin that injects a **configured copy** (`profile_all_runs=True`) of the test's inference args (no in-place mutation of the shared singleton) so one bring-up emits N per-exec traces; `MEASURE_MULTIEXEC=0` disables |
| `analyze_local.py` | emit the applicable analyses + `dispatch_context`; `--job` folds `collect`/`analyze` |
| `propose_node_bracket.py` | `--collect-only`-validate a runnable node id from a profiled shape |
| `kernel_loop_scaffold.py` | worktrees / diff-guard / remeasure / verdict / finalize |
| `example_kernel_loop_job.json` | worked job-spec with the folded `collect`/`analyze`/`optimize` blocks |
| `nki_cost_query.py` | self-locating launcher for the VENDORED offline cost model (calibrated `latency_ns`/`ii_ns`, runs offline) |
| `vendor/neuron_kernel_neff_sim/` | vendored NEFF cost-model package (from NeuronKernelNeffSim); `cost_query` runs offline |
| `vendor/{dma_compute_order_check,compute_sch_ineff_private}.py` | vendored Phase-0 post-processors (stalls.json / scheduling-inefficiency); pure-stdlib |
| `vendor/README.md` | provenance + what is / isn't vendored and why |
