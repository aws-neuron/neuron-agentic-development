#!/usr/bin/env python3.12
"""Stage gate for the AutoBridge optimization workflow.

The workflow's step order is not advisory: it is enforced here. Each stage must be
`complete`d -- with at least one artifact path that EXISTS ON DISK -- before the next
stage's `check` will pass. This turns Gate B's "does the claimed artifact exist?"
question from a promise into a precondition.

    STAGES:  plan -> entitlement -> smoke -> profile -> analyze -> model_optimize -> kernel_optimize
             -> report

Beyond ORDER, this gate now enforces the CONTENT that the orchestration lessons say the
step order exists to protect:

  * `profile` completion is refused unless a cited artifact actually looks like a device
    capture (NTFF/NEFF/system-trace/parquet or a non-empty capture dir) AND a verified
    phase is recorded. Bench stdout and serve logs are NOT a profile (FRAMEWORK D1,
    KERNEL A1/A6/F1). A run that produced benchmark numbers but no trace did not profile.
  * `report` refuses a "ceiling"/"infeasible" verdict when the measured/floor gap is large
    (>=2x): a large gap means the DEPLOYMENT binds, not the hardware (FRAMEWORK G1/G3/K1).
  * a verdict of MET may not rest on a GENERIC PROJECTED aggregate; a node aggregate must be
    measured with replicas running concurrently, OR recorded as a DP-style projection
    (--evidence dp_projected: a per-replica MEASURED number x N independent single-node-
    colocated DP replicas), which IS admissible for MET because DP replicas are independent
    processes coupled only by shared HBM bandwidth (FRAMEWORK E5).
  * `kernel_optimize` completion is refused unless a cited artifact is a FINALIZED inner-loop state
    file (agent_artifacts/kernel_loop/<run-id>/loop_state.json, status 'done'): the kernel loop
    is driven by the INNER loop-control gate (kernel_loop.py), so completing kernel_optimize on
    hand-picked kernel artifacts instead of that state file means the loop was BYPASSED, which is
    exactly the failure this precondition makes unrecordable (KERNEL K11).
  * `blocker` records a verified capture/tooling blocker (command + on-device error) as an
    audit record -- it does NOT open downstream stages (KERNEL A10, FRAMEWORK B7).
  * `audit` prints, on partial state, which stages have right-class primary evidence -- a
    stage with none is NOT RUN (FRAMEWORK J5/J14).

Usage
-----
    # before doing ANY work in a stage (exits non-zero if predecessors are unmet):
    python3.12 framework_loop.py check profile --run-id mymodel-2k

    # after finishing a stage (refuses if a cited artifact is missing / wrong class):
    python3.12 framework_loop.py complete plan --run-id mymodel-2k \
        --artifacts agent_artifacts/autobridge/mymodel-2k/plan.json \
        --findings "TP=24 DP=2 lowest-TTFT valid TP; TTFT floor 323ms, AGG 6303 tok/s"

    # profile REQUIRES a capture artifact and a verified phase:
    python3.12 framework_loop.py complete profile --run-id mymodel-2k --phase decode \
        --artifacts agent_artifacts/autobridge/mymodel-2k/decode_systrace.parquet

    # record the entitlement floor vs the SLA; blocks `profile` when the floor already misses:
    python3.12 framework_loop.py feasibility --run-id mymodel-2k \
        --metric ttft_ms --floor 464.6 --sla 400 --direction max

    # record a measured value against its floor (calibration; required before `report`).
    # tag PROJECTED aggregates; carry the verdict so the ceiling rule can be enforced:
    python3.12 framework_loop.py calibrate --run-id mymodel-2k \
        --metric out_tok_s --floor 7643 --actual 1493 --direction min \
        --evidence projected --verdict ceiling \
        --artifacts agent_artifacts/autobridge/mymodel-2k/bench_c60.txt

    # record a verified blocker (does NOT open downstream stages):
    python3.12 framework_loop.py blocker --run-id mymodel-2k --stage profile \
        --command "neuron-profile capture ..." --error "profiler alloc failed" \
        --log agent_artifacts/autobridge/mymodel-2k/serve.log

    python3.12 framework_loop.py audit  --run-id mymodel-2k
    python3.12 framework_loop.py status --run-id mymodel-2k
    python3.12 framework_loop.py selftest        # no side effects outside a temp dir

State lives in <project root>/agent_artifacts/autobridge/<run-id>/state.json. The project root
is the harness's CURRENT WORKING DIRECTORY: $NEURON_PROJECT_ROOT, if exported, MUST equal the cwd
(this is ENFORCED -- a mismatch is a hard config error), and is otherwise defaulted to the cwd. It
is never a hand-picked subdirectory.
Exit codes: 0 = gate open / recorded, 1 = gate CLOSED (do not proceed), 2 = usage error.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path

# The fixed order. `model_optimize` sits between `analyze` and `kernel_optimize` on purpose: configuration
# sweeps (blocks, max_num_seqs, batched tokens, optimization level, kv dtype, quantization)
# are cheap and have historically produced the largest single wins, so they must be exhausted
# before any kernel or framework code is written.
STAGES = ("plan", "entitlement", "smoke", "profile", "analyze", "model_optimize", "kernel_optimize",
          "report")

STAGE_REQUIREMENTS = {
    "plan": "Parallelism plan: the parallelism-planner's recipe in the run-spec's serving "
            "mode, every role inside its core budget. Artifact: the planner output / "
            "target_config.json.",
    "entitlement": "Per-operator entitlement floors and the binding operator "
                   "(compute vs weight-HBM vs KV-HBM vs communication).",
    "smoke": "Greedy ladder smoke test (ladder_smoke.py): the final ladder_smoke.json with a "
             "passing operating rung. If the first plan's top rung failed kv_capped while the KV "
             "cap binds: the kv_headroom_search.py result, and when it found c*, the ladder of "
             "the plan re-made at c* (at most 2 re-plans).",
    "profile": "Live device capture (nc_exec_running system trace / NTFF / ingested "
               "parquet), NOT an isolated NEFF replay and NOT a bench/serve log. Requires "
               "a passed feasibility record and a verified --phase.",
    "analyze": "Bottleneck localization from the ingested parquet, pinned to one rank with "
               "warmup excluded. Every 'X binds because Y' cites the profile artifact.",
    "model_optimize": "Configuration sweep BEFORE any kernel work: num_gpu_blocks_override, "
             "block-size, max-num-seqs, max-num-batched-tokens, optimization-level, "
             "kv-cache-dtype, quantization family.",
    "kernel_optimize": "Kernel / framework changes targeting the confirmed binding operator, "
                 "validated at production shape and batch.",
    "report": "Optimization tracker (docs/performance/<model>_optimization_tracker.md) plus "
              "floor-vs-actual calibration for the binding metric.",
}

SWEEP_AXES = ("num_gpu_blocks_override", "block_size", "max_num_seqs",
              "max_num_batched_tokens", "optimization_level", "kv_cache_dtype",
              "quantization")

# A `profile` artifact must look like an actual device capture -- not a bench stdout or a
# serve log. Best-effort signature match (FRAMEWORK D1: "verify profiling was actually
# armed ... a run that produced benchmark results but no trace files did not profile").
PROFILE_ARTIFACT_EXTS = (".ntff", ".neff", ".pb", ".parquet", ".pftrace", ".perfetto")
PROFILE_NAME_HINTS = ("nc_exec_running", "system_trace", "systrace", "sys_trace",
                      "ntff", "neff", "profile", "trace")

# A ceiling/infeasibility verdict is inadmissible while the measured/floor gap is this large;
# a large gap is an implementation finding, not a hardware wall (FRAMEWORK G1/G3/K1).
CEILING_GAP_LIMIT = 2.0

# The kernel_optimize stage's kernel-optimization loop is driven by the INNER loop-control gate
# (kernel_loop.py), which persists its state to agent_artifacts/kernel_loop/<run-id>/loop_state.json
# and only reaches status "done" at finalize. Completing 'kernel_optimize' REQUIRES a cited artifact that
# is a FINALIZED inner-loop state file -- this makes bypassing the loop (hand-delivering a kernel
# diff without running the gated iterate->analyze->implement->remeasure->verdict->confirm->finalize
# machine) impossible to record. A loop that finalized to the BASELINE winner (found no above-noise
# win) still counts as RUN: the requirement is that the loop ran to a TERMINAL state, not that it won.
LOOP_STATE_REQUIRED_KEYS = ("base_cycles", "best_cycles", "iterations", "status")


# The gate's run state is an ARTIFACT of the campaign, so it lives under the project root with
# everything else this family writes: <project root>/agent_artifacts/autobridge/<run-id>/. It used
# to take a separate $AUTOBRIDGE_STATE_DIR; that is gone, because a campaign whose gate state sits
# somewhere other than its plan, floors and profiles cannot be audited as one trail -- which is
# exactly what Gate B asks of it. Two environment variables exist in this family:
# $NEURON_PROJECT_ROOT (this) and $NEURON_AGENTIC_DEVELOPMENT_ROOT (the install).
STATE_SUBDIR = Path("agent_artifacts") / "autobridge"


def project_root() -> Path:
    """The project directory this campaign's artifacts belong to: ALWAYS the harness cwd.

    Convention (enforced at the CLI boundary by _enforce_cwd_root): $NEURON_PROJECT_ROOT, if
    exported, MUST equal the cwd; otherwise it is unset and defaults to the cwd. It is never a
    hand-picked subdirectory -- pinning it below the cwd scatters agent_artifacts off the one
    campaign trail the orchestrator must audit (a real incident this convention exists to stop).
    """
    root = os.environ.get("NEURON_PROJECT_ROOT")
    return Path(os.path.expanduser(root)) if root else Path.cwd()


def _enforce_cwd_root() -> None:
    """Refuse to run when $NEURON_PROJECT_ROOT is set to anything other than the cwd.

    The project root is a SHARED input handed to every sub-agent. A prior run pinned it to a
    repo checkout *under* the cwd, so every stage wrote its agent_artifacts off the campaign's
    cwd trail while the orchestrator audited the cwd -- two evidence trails, silently. This
    boundary makes that a hard error: unset (defaults to cwd) or exported-equal-to-cwd are the
    only accepted states. Called from main() for every subcommand except selftest (which drives
    project_root() through its own temp dir).
    """
    root = os.environ.get("NEURON_PROJECT_ROOT")
    if not root:
        return
    rp = Path(os.path.expanduser(root)).resolve()
    cwd = Path.cwd().resolve()
    if rp != cwd:
        print(
            f"CONFIG ERROR: NEURON_PROJECT_ROOT={rp} does not match the cwd ({cwd}).\n"
            f"  Convention: NEURON_PROJECT_ROOT MUST be the cwd of the harness it runs in.\n"
            f"  Pinning it to a subdirectory scatters agent_artifacts off the campaign trail\n"
            f"  the orchestrator is required to audit as one evidence chain.\n"
            f"  Fix: `unset NEURON_PROJECT_ROOT` (it defaults to the cwd), or `cd {rp}` first.",
            file=sys.stderr,
        )
        raise SystemExit(2)


def state_dir(run_id: str) -> Path:
    return project_root() / STATE_SUBDIR / run_id


def state_path(run_id: str) -> Path:
    return state_dir(run_id) / "state.json"


def load_state(run_id: str) -> dict:
    p = state_path(run_id)
    if not p.exists():
        return {"run_id": run_id, "stages": {}, "feasibility": [], "calibration": [],
                "blockers": []}
    with open(p) as f:
        st = json.load(f)
    st.setdefault("blockers", [])
    # Legacy stage aliases (state_version < 2): the stages `sweep` and `implement` were renamed
    # to `model_optimize` and `kernel_optimize`. Remap on read so an older state file still audits.
    _stages = st.setdefault("stages", {})
    for _old, _new in (("sweep", "model_optimize"), ("implement", "kernel_optimize")):
        if _old in _stages and _new not in _stages:
            _stages[_new] = _stages.pop(_old)
    st.setdefault("state_version", 2)
    return st


def save_state(run_id: str, st: dict) -> None:
    d = state_dir(run_id)
    d.mkdir(parents=True, exist_ok=True)
    with open(state_path(run_id), "w") as f:
        json.dump(st, f, indent=2, sort_keys=True)
        f.write("\n")


def missing_artifacts(paths) -> list:
    return [p for p in paths if not Path(p).exists()]


def _role_core_budget(serving, di_placement, cores_per_node):
    """Logical cores one server role may span, by serving mode.

    Colocated is one replica set serving both phases, so the whole recipe shares the node.
    Disaggregated gives each role its own budget: `single_node` splits one node between the
    prefill and the decode server, `separate_nodes` gives each role a whole node. These are
    the same three cases the parallelism planner emits (`serving`, `di_placement`), so a plan
    the planner recommends is a plan this gate accepts.
    """
    if serving != "disaggregated":
        return cores_per_node
    return cores_per_node // 2 if di_placement == "single_node" else cores_per_node


def _looks_like_capture(paths) -> bool:
    """True if ANY cited artifact plausibly IS a device capture (not a bench/serve log).

    This is deliberately permissive on the accept side (a capture dir, a known extension,
    or a trace-y name) and strict on the reject side (a lone .txt/.log/.json that only
    matches nothing). Its whole job is to stop `profile` being 'completed' on serve logs.

    The name hints are matched against the BASENAME, never the full path. The stage is
    itself called `profile`, so matching the whole path would let any parent directory
    launder the artifact: a bench stdout parked at <run>/profile/bench_stdout.txt or a
    serve log under .../traces/ would inherit the substring and pass as a capture --
    exactly the class this gate exists to reject (FRAMEWORK D1).
    """
    for p in paths:
        pl = str(p).lower()
        if any(pl.endswith(e) for e in PROFILE_ARTIFACT_EXTS):
            return True
        if any(h in Path(p).name.lower() for h in PROFILE_NAME_HINTS):
            return True
        pth = Path(p)
        if pth.is_dir() and any(pth.iterdir()):   # a non-empty capture directory
            return True
    return False


def _looks_like_finalized_loop(paths) -> bool:
    """True if ANY cited artifact is a FINALIZED inner-loop state file (status == 'done').

    Mirrors _looks_like_capture: strict on the reject side, so a hand-picked kernel/validation
    file cannot stand in for the loop-control state the inner gate finalized. The inner loop's
    state file (kernel_loop.py) carries the base/best cycle chain, the per-iteration records, and a
    status that only reaches 'done' at finalize; a loop that ran but found no above-noise win
    finalizes to the baseline winner and still qualifies (the requirement is that the loop RAN to a
    terminal state, not that it won).
    """
    for p in paths:
        pth = Path(p)
        if not pth.is_file():
            continue
        try:
            doc = json.loads(pth.read_text())
        except Exception:
            continue
        if isinstance(doc, dict) and doc.get("status") == "done" \
                and all(k in doc for k in LOOP_STATE_REQUIRED_KEYS):
            return True
    return False


def _smoke_verdict(paths) -> tuple:
    """(error or None, summary) for the cited smoke artifacts (SKILL Steps 2a-2d).

    The final ladder is the one with the highest `replan`. It must have a passing operating
    rung. A first-plan ladder whose top rung failed kv_capped while the KV cap binds needs the
    KV-cap search; a search that found c* needs the re-planned ladder run at c*."""
    ladders, searches = [], []
    for p in paths:
        try:
            doc = json.loads(Path(p).read_text())
        except Exception:
            continue
        if not isinstance(doc, dict):
            continue
        if doc.get("artifact_type") == "ladder_smoke":
            ladders.append(doc)
        elif doc.get("artifact_type") == "kv_headroom_search":
            searches.append(doc)
    if not ladders:
        return ("none of the cited artifacts is a ladder_smoke.json. Run the greedy ladder "
                "smoke test (SKILL Step 2a): ladder_smoke.py ladder --result <result.json> "
                "--context <ctx> --serve-cmd <cmd> --out agent_artifacts/ladder_smoke.json", None)
    if any(int(d.get("replan", 0)) > 2 for d in ladders):
        return ("a cited ladder is re-plan > 2. Re-plan at most twice at the searched cap; "
                "then carry the operating rung you have.", None)
    final = max(ladders, key=lambda d: int(d.get("replan", 0)))
    if not final.get("operating_rung"):
        return (f"no rung of the final ladder (re-plan {final.get('replan', 0)}) passed: the "
                "config is infeasible as planned. Return to Step 1 with the failure logs, "
                "re-plan, and smoke the new plan.", None)
    first = [d for d in ladders if int(d.get("replan", 0)) == 0]
    eligible = any(d.get("kv_search_eligible") for d in first)
    search = searches[-1] if searches else None
    if eligible and search is None:
        return ("the top rung failed kv_capped while the KV cap binds. Run the KV-cap search "
                "(SKILL Step 2b): kv_headroom_search.py search --ladder <ladder_smoke.json> "
                "--out agent_artifacts/kv_headroom.json, and cite it.", None)
    if int(final.get("replan", 0)) >= 1 and (search is None or search.get("status") != "found"):
        return ("a re-planned ladder needs the KV-cap search that found its cap; cite "
                "kv_headroom.json.", None)
    if search is not None and search.get("status") == "found":
        c_star = float(search["c_star"])
        if int(final.get("replan", 0)) < 1 or abs(float(final.get("cap", -1)) - c_star) > 1e-9:
            return (f"the KV-cap search found c* = {c_star:g}. Write it into the run-spec "
                    "(kv_headroom_search.py runspec), re-plan, re-run entitlement, and smoke "
                    f"the new plan with ladder_smoke.py --cap {c_star:g} --replan 1 (SKILL "
                    "Steps 2c-2d). Cite that ladder.", None)
    op = final["operating_rung"]
    return (None, {"cap": final.get("cap"), "replan": int(final.get("replan", 0)),
                   "context": final.get("context"),
                   "configuration_id": final.get("configuration_id"),
                   "operating_rung": op,
                   "kv_search": (search or {}).get("status")})


OPTIMIZE_STAGES = ("model_optimize", "kernel_optimize")

# A vendor manifest records the kernel(s) the loop produced and where they were copied into the
# model tree. `complete kernel_optimize` requires one whose copied[] targets exist on disk.
VENDOR_MANIFEST_KEYS = ("winner_sha", "copied")


def _looks_like_vendor_manifest(paths) -> bool:
    """True if ANY cited artifact is a vendor manifest whose copied[] targets all exist on disk."""
    for p in paths:
        pth = Path(p)
        if not pth.is_file():
            continue
        try:
            doc = json.loads(pth.read_text())
        except Exception:
            continue
        if isinstance(doc, dict) and all(k in doc for k in VENDOR_MANIFEST_KEYS):
            copied = doc.get("copied") or []
            if copied and all(Path(c).exists() for c in copied):
                return True
    return False


def _compute_validation(args) -> dict:
    """Compute the model-level WIN verdict from the scalars the agent recorded (DEVICE metric).

    The win is a measured improvement in the binding leg/op's DEVICE TIME (direction=min): a lower
    `post` than `baseline`. For a CODE change (`--sub framework_model_code|kernel`) the config is
    held fixed and the output must match, so `same_config` and `equivalence_passed` are REQUIRED;
    for a CONFIG change the config is the thing that changed, so `same_config` does not apply and no
    equivalence is needed. `binding_op_moved` is ADVISORY (recorded, never flips the verdict).
    Single-shot for now -- no noise margin (see the design's hardening hook). The verdict is computed
    HERE (code), never asserted by the agent (cf. the cycle oracle's D19 discipline).
    """
    sub = getattr(args, "sub", None)
    baseline = getattr(args, "baseline", None)
    post = getattr(args, "post", None)
    same_config = bool(getattr(args, "same_config", False))
    changed = bool(getattr(args, "changed_path_executed", False))
    equiv = bool(getattr(args, "equivalence_passed", False))
    moved = bool(getattr(args, "binding_op_moved", False))
    requires_equiv = sub in ("framework_model_code", "kernel")
    improved = (baseline is not None and post is not None and post < baseline)
    equiv_ok = equiv if requires_equiv else True
    same_config_ok = same_config if requires_equiv else True   # same-config matters for code changes
    verdict = "win" if (same_config_ok and changed and improved and equiv_ok) else "no_win"
    delta_pct = (round(100.0 * (post - baseline) / baseline, 3)
                 if (baseline not in (None, 0) and post is not None) else None)
    return {
        "sub": sub, "metric": "device_time_ns", "direction": "min",
        "baseline": baseline, "post": post, "delta_pct": delta_pct,
        "same_config": same_config, "changed_path_executed": changed,
        "binding_op_moved": moved,
        "equivalence_passed": (equiv if requires_equiv else None),
        "improved": improved, "verdict": verdict,
    }


def _win_missing_reason(v: dict) -> str:
    """Human-readable reason a validation is not a win (for the GATE CLOSED message)."""
    reasons = []
    is_code = v["sub"] in ("framework_model_code", "kernel")
    if is_code and not v["same_config"]:
        reasons.append("--same-config not asserted (config held fixed for a code change)")
    if not v["changed_path_executed"]:
        reasons.append("--changed-path-executed not asserted (the changed path must run in the post profile)")
    if not v["improved"]:
        reasons.append(f"device time did not improve (baseline={v['baseline']} post={v['post']})")
    if is_code and not v["equivalence_passed"]:
        reasons.append("--equivalence-passed not asserted (code changes must pass numeric equivalence)")
    return "; ".join(reasons) or "unknown"


def _latest_per_metric(records) -> dict:
    """Current verdict per metric = its MOST RECENT record. Used for BOTH feasibility and
    calibration -- each is an append-only list of `{"metric": ..., ...}` records.

    Records are append-only (the history is the audit trail), so a metric that was
    infeasible at first and was then re-recorded after a config/precision change must
    not stay blocked forever -- only the latest entry per metric decides. The same holds
    for calibration: an early `ceiling`/`met+projected` verdict that was later superseded
    by an honest re-calibration must not wedge `report` for the rest of the run.
    """
    latest = {}
    for r in records:                      # appended in chronological order
        latest[r["metric"]] = r
    return latest


def _latest_per_leg(records) -> dict:
    """Current calibration per LEG = its most recent record carrying that `leg` tag.

    `stopcheck` is per-leg (a leg-mode SLA has an independent config + verdict per leg), so
    a campaign may not be declared done until EVERY declared leg has a passing calibration.
    Calibration records written without a `--leg` tag are invisible here on purpose: an
    untagged number cannot certify a leg, which is exactly what stops a skipped leg (the
    latency leg had ZERO calibration and nothing complained -- FRAMEWORK K6) from hiding.
    """
    latest = {}
    for r in records:
        leg = r.get("leg")
        if leg:
            latest[leg] = r
    return latest


def _gap(ratio: float) -> float:
    """Direction-agnostic distance from the floor. actual/floor for a ceiling metric and
    floor/actual for a throughput metric both collapse to 'how many x off the floor'."""
    if not ratio:
        return float("inf")
    return max(ratio, 1.0 / ratio)


def _fail(msg: str) -> int:
    print(f"GATE CLOSED: {msg}", file=sys.stderr)
    return 1


def cmd_check(args) -> int:
    """Refuse to open a stage until every predecessor is complete with existing artifacts."""
    if args.stage not in STAGES:
        print(f"unknown stage {args.stage!r}; expected one of {STAGES}", file=sys.stderr)
        return 2
    st = load_state(args.run_id)
    idx = STAGES.index(args.stage)

    for prior in STAGES[:idx]:
        rec = st["stages"].get(prior)
        if not rec or rec.get("status") != "complete":
            return _fail(
                f"cannot start '{args.stage}': prerequisite stage '{prior}' is not complete.\n"
                f"  '{prior}' requires: {STAGE_REQUIREMENTS[prior]}\n"
                f"  Do that stage first, then: framework_loop.py complete {prior} "
                f"--run-id {args.run_id} --artifacts <paths> --findings <text>"
            )
        gone = missing_artifacts(rec.get("artifacts", []))
        if gone:
            return _fail(
                f"cannot start '{args.stage}': stage '{prior}' cites artifacts that no longer "
                f"exist on disk: {gone}. Re-run '{prior}' or correct its artifact paths."
            )
        # A completed 'smoke' must still cite a passing final ladder (re-read: it can be edited).
        if prior == "smoke":
            err, _ = _smoke_verdict(rec.get("artifacts", []))
            if err:
                return _fail(f"cannot start '{args.stage}': the recorded 'smoke' no longer "
                             f"passes: {err}")
        # A completed 'profile' whose artifacts are not a capture is not a profile.
        if prior == "profile" and not _looks_like_capture(rec.get("artifacts", [])):
            return _fail(
                f"cannot start '{args.stage}': the recorded 'profile' artifacts are not a "
                f"device capture (they look like bench/serve output). Re-do 'profile' with a "
                f"real nc_exec_running / NTFF / parquet capture (FRAMEWORK D1, KERNEL A1)."
            )
        # A completed 'kernel_optimize' whose artifacts lack a finalized inner-loop state = loop bypassed.
        if prior == "kernel_optimize" and not _looks_like_finalized_loop(rec.get("artifacts", [])):
            return _fail(
                f"cannot start '{args.stage}': the recorded 'kernel_optimize' artifacts do not include a "
                f"FINALIZED inner-loop state file (loop_state.json, status 'done'). The kernel loop "
                f"was BYPASSED. Re-do 'kernel_optimize' driven by the inner loop-control gate "
                f"(kernel_loop.py) and cite its finalized loop_state.json (KERNEL K11)."
            )
        # A completed optimize stage must carry a recorded model-level WIN (re-validated on entry,
        # like profile's capture check) -- so deleting the win or its profiles re-closes the gate.
        if prior in OPTIMIZE_STAGES and (rec.get("validation") or {}).get("verdict") != "win":
            return _fail(
                f"cannot start '{args.stage}': stage '{prior}' carries no recorded model-level WIN "
                f"(validation.verdict != 'win'). Drive '{prior}' to a measured device-time win, or "
                f"report the outcome at 'report' as a documented miss (K1)."
            )

    # smoke and profile additionally require a feasibility verdict that did not fail
    if args.stage in ("smoke", "profile"):
        fes = st.get("feasibility", [])
        if not fes:
            return _fail(
                f"cannot start '{args.stage}': no feasibility record. The entitlement floor is a "
                "LOWER bound -- if it already violates the SLA, profiling that cell cannot "
                "produce a passing number. Record it first:\n"
                "  framework_loop.py feasibility --run-id %s --metric <name> --floor <v> --sla <v> "
                "--direction {max|min}" % args.run_id
            )
        bad = [f for f in _latest_per_metric(fes).values()
               if not f["feasible"] and not f.get("resolved")]
        if bad:
            names = ", ".join(f"{f['metric']} (floor {f['floor']} vs SLA {f['sla']})"
                              for f in bad)
            return _fail(
                f"cannot start '{args.stage}': the entitlement floor already misses the SLA on: "
                f"{names}. Change the config or precision first (in-scope axes: FP8 "
                f"weights/compute, TP/DP, batch and max_num_seqs, KV dtype, blocks, "
                f"bucketing, and -- where the planner recommends it -- disaggregated "
                f"serving), re-record feasibility, then profile."
            )

    # report additionally requires calibration, and forbids an unfounded ceiling verdict
    if args.stage == "report":
        cals = st.get("calibration", [])
        if not cals:
            return _fail(
                "cannot start 'report': no floor-vs-actual calibration recorded. The plan and "
                "entitlement numbers are theoretical lower bounds; a report that never "
                "compares them to a measured run cannot state whether the SLA is met.\n"
                "  framework_loop.py calibrate --run-id %s --metric <name> --floor <v> --actual <v> "
                "--artifacts <bench output>" % args.run_id
            )
        # Only the CURRENT calibration per metric decides, exactly as for feasibility above.
        # Iterating the full append-only history would let one early `ceiling` (or
        # `met+projected`) record wedge `report` permanently, even after the metric was
        # honestly re-calibrated.
        for c in _latest_per_metric(cals).values():
            verdict = c.get("verdict")
            gap = _gap(c.get("actual_over_floor") or 0.0)
            if verdict in ("ceiling", "infeasible", "exhausted_miss") and gap >= CEILING_GAP_LIMIT:
                return _fail(
                    f"cannot report '{verdict}' for {c['metric']}: measured/floor gap is "
                    f"{gap:.2f}x. A large measured/floor gap means the DEPLOYMENT binds, not "
                    f"the hardware (FRAMEWORK G1/G3/K1). The admissible verdict is 'not_yet' "
                    f"with the untried in-scope layers named (config sweep, precision, kernel "
                    f"on the binding op). 'infeasible'/'exhausted_miss' at a >{CEILING_GAP_LIMIT:g}x "
                    f"gap requires stakeholder sign-off, not this gate."
                )
            # A MET verdict may not rest on a GENERIC projection (FRAMEWORK E5): a node
            # aggregate must be MEASURED with replicas running concurrently. EXCEPTION:
            # 'dp_projected' is the sanctioned DP-style projection -- a per-replica MEASURED
            # number x N INDEPENDENT single-node-colocated DP replicas (independent processes
            # coupled only by shared HBM bandwidth), so per-replica x N IS admissible for MET;
            # only a generic 'projected' number is refused here.
            if verdict == "met" and c.get("evidence") == "projected":
                return _fail(
                    f"cannot report '{c['metric']}' MET on a GENERIC PROJECTED number. A node "
                    f"aggregate must be MEASURED with replicas running concurrently, or "
                    f"recorded as a DP-style projection (--evidence dp_projected: a per-replica "
                    f"MEASURED number x N independent single-node-colocated DP replicas), not "
                    f"arbitrarily extrapolated x N (FRAMEWORK E5). Run the concurrent bench, or "
                    f"use dp_projected when the per-replica number is measured, then re-calibrate."
                )

    print(f"GATE OPEN: '{args.stage}' may proceed (run-id={args.run_id}).")
    print(f"  This stage requires: {STAGE_REQUIREMENTS[args.stage]}")
    if args.stage == "model_optimize":
        print(f"  Sweep at least these axes before any kernel work: {', '.join(SWEEP_AXES)}")
    return 0


def cmd_complete(args) -> int:
    if args.stage not in STAGES:
        print(f"unknown stage {args.stage!r}; expected one of {STAGES}", file=sys.stderr)
        return 2
    if not args.artifacts:
        return _fail(
            f"cannot complete '{args.stage}' with no artifacts. Every stage must leave "
            "primary evidence on disk (planner output, profile parquet, bench stdout, "
            "tracker markdown). A narrative summary is not evidence."
        )
    gone = missing_artifacts(args.artifacts)
    if gone:
        return _fail(
            f"cannot complete '{args.stage}': these cited artifacts do not exist: {gone}. "
            "This is the single most common failure mode -- a confident, well-formatted "
            "claim with no artifact behind it. Produce the artifact or fix the path."
        )

    # `plan` must carry the Gate A reconciliation, not just a planner artifact. Gate A (classify
    # the ask, then reconcile it to a concrete DP x TP) was the one gate in this workflow with no
    # machine representation at all: an agent could complete `plan` having never classified the
    # ask, and the omission left no trace to audit. It also guards the most consequential call in
    # the campaign -- a premature "infeasible" ends it -- so it is recorded here, where the state
    # is written, and re-checked by `audit` for state that was edited after the fact.
    if args.stage == "plan":
        missing = [f"--{n.replace('_', '-')}" for n in
                   ("ask_type", "dp", "tp", "cores_per_node")
                   if getattr(args, n, None) in (None, "")]
        if missing:
            return _fail(
                f"cannot complete 'plan' without the Gate A reconciliation: {', '.join(missing)}. "
                "Gate A is: classify the ask (latency | throughput | joint), then reconcile it to "
                "a concrete DP x TP config BEFORE profiling or calling anything infeasible. A "
                "planner artifact alone does not show the ask was classified or the config "
                "reconciled. Example: --ask-type joint --dp 8 --tp 8 --cores-per-node 64"
            )
        if min(args.dp, args.tp, args.cores_per_node) < 1:
            return _fail(
                f"cannot complete 'plan': --dp ({args.dp}), --tp ({args.tp}) and "
                f"--cores-per-node ({args.cores_per_node}) must each be >= 1."
            )
        serving = getattr(args, "serving", None) or "colocated"
        di_placement = getattr(args, "di_placement", None) or "single_node"
        prefill_dp = getattr(args, "prefill_dp", None)
        prefill_tp = getattr(args, "prefill_tp", None)
        di = serving == "disaggregated"
        if not di and (prefill_dp or prefill_tp):
            return _fail(
                "cannot complete 'plan': --prefill-dp/--prefill-tp describe the DI prefill "
                "server and apply only to --serving disaggregated."
            )
        if di:
            missing_role = [f"--{n.replace('_', '-')}" for n in ("prefill_dp", "prefill_tp")
                            if getattr(args, n, None) in (None, "")]
            if missing_role:
                return _fail(
                    f"cannot complete 'plan': --serving disaggregated needs the prefill role "
                    f"too: {', '.join(missing_role)}. The planner recommends the two roles "
                    "independently, so record both: --dp/--tp is the decode server "
                    "(kv_consumer) and --prefill-dp/--prefill-tp is the prefill server "
                    "(kv_producer)."
                )
            if min(prefill_dp, prefill_tp) < 1:
                return _fail(
                    f"cannot complete 'plan': --prefill-dp ({prefill_dp}) and "
                    f"--prefill-tp ({prefill_tp}) must each be >= 1."
                )
        # Each server role must fit the cores its placement gives it. Colocated shares one
        # node; DI gives each role half a node (single_node) or a whole one (separate_nodes).
        budget = _role_core_budget(serving, di_placement, args.cores_per_node)
        roles = [("decode" if di else "colocated", args.dp, args.tp)]
        if di:
            roles.append(("prefill", prefill_dp, prefill_tp))
        for role, dp, tp in roles:
            if dp * tp > budget:
                scope = (f"serving is colocated, so the whole DP x TP recipe shares the node's "
                         f"{args.cores_per_node} cores"
                         if not di else
                         f"--di-placement {di_placement} gives each server role {budget} "
                         f"of the node's {args.cores_per_node} cores")
                return _fail(
                    f"cannot complete 'plan': the {role} role's DP x TP = {dp} x {tp} = "
                    f"{dp * tp} exceeds its {budget}-core budget. {scope}. Re-plan within the "
                    "budget, or report a documented miss (best achievable, binding operator, "
                    "remaining headroom, what would be required)."
                )

    smoke = None
    if args.stage == "smoke":
        err, smoke = _smoke_verdict(args.artifacts)
        if err:
            return _fail(f"cannot complete 'smoke': {err}")

    # profile must be an actual device capture with a verified phase (FRAMEWORK D1, KERNEL F1)
    if args.stage == "profile":
        if not _looks_like_capture(args.artifacts):
            return _fail(
                "cannot complete 'profile': none of the cited artifacts look like a device "
                "capture (expected NTFF/NEFF/system-trace/parquet or a non-empty capture "
                "dir). Bench stdout and serve logs are NOT a profile -- a run that produced "
                "benchmark numbers but no trace did not profile (FRAMEWORK D1, KERNEL A1). "
                "Capture the live nc_exec_running trace and cite it. If capture genuinely "
                "failed, record it with: framework_loop.py blocker --run-id %s --stage profile "
                "--command <cmd> --error <on-device error> --log <path>  (this does NOT "
                "open 'analyze')." % args.run_id
            )
        if not getattr(args, "phase", None):
            return _fail(
                "cannot complete 'profile' without --phase {prefill|decode}. A capture's "
                "phase must be verified from primary fields (decode-kernel vs prefill-kernel "
                "instruction counts), not assumed from its label (KERNEL F1)."
            )

    if args.stage == "model_optimize":
        swept = set(args.swept or [])
        unknown = swept - set(SWEEP_AXES)
        if unknown:
            print(f"note: unrecognized sweep axes recorded: {sorted(unknown)}", file=sys.stderr)
        if not swept:
            return _fail(
                "cannot complete 'model_optimize' without naming the axes swept via --swept. "
                f"Expected some of: {', '.join(SWEEP_AXES)}"
            )

    # kernel_optimize must be backed by a FINALIZED inner-loop state file (the kernel loop is driven by
    # the INNER loop-control gate); citing hand-picked kernel artifacts instead means the loop was
    # bypassed, which is exactly the failure this precondition makes unrecordable (KERNEL K11).
    if args.stage == "kernel_optimize" and not _looks_like_finalized_loop(args.artifacts):
        return _fail(
            "cannot complete 'kernel_optimize': none of the cited artifacts is a FINALIZED inner-loop "
            "state file (agent_artifacts/kernel_loop/<run-id>/loop_state.json with status 'done'). "
            "The kernel loop MUST be driven by the inner loop-control gate (kernel_loop.py): "
            "baseline -> check iterate -> record-analyze -> check implement -> record-candidates -> "
            "record-remeasure -> verdict -> [confirm] -> finalize. Run it to finalize (a loop that "
            "finds no above-noise win still finalizes to the baseline winner) and cite its "
            "loop_state.json here. Bypassing the inner gate is not recordable."
        )

    # kernel_optimize additionally requires a VENDOR MANIFEST whose copied kernel targets exist under
    # the model's kernels dir (design Phase 5): the loop winner must be vendored + integrated before
    # the model-level win is measured.
    if args.stage == "kernel_optimize" and not _looks_like_vendor_manifest(args.artifacts):
        return _fail(
            "cannot complete 'kernel_optimize': no vendor_manifest.json among the cited artifacts "
            "whose copied[] kernel targets exist under the model's kernels dir. Vendor the loop "
            "winner into <model_dir>/kernels/ and cite the manifest (design Phase 5)."
        )

    # Both optimize stages are WIN-GATED (design Phase 3): the gate closes only on a MEASURED
    # device-time win, backed by the pre/post model-level profiles cited in --artifacts. A genuine
    # no-win refuses to close and is reported at 'report' as a documented miss (K1 unchanged).
    validation = None
    if args.stage in OPTIMIZE_STAGES:
        if not _looks_like_capture(args.artifacts):
            return _fail(
                f"cannot complete '{args.stage}': cite the pre/post model-level device profiles "
                f"(capture-class: NTFF/NEFF/system-trace/parquet or a non-empty capture dir) that "
                f"back the win. Bench stdout / serve logs are not a profile (FRAMEWORK D1)."
            )
        validation = _compute_validation(args)
        if validation["verdict"] != "win":
            return _fail(
                f"cannot complete '{args.stage}': model-level validation is NOT a win "
                f"({_win_missing_reason(validation)}). This gate closes only on a measured "
                f"device-time win: --sub {{config|framework_model_code|kernel}} --baseline <ns> "
                f"--post <ns> [--same-config] --changed-path-executed [--equivalence-passed]. A "
                f"genuine no-win is reported at 'report' as a documented miss (K1), not closed here."
            )

    st = load_state(args.run_id)
    st["stages"][args.stage] = {
        "status": "complete",
        "artifacts": list(args.artifacts),
        "key_findings": args.findings or "",
        "swept_axes": sorted(set(args.swept or [])),
        "phase": getattr(args, "phase", None) or "",
        "validation": validation,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if smoke is not None:
        st["stages"]["smoke"]["smoke"] = smoke
    # The Gate A record is what makes the reconciliation auditable rather than merely asserted.
    if args.stage == "plan":
        rec = {
            "ask_type": args.ask_type,
            "serving": serving,
            "dp": args.dp,
            "tp": args.tp,
            "cores_per_node": args.cores_per_node,
            "cores_used": args.dp * args.tp,
        }
        if serving == "disaggregated":
            rec.update(di_placement=di_placement, role="decode_server",
                       kv_role="kv_consumer",
                       prefill={"role": "prefill_server", "kv_role": "kv_producer",
                                "dp": prefill_dp, "tp": prefill_tp,
                                "cores_used": prefill_dp * prefill_tp},
                       role_core_budget=_role_core_budget(
                           serving, di_placement, args.cores_per_node))
        st["stages"]["plan"]["reconciliation"] = rec
    save_state(args.run_id, st)
    print(f"RECORDED: '{args.stage}' complete with {len(args.artifacts)} verified artifact(s).")
    nxt = STAGES[STAGES.index(args.stage) + 1] if args.stage != STAGES[-1] else None
    if nxt:
        print(f"  Next: framework_loop.py check {nxt} --run-id {args.run_id}")
    return 0


def _meets(actual: float, sla: float, direction: str) -> bool:
    """direction='max' -> actual must be <= sla (a ceiling, e.g. TTFT ms).
       direction='min' -> actual must be >= sla (a floor, e.g. tok/s)."""
    return actual <= sla if direction == "max" else actual >= sla


def cmd_feasibility(args) -> int:
    feasible = _meets(args.floor, args.sla, args.direction)
    st = load_state(args.run_id)
    st.setdefault("feasibility", []).append({
        "metric": args.metric, "floor": args.floor, "sla": args.sla,
        "direction": args.direction, "feasible": feasible,
        "resolved": bool(args.resolved), "note": args.note or "",
        "evidence": getattr(args, "evidence", "measured") or "measured",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    })
    save_state(args.run_id, st)
    verdict = "FEASIBLE" if feasible else "INFEASIBLE AT THE FLOOR"
    print(f"RECORDED feasibility: {args.metric} floor={args.floor} vs SLA={args.sla} "
          f"({args.direction}) -> {verdict}")
    if not feasible and not args.resolved:
        print("  'profile' is now BLOCKED for this run until the config or precision changes "
              "and feasibility is re-recorded. The floor is a lower bound: no kernel work can "
              "beat it.")
    return 0


def cmd_calibrate(args) -> int:
    gone = missing_artifacts(args.artifacts or [])
    if gone:
        return _fail(f"calibration artifacts do not exist: {gone}")
    verdict = getattr(args, "verdict", None)
    evidence = getattr(args, "evidence", "measured") or "measured"
    ratio = (args.actual / args.floor) if args.floor else float("inf")
    st = load_state(args.run_id)
    st.setdefault("calibration", []).append({
        "metric": args.metric, "floor": args.floor, "actual": args.actual,
        "actual_over_floor": round(ratio, 3),
        "verdict": verdict, "evidence": evidence,
        "leg": getattr(args, "leg", None) or None,
        "untried": list(getattr(args, "untried", None) or []),
        "artifacts": list(args.artifacts or []),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    })
    save_state(args.run_id, st)
    tag = f" verdict={verdict}" if verdict else ""
    print(f"RECORDED calibration: {args.metric} floor={args.floor} actual={args.actual} "
          f"-> actual/floor = {ratio:.2f}x (gap {_gap(ratio):.2f}x, {evidence}){tag}")
    if verdict in ("ceiling", "infeasible") and _gap(ratio) >= CEILING_GAP_LIMIT:
        print("  NOTE: this verdict will be REJECTED at 'report' -- the gap is large, so this "
              "is an implementation finding, not a hardware ceiling (G1/G3/K1).")
    return 0


def cmd_blocker(args) -> int:
    """Record / resolve / escalate a VERIFIED capture/tooling blocker.

    Creating a blocker is an audit record only -- it does NOT open any downstream stage.
    NEW (FRAMEWORK K7): a blocker on a BINDING metric (`--binding`) cannot be discharged by
    merely being written down. `stopcheck` refuses a campaign-done verdict while any binding
    blocker is OPEN. To close it you must either RESOLVE it (`--resolve <id> --artifact
    <retry-evidence>`: the named workaround was actually attempted and left evidence on disk)
    or ESCALATE it (`--escalate <id> --reason <text>`: handed to a stakeholder). Recording a
    blocker -- even one that names its own workaround -- is no longer a silent exit.
    """
    # --- closure modes -------------------------------------------------------------------
    if getattr(args, "resolve", None) or getattr(args, "escalate", None):
        st = load_state(args.run_id)
        bid = args.resolve or args.escalate
        blk = next((b for b in st.get("blockers", []) if b.get("id") == bid), None)
        if not blk:
            return _fail(f"no blocker with id {bid!r} to close; see framework_loop.py status.")
        if args.resolve:
            art = list(args.artifacts or [])
            if not art:
                return _fail(
                    "resolving a blocker requires --artifact <retry-evidence>: proof the "
                    "named workaround was actually ATTEMPTED (a capture/bench/log on disk). "
                    "Writing the workaround down is not resolving it.")
            gone = missing_artifacts(art)
            if gone:
                return _fail(f"blocker --artifact does not exist: {gone}")
            blk["resolved"] = True
            blk["resolution_artifacts"] = art
            blk["resolution_note"] = args.note or ""
            blk["closed_ts"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            save_state(args.run_id, st)
            print(f"RESOLVED blocker {bid}: workaround attempted, evidence {art}.")
            return 0
        # escalate
        if not args.reason:
            return _fail("escalating a blocker requires --reason (the stakeholder hand-off).")
        blk["escalated"] = True
        blk["escalation_reason"] = args.reason
        blk["closed_ts"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        save_state(args.run_id, st)
        print(f"ESCALATED blocker {bid}: {args.reason}")
        return 0

    # --- creation ------------------------------------------------------------------------
    if not args.command or not args.error:
        return _fail(
            "a blocker must carry the exact --command and the on-device --error (a log "
            "excerpt via --log is strongly recommended). Anything less is a hypothesis, "
            "not a verified blocker (FRAMEWORK B7, KERNEL A10)."
        )
    log = args.log or ""
    if log and not Path(log).exists():
        return _fail(f"cited blocker --log does not exist: {log}")
    st = load_state(args.run_id)
    bid = f"b{len(st.setdefault('blockers', [])) + 1}"
    st["blockers"].append({
        "id": bid,
        "stage": args.stage or "", "command": args.command, "error": args.error,
        "log": log, "note": args.note or "",
        "workaround": getattr(args, "workaround", "") or "",
        "binding": bool(getattr(args, "binding", False)),
        "resolved": False, "escalated": False,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    })
    save_state(args.run_id, st)
    print(f"RECORDED blocker {bid} @ {args.stage or '<unspecified>'}: {args.error}")
    print("  NOTE: a blocker is an audit record; it does NOT open downstream stages.")
    if getattr(args, "binding", False):
        wa = getattr(args, "workaround", "") or "<none named>"
        print(f"  BINDING blocker: 'stopcheck' will REFUSE campaign-done until this is closed.")
        print(f"  Named workaround: {wa}")
        print(f"  Close it with:  framework_loop.py blocker --run-id {args.run_id} --resolve {bid} "
              f"--artifact <retry-evidence>   (attempt the workaround first), or")
        print(f"                  framework_loop.py blocker --run-id {args.run_id} --escalate {bid} "
              f"--reason <stakeholder hand-off>")
    else:
        print("  Resolve the capture (raise the watchdog, shrink the window, free profiler "
              "HBM) before advancing (KERNEL A4/A10).")
    return 0


def cmd_stopcheck(args) -> int:
    """The ONLY gate that may declare a campaign DONE. Enforces the real stop condition --
    which 'all 7 stages ran once' (audit) does NOT.

    For EACH declared leg (--legs, default latency+throughput) the current calibration must:
      * exist and carry that leg's `--leg` tag (a skipped leg has none -> FAIL);
      * be `--evidence measured` (you may KEEP WORKING on a projected number, never STOP on
        one -- E5);
      * have verdict `met`, OR `exhausted_miss` with an EMPTY untried-layers list AND gap
        < CEILING_GAP_LIMIT (a large gap is an implementation finding, not an exhausted miss
        -- G1/G3/K1). `not_yet` is NON-TERMINAL by construction and always FAILS stopcheck.
    Plus: every stage must be RUN (audit), and no BINDING blocker may be open.
    Exit 0 only if the campaign may honestly be declared done.
    """
    legs = args.legs or ["latency", "throughput"]
    st = load_state(args.run_id)
    problems = []

    # 1. all stages RUN (reuse audit's right-class check)
    for s in STAGES:
        rec = st["stages"].get(s)
        ok = bool(rec and rec.get("status") == "complete"
                  and not missing_artifacts(rec.get("artifacts", [])))
        if ok and s == "profile" and not _looks_like_capture(rec.get("artifacts", [])):
            ok = False
        if not ok:
            problems.append(f"stage '{s}' is NOT RUN (no right-class evidence).")

    # 2. per-leg calibration
    per_leg = _latest_per_leg(st.get("calibration", []))
    for leg in legs:
        c = per_leg.get(leg)
        if not c:
            problems.append(
                f"leg '{leg}': NO calibration tagged --leg {leg}. A leg with no measured "
                f"floor-vs-actual is UNCERTIFIED (it cannot be silently skipped).")
            continue
        verdict = c.get("verdict")
        evidence = c.get("evidence", "measured")
        gap = _gap(c.get("actual_over_floor") or 0.0)
        if evidence not in ("measured", "dp_projected"):
            problems.append(
                f"leg '{leg}': calibration is '{evidence}', not measured. You may keep "
                f"working on a generic projection but may not STOP on one (E5). A "
                f"'dp_projected' aggregate (per-replica MEASURED x N independent colocated "
                f"DP replicas) IS admissible to stop on (E5 DP exception).")
        if verdict == "met":
            pass
        elif verdict == "exhausted_miss":
            untried = c.get("untried") or []
            if untried:
                problems.append(
                    f"leg '{leg}': verdict 'exhausted_miss' but untried in-scope layers "
                    f"remain: {untried}. Drive them to a verdict first.")
            if gap >= CEILING_GAP_LIMIT:
                problems.append(
                    f"leg '{leg}': 'exhausted_miss' at {gap:.2f}x gap is inadmissible "
                    f"(>{CEILING_GAP_LIMIT:g}x = implementation finding, not exhausted -- "
                    f"G1/G3/K1). Needs stakeholder sign-off, not stopcheck.")
        else:  # not_yet / ceiling / infeasible / None
            problems.append(
                f"leg '{leg}': verdict '{verdict}' is NON-TERMINAL. 'not_yet' means keep "
                f"going; 'ceiling'/'infeasible' need sign-off. Only 'met' or a small-gap "
                f"'exhausted_miss' with no untried layers may stop.")

    # 3. no open BINDING blocker
    for b in st.get("blockers", []):
        if b.get("binding") and not (b.get("resolved") or b.get("escalated")):
            wa = b.get("workaround") or "<none named>"
            problems.append(
                f"binding blocker {b.get('id')} is OPEN (workaround: {wa}). Attempt the "
                f"workaround and `--resolve` it, or `--escalate` it, before stopping.")

    print(f"STOPCHECK run-id={args.run_id}  legs={legs}")
    if problems:
        for p in problems:
            print(f"  BLOCKED: {p}")
        print("  => CAMPAIGN NOT DONE. Do NOT call goal complete; drive the items above to a "
              "verdict.")
        return 1
    for leg in legs:
        c = per_leg[leg]
        print(f"  OK: leg '{leg}' {c.get('verdict')} @ {c.get('evidence')} "
              f"(gap {_gap(c.get('actual_over_floor') or 0.0):.2f}x)")
    print("  => CAMPAIGN MAY BE DECLARED DONE (all legs certified, no open binding blocker).")
    return 0


def cmd_audit(args) -> int:
    """Coverage audit, runnable on PARTIAL state at any time (FRAMEWORK J5/J14): a stage
    with no right-class artifact is NOT RUN, regardless of what a narrative claims."""
    st = load_state(args.run_id)
    print(f"COVERAGE AUDIT run-id={args.run_id}  (a stage with no right-class artifact = NOT RUN)")
    all_run = True
    for s in STAGES:
        rec = st["stages"].get(s)
        ok = bool(rec and rec.get("status") == "complete"
                  and not missing_artifacts(rec.get("artifacts", [])))
        why = ""
        if ok and s == "profile" and not _looks_like_capture(rec.get("artifacts", [])):
            ok, why = False, " (artifacts are not a device capture)"
        # A plan whose Gate A reconciliation is absent did not pass Gate A, whatever its
        # artifact says. `complete` enforces this at write time; re-checking here catches a
        # state.json that was hand-edited or produced by an older gate.
        if ok and s == "plan":
            rc = rec.get("reconciliation") or {}
            pf = rc.get("prefill") or {}
            serving = rc.get("serving", "colocated")
            budget = _role_core_budget(serving, rc.get("di_placement"),
                                       rc.get("cores_per_node") or 0)
            roles = [("decode" if serving == "disaggregated" else "colocated",
                      rc.get("dp"), rc.get("tp"))]
            if serving == "disaggregated":
                roles.append(("prefill", pf.get("dp"), pf.get("tp")))
            over = [(r, dp, tp) for r, dp, tp in roles
                    if dp and tp and dp * tp > budget]
            if not all(rc.get(k) for k in ("ask_type", "dp", "tp", "cores_per_node")):
                ok, why = False, " (no Gate A reconciliation: ask type + DP x TP)"
            elif serving == "disaggregated" and not (pf.get("dp") and pf.get("tp")):
                ok, why = False, " (Gate A: disaggregated plan is missing the prefill role)"
            elif any(not v or v < 1 for _, dp, tp in roles for v in (dp, tp)) \
                    or rc["cores_per_node"] < 1:
                ok, why = False, " (Gate A: dp, tp and cores_per_node must each be >= 1)"
            elif over:
                role, dp, tp = over[0]
                ok, why = False, (f" (SCOPE violation: {role} DP x TP = {dp * tp} > "
                                  f"{budget}-core budget)")
        all_run = all_run and ok
        print(f"  {'RUN    ' if ok else 'NOT RUN'}  {s}{why}")
    for b in st.get("blockers", []):
        print(f"  blocker@{b.get('stage') or '?'}: {b.get('error')}  [{b.get('command')}]")
    print("  => " + ("all stages carry primary evidence"
                     if all_run else
                     "MISSING evidence above -- do NOT issue a met/miss/infeasible verdict"))
    return 0


def cmd_status(args) -> int:
    st = load_state(args.run_id)
    print(f"run-id={st['run_id']}  state={state_path(args.run_id)}")
    for s in STAGES:
        rec = st["stages"].get(s)
        if not rec:
            print(f"  [ ] {s:12} pending")
            continue
        gone = missing_artifacts(rec.get("artifacts", []))
        flag = "!" if gone else "x"
        extra = ""
        if rec.get("phase"):
            extra = f" phase={rec['phase']}"
        rc = rec.get("reconciliation") or {}
        if rc:
            extra += (f" ask={rc.get('ask_type')} serving={rc.get('serving', 'colocated')}"
                      f" DPxTP={rc.get('dp')}x{rc.get('tp')}"
                      f" cores={rc.get('cores_used')}/{rc.get('cores_per_node')}")
            pf = rc.get("prefill") or {}
            if pf:
                extra += f" prefill_DPxTP={pf.get('dp')}x{pf.get('tp')}"
        print(f"  [{flag}] {s:12} {rec['status']}  artifacts={len(rec.get('artifacts', []))}"
              f"{extra}{' MISSING:' + str(gone) if gone else ''}")
        if rec.get("key_findings"):
            print(f"        {rec['key_findings']}")
    fes = st.get("feasibility", [])
    for f in _latest_per_metric(fes).values():
        v = "feasible" if f["feasible"] else ("resolved" if f.get("resolved") else "INFEASIBLE")
        print(f"  feasibility (current): {f['metric']} floor={f['floor']} sla={f['sla']} -> {v}")
    if len(fes) > len(_latest_per_metric(fes)):
        print(f"  ({len(fes)} feasibility records total; superseded entries kept as history)")
    cals = st.get("calibration", [])
    for c in _latest_per_metric(cals).values():
        vt = f" verdict={c['verdict']}" if c.get("verdict") else ""
        print(f"  calibration (current): {c['metric']} floor={c['floor']} actual={c['actual']} "
              f"({c['actual_over_floor']}x, {c.get('evidence', 'measured')}){vt}")
    if len(cals) > len(_latest_per_metric(cals)):
        print(f"  ({len(cals)} calibration records total; superseded entries kept as history)")
    for b in st.get("blockers", []):
        print(f"  blocker@{b.get('stage') or '?'}: {b.get('error')}")
    return 0


def cmd_selftest(args) -> int:
    """Exercise gate ordering, artifact + capture verification, and the blocking rules."""
    failures = []

    def expect(cond, label):
        print(("  PASS  " if cond else "  FAIL  ") + label)
        if not cond:
            failures.append(label)

    with tempfile.TemporaryDirectory() as tmp:
        os.environ["NEURON_PROJECT_ROOT"] = tmp
        rid = "selftest"
        art = Path(tmp) / "plan.json"
        art.write_text("{}\n")
        cap = Path(tmp) / "decode_systrace.parquet"        # looks like a capture
        cap.write_text("x\n")
        # a bench stdout parked under a dir called `profile/` -- the full path contains the
        # substring "profile", so a whole-path name match would launder it into a capture
        laundered = Path(tmp) / "profile" / "bench_stdout.txt"
        laundered.parent.mkdir(parents=True, exist_ok=True)
        laundered.write_text("Output token throughput: 1493 tok/s\n")
        # a FINALIZED inner-loop state file (what `complete kernel_optimize` now requires) plus a
        # not-yet-finalized one (status != done) that must be REJECTED.
        loop = Path(tmp) / "kernel_loop" / rid / "loop_state.json"
        loop.parent.mkdir(parents=True, exist_ok=True)
        loop.write_text(json.dumps({"run_id": rid, "status": "done", "base_cycles": 1000,
                                    "best_cycles": 900, "best_sha": "b" * 40,
                                    "iterations": [{"iter": 1, "accepted": True}]}))
        loop_open = Path(tmp) / "kernel_loop" / "unfinished" / "loop_state.json"
        loop_open.parent.mkdir(parents=True, exist_ok=True)
        loop_open.write_text(json.dumps({"run_id": "u", "status": "terminal", "base_cycles": 1000,
                                         "best_cycles": 1000, "iterations": []}))
        # a vendor manifest whose copied[] kernel target exists (what `complete kernel_optimize` now
        # also requires), plus the vendored kernel file it points at.
        kfile = Path(tmp) / "model" / "kernels" / "fused.py"
        kfile.parent.mkdir(parents=True, exist_ok=True); kfile.write_text("# vendored kernel\n")
        vman = Path(tmp) / "vendor_manifest.json"
        vman.write_text(json.dumps({"winner_sha": "b" * 40, "copied": [str(kfile)]}))

        A = argparse.Namespace

        def _win(**kw):
            """Winning optimize-stage win-gate args (device time improved); override per case."""
            base = dict(sub="config", baseline=1000.0, post=900.0, same_config=True,
                        changed_path_executed=True, equivalence_passed=False,
                        binding_op_moved=False)
            base.update(kw); return base
        expect(cmd_check(A(stage="plan", run_id=rid)) == 0,
               "first stage 'plan' is open with empty state")
        expect(cmd_check(A(stage="profile", run_id=rid)) == 1,
               "'profile' is closed before its predecessors")
        expect(cmd_complete(A(stage="plan", run_id=rid, artifacts=[], findings="",
                              swept=None)) == 1,
               "completing a stage with no artifacts is refused")
        expect(cmd_complete(A(stage="plan", run_id=rid, artifacts=[str(tmp) + "/nope.json"],
                              findings="", swept=None)) == 1,
               "completing with a nonexistent artifact is refused")
        expect(cmd_complete(A(stage="plan", run_id=rid, artifacts=[str(art)],
                              findings="TP=24", swept=None, ask_type="joint", dp=8, tp=8, cores_per_node=64)) == 0,
               "completing with a real artifact is recorded")
        expect(cmd_check(A(stage="entitlement", run_id=rid)) == 0,
               "'entitlement' opens once 'plan' is complete")
        expect(cmd_complete(A(stage="entitlement", run_id=rid, artifacts=[str(art)],
                              findings="ffn weight-HBM binds", swept=None)) == 0,
               "'entitlement' completes")
        expect(cmd_check(A(stage="smoke", run_id=rid)) == 1,
               "'smoke' still closed with no feasibility record")
        expect(cmd_feasibility(A(stage=None, run_id=rid, metric="ttft_ms", floor=464.6,
                                 sla=400, direction="max", resolved=False, note="",
                                 evidence="measured")) == 0,
               "an infeasible floor is recorded")
        expect(cmd_check(A(stage="smoke", run_id=rid)) == 1,
               "'smoke' is BLOCKED when the floor already misses the SLA")
        expect(cmd_feasibility(A(stage=None, run_id=rid, metric="ttft_ms", floor=323.1,
                                 sla=400, direction="max", resolved=True,
                                 note="FP8 qkv+mlp", evidence="measured")) == 0,
               "re-recording after a precision change is accepted")
        expect(cmd_check(A(stage="smoke", run_id=rid)) == 0,
               "'smoke' opens once the floor meets the SLA")
        expect(cmd_check(A(stage="profile", run_id=rid)) == 1,
               "'profile' stays closed until 'smoke' is complete")

        # smoke completion demands a ladder with a passing operating rung (SKILL Step 2a), and
        # the KV-cap search when the top rung failed kv_capped under a binding cap (Step 2b)
        failed = Path(tmp) / "ladder_failed.json"
        failed.write_text(json.dumps({"artifact_type": "ladder_smoke", "replan": 0, "cap": 0.3,
                                      "operating_rung": None, "kv_search_eligible": False}))
        capped = Path(tmp) / "ladder_capped.json"
        capped.write_text(json.dumps({"artifact_type": "ladder_smoke", "replan": 0, "cap": 0.3,
                                      "operating_rung": {"fallback_order": 2},
                                      "kv_search_eligible": True}))
        ladder_ok = Path(tmp) / "ladder_ok.json"
        ladder_ok.write_text(json.dumps({"artifact_type": "ladder_smoke", "replan": 0,
                                         "cap": 0.3, "operating_rung": {"fallback_order": 1},
                                         "kv_search_eligible": False}))
        search = Path(tmp) / "kv_headroom.json"
        search.write_text(json.dumps({"artifact_type": "kv_headroom_search", "status": "none",
                                      "c_star": None}))
        expect(cmd_complete(A(stage="smoke", run_id=rid, artifacts=[str(art)], findings="",
                              swept=None)) == 1,
               "'smoke' REJECTS artifacts with no ladder_smoke.json")
        expect(cmd_complete(A(stage="smoke", run_id=rid, artifacts=[str(failed)], findings="",
                              swept=None)) == 1,
               "'smoke' REJECTS a ladder where no rung passed")
        expect(cmd_complete(A(stage="smoke", run_id=rid, artifacts=[str(capped)], findings="",
                              swept=None)) == 1,
               "'smoke' REJECTS a kv_capped top rung with no KV-cap search")
        expect(cmd_complete(A(stage="smoke", run_id=rid, artifacts=[str(capped), str(search)],
                              findings="", swept=None)) == 0,
               "'smoke' accepts the operating rung once the KV-cap search found no c*")
        expect(cmd_check(A(stage="profile", run_id=rid)) == 0,
               "'profile' opens once the floor meets the SLA and 'smoke' passed")

        # profile completion now demands a real capture and a phase
        expect(cmd_complete(A(stage="profile", run_id=rid, artifacts=[str(art)],
                              findings="", swept=None, phase="decode")) == 1,
               "'profile' REJECTS a non-capture artifact (json/serve-log)")
        expect(cmd_complete(A(stage="profile", run_id=rid, artifacts=[str(laundered)],
                              findings="", swept=None, phase="decode")) == 1,
               "'profile' REJECTS a bench log parked under a dir named profile/ "
               "(name hints match the basename, not the path)")
        expect(cmd_complete(A(stage="profile", run_id=rid, artifacts=[str(cap)],
                              findings="", swept=None, phase=None)) == 1,
               "'profile' rejects a capture with no verified --phase")
        expect(cmd_complete(A(stage="profile", run_id=rid, artifacts=[str(cap)],
                              findings="", swept=None, phase="decode")) == 0,
               "'profile' accepts a capture artifact with a verified phase")

        cmd_complete(A(stage="analyze", run_id=rid, artifacts=[str(art)], findings="", swept=None))

        # --- model_optimize win-gate (config sub) ---
        expect(cmd_complete(A(stage="model_optimize", run_id=rid, artifacts=[str(cap)],
                              findings="", swept=None, **_win(sub="config"))) == 1,
               "'model_optimize' REJECTS a win with no --swept axes named")
        expect(cmd_complete(A(stage="model_optimize", run_id=rid, artifacts=[str(art)],
                              findings="", swept=["num_gpu_blocks_override"],
                              **_win(sub="config"))) == 1,
               "'model_optimize' REJECTS a win not backed by a device profile (capture)")
        expect(cmd_complete(A(stage="model_optimize", run_id=rid, artifacts=[str(cap)],
                              findings="", swept=["num_gpu_blocks_override"],
                              **_win(sub="config", post=1000.0))) == 1,
               "'model_optimize' REJECTS a no-win (device time not improved)")
        expect(cmd_complete(A(stage="model_optimize", run_id=rid, artifacts=[str(cap)],
                              findings="", swept=["num_gpu_blocks_override", "max_num_seqs"],
                              **_win(sub="config"))) == 0,
               "'model_optimize' accepts a config device-time WIN with --swept axes")

        # --- kernel_optimize win-gate (kernel sub) ---
        expect(cmd_check(A(stage="kernel_optimize", run_id=rid)) == 0,
               "'kernel_optimize' opens only after 'model_optimize' is a recorded win")
        expect(cmd_complete(A(stage="kernel_optimize", run_id=rid, artifacts=[str(art)],
                              findings="", swept=None, **_win(sub="kernel"))) == 1,
               "'kernel_optimize' REJECTS artifacts with no finalized inner-loop state")
        expect(cmd_complete(A(stage="kernel_optimize", run_id=rid, artifacts=[str(loop_open), str(vman), str(cap)],
                              findings="", swept=None, **_win(sub="kernel", equivalence_passed=True))) == 1,
               "'kernel_optimize' REJECTS a not-yet-finalized inner-loop state (status != done)")
        expect(cmd_complete(A(stage="kernel_optimize", run_id=rid, artifacts=[str(loop), str(cap)],
                              findings="", swept=None, **_win(sub="kernel", equivalence_passed=True))) == 1,
               "'kernel_optimize' REJECTS a loop win with no vendor manifest")
        expect(cmd_complete(A(stage="kernel_optimize", run_id=rid, artifacts=[str(loop), str(vman), str(cap)],
                              findings="", swept=None, **_win(sub="kernel", equivalence_passed=False))) == 1,
               "'kernel_optimize' REJECTS a code/kernel win without --equivalence-passed")
        expect(cmd_complete(A(stage="kernel_optimize", run_id=rid, artifacts=[str(loop), str(vman), str(cap)],
                              findings="", swept=None,
                              **_win(sub="kernel", equivalence_passed=True, binding_op_moved=False))) == 0,
               "'kernel_optimize' accepts loop+vendor+equivalence device-time WIN (binding_op_moved advisory)")
        expect(cmd_check(A(stage="report", run_id=rid)) == 1,
               "'report' is blocked without floor-vs-actual calibration")
        expect(cmd_calibrate(A(stage=None, run_id=rid, metric="ttft_ms", floor=323.1,
                               actual=610.0, artifacts=[str(art)], verdict=None,
                               evidence="measured")) == 0,
               "calibration is recorded")
        expect(cmd_check(A(stage="report", run_id=rid)) == 0,
               "'report' opens once calibration exists (no unfounded verdict)")

        # a stage whose artifact is deleted after the fact must re-close the gate
        cap.unlink()
        expect(cmd_check(A(stage="report", run_id=rid)) == 1,
               "a stage whose capture artifact vanished re-closes the gate")

        # --- second run: ceiling verdict at a large gap is refused; audit flags gaps ---
        rid2 = "selftest2"
        good = Path(tmp) / "plan2.json"; good.write_text("{}\n")
        cap2 = Path(tmp) / "decode2.parquet"; cap2.write_text("x\n")
        cmd_complete(A(stage="plan", run_id=rid2, artifacts=[str(good)], findings="",
                       swept=None, ask_type="joint", dp=8, tp=8, cores_per_node=64))
        cmd_complete(A(stage="entitlement", run_id=rid2, artifacts=[str(good)], findings="",
                       swept=None))
        cmd_feasibility(A(stage=None, run_id=rid2, metric="out_tok_s", floor=7643, sla=5000,
                          direction="min", resolved=False, note="", evidence="projected"))
        cmd_complete(A(stage="smoke", run_id=rid2, artifacts=[str(ladder_ok)], findings="",
                       swept=None))
        cmd_complete(A(stage="profile", run_id=rid2, artifacts=[str(cap2)], findings="",
                       swept=None, phase="decode"))
        cmd_complete(A(stage="analyze", run_id=rid2, artifacts=[str(good)], findings="",
                       swept=None))
        cmd_complete(A(stage="model_optimize", run_id=rid2, artifacts=[str(cap2)], findings="",
                       swept=["num_gpu_blocks_override"], **_win(sub="config")))
        cmd_complete(A(stage="kernel_optimize", run_id=rid2, artifacts=[str(loop), str(vman), str(cap2)],
                       findings="", swept=None, **_win(sub="kernel", equivalence_passed=True)))
        # decode achieved 1493 vs 7643 floor => gap ~5.1x; a 'ceiling' verdict is inadmissible
        expect(cmd_calibrate(A(stage=None, run_id=rid2, metric="out_tok_s", floor=7643,
                               actual=1493, artifacts=[str(cap2)], verdict="ceiling",
                               evidence="projected")) == 0,
               "a large-gap ceiling calibration is recorded (with a warning)")
        expect(cmd_check(A(stage="report", run_id=rid2)) == 1,
               "'report' REFUSES a 'ceiling' verdict at a large measured/floor gap (G1/K1)")
        # ...but the refusal must not be PERMANENT: re-calibrating the same metric honestly
        # supersedes the stale verdict, exactly as re-recording feasibility does. Iterating
        # the whole append-only history here would wedge the run forever.
        expect(cmd_calibrate(A(stage=None, run_id=rid2, metric="out_tok_s", floor=7643,
                               actual=6000, artifacts=[str(cap2)], verdict="not_yet",
                               evidence="measured")) == 0,
               "the same metric can be re-calibrated to an honest verdict")
        expect(cmd_check(A(stage="report", run_id=rid2)) == 0,
               "a SUPERSEDED ceiling verdict no longer blocks 'report' (latest-per-metric)")
        # a *different* metric still carrying a live bad verdict must still block
        expect(cmd_calibrate(A(stage=None, run_id=rid2, metric="ttft_ms", floor=300,
                               actual=1200, artifacts=[str(cap2)], verdict="infeasible",
                               evidence="measured")) == 0,
               "a second metric's large-gap infeasible verdict is recorded")
        expect(cmd_check(A(stage="report", run_id=rid2)) == 1,
               "a CURRENT bad verdict on another metric still blocks 'report'")
        expect(cmd_calibrate(A(stage=None, run_id=rid2, metric="ttft_ms", floor=300,
                               actual=330, artifacts=[str(cap2)], verdict="not_yet",
                               evidence="measured")) == 0,
               "the second metric is re-calibrated honestly")
        expect(cmd_check(A(stage="report", run_id=rid2)) == 0,
               "'report' opens once every metric's CURRENT verdict is admissible")
        # kernel_optimize's finalized-loop artifact is re-validated at the report gate, like profile's.
        loop.write_text("{}\n")   # exists but is no longer a finalized inner-loop state
        expect(cmd_check(A(stage="report", run_id=rid2)) == 1,
               "'report' re-closes when kernel_optimize's artifact is no longer a finalized inner-loop state")
        loop.write_text(json.dumps({"run_id": rid, "status": "done", "base_cycles": 1000,
                                    "best_cycles": 900, "iterations": [{"iter": 1}]}))
        expect(cmd_check(A(stage="report", run_id=rid2)) == 0,
               "'report' reopens once the finalized inner-loop state is restored")
        expect(cmd_audit(A(run_id=rid2)) == 0,
               "audit runs on partial state")

        # blocker requires command + error, and never opens a downstream stage
        expect(cmd_blocker(A(run_id=rid2, stage="profile", command="", error="",
                             log="", note="")) == 1,
               "a blocker with no command/error is refused")
        expect(cmd_blocker(A(run_id=rid2, stage="profile",
                             command="neuron-profile capture ...",
                             error="profiler HBM alloc failed", log="", note="")) == 0,
               "a verified blocker (command + on-device error) is recorded")

        # projected number may not carry a MET verdict
        rid3 = "selftest3"
        g3 = Path(tmp) / "p3.json"; g3.write_text("{}\n")
        c3 = Path(tmp) / "d3.parquet"; c3.write_text("x\n")
        cmd_complete(A(stage="plan", run_id=rid3, artifacts=[str(g3)], findings="", swept=None,
                       ask_type="joint", dp=8, tp=8, cores_per_node=64))
        cmd_complete(A(stage="entitlement", run_id=rid3, artifacts=[str(g3)], findings="",
                       swept=None))
        cmd_feasibility(A(stage=None, run_id=rid3, metric="out_tok_s", floor=7000, sla=5000,
                          direction="min", resolved=False, note="", evidence="measured"))
        cmd_complete(A(stage="smoke", run_id=rid3, artifacts=[str(ladder_ok)], findings="",
                       swept=None))
        cmd_complete(A(stage="profile", run_id=rid3, artifacts=[str(c3)], findings="",
                       swept=None, phase="decode"))
        cmd_complete(A(stage="analyze", run_id=rid3, artifacts=[str(g3)], findings="",
                       swept=None))
        cmd_complete(A(stage="model_optimize", run_id=rid3, artifacts=[str(c3)], findings="",
                       swept=["max_num_seqs"], **_win(sub="config")))
        cmd_complete(A(stage="kernel_optimize", run_id=rid3, artifacts=[str(loop), str(vman), str(c3)],
                       findings="", swept=None, **_win(sub="kernel", equivalence_passed=True)))
        cmd_calibrate(A(stage=None, run_id=rid3, metric="out_tok_s", floor=5000, actual=5600,
                        artifacts=[str(c3)], verdict="met", evidence="projected"))
        expect(cmd_check(A(stage="report", run_id=rid3)) == 1,
               "'report' refuses a MET verdict resting on a GENERIC PROJECTED aggregate (E5)")
        # ...but a DP-style projection (per-replica MEASURED x N independent colocated DP
        # replicas) IS admissible for MET -- DP replicas are independent processes (E5 exception).
        cmd_calibrate(A(stage=None, run_id=rid3, metric="out_tok_s", floor=5000, actual=5600,
                        artifacts=[str(c3)], verdict="met", evidence="dp_projected"))
        expect(cmd_check(A(stage="report", run_id=rid3)) == 0,
               "'report' ACCEPTS a MET verdict on a dp_projected aggregate (E5 DP exception)")

        # --- stopcheck: the ONLY campaign-done gate (per-leg measured verdict + no binding blocker) ---
        rid4 = "selftest4"
        g4 = Path(tmp) / "p4.json"; g4.write_text("{}\n")
        c4 = Path(tmp) / "d4.parquet"; c4.write_text("x\n")
        cmd_complete(A(stage="plan", run_id=rid4, artifacts=[str(g4)], findings="",
                       swept=None, ask_type="joint", dp=8, tp=8, cores_per_node=64))
        cmd_complete(A(stage="entitlement", run_id=rid4, artifacts=[str(g4)], findings="",
                       swept=None))
        cmd_feasibility(A(stage=None, run_id=rid4, metric="out_tok_s", floor=7000, sla=5000,
                          direction="min", resolved=False, note="", evidence="measured"))
        cmd_complete(A(stage="smoke", run_id=rid4, artifacts=[str(ladder_ok)], findings="",
                       swept=None))
        cmd_complete(A(stage="profile", run_id=rid4, artifacts=[str(c4)], findings="",
                       swept=None, phase="decode"))
        cmd_complete(A(stage="analyze", run_id=rid4, artifacts=[str(g4)], findings="", swept=None))
        cmd_complete(A(stage="model_optimize", run_id=rid4, artifacts=[str(c4)], findings="",
                       swept=["max_num_seqs"], **_win(sub="config")))
        cmd_complete(A(stage="kernel_optimize", run_id=rid4, artifacts=[str(loop), str(vman), str(c4)],
                       findings="", swept=None, **_win(sub="kernel", equivalence_passed=True)))
        cmd_complete(A(stage="report", run_id=rid4, artifacts=[str(g4)], findings="", swept=None))

        def _cal(**kw):
            base = dict(stage=None, run_id=rid4, metric="out_tok_s", floor=1000.0, actual=1000.0,
                        artifacts=[str(c4)], verdict=None, evidence="measured", leg=None,
                        untried=None)
            base.update(kw); return A(**base)

        def _sc(**kw):
            base = dict(run_id=rid4, legs=["latency", "throughput"]); base.update(kw)
            return A(**base)

        def _blk(**kw):
            base = dict(run_id=rid4, stage="", command="", error="", log="", note="",
                        workaround="", binding=False, resolve=None, escalate=None,
                        artifacts=[], reason="")
            base.update(kw); return A(**base)

        expect(cmd_stopcheck(_sc()) == 1, "stopcheck FAILS when legs have no calibration")
        cmd_calibrate(_cal(metric="out_tok_s", floor=1000, actual=1000, verdict="met",
                           evidence="measured", leg="throughput"))
        expect(cmd_stopcheck(_sc()) == 1, "stopcheck FAILS while one leg is still uncertified")
        cmd_calibrate(_cal(metric="ttft_ms", floor=300, actual=330, verdict="not_yet",
                           evidence="measured", leg="latency"))
        expect(cmd_stopcheck(_sc()) == 1, "stopcheck FAILS on a 'not_yet' leg (NON-TERMINAL)")
        cmd_calibrate(_cal(metric="ttft_ms", floor=300, actual=310, verdict="met",
                           evidence="projected", leg="latency"))
        expect(cmd_stopcheck(_sc()) == 1, "stopcheck FAILS on a PROJECTED leg verdict (E5)")
        cmd_calibrate(_cal(metric="ttft_ms", floor=300, actual=310, verdict="met",
                           evidence="dp_projected", leg="latency"))
        expect(cmd_stopcheck(_sc()) == 0,
               "stopcheck PASSES a dp_projected MET leg (E5 DP exception: per-replica MEASURED x N)")
        cmd_calibrate(_cal(metric="ttft_ms", floor=300, actual=900, verdict="exhausted_miss",
                           evidence="measured", leg="latency", untried=[]))
        expect(cmd_stopcheck(_sc()) == 1, "stopcheck FAILS on 'exhausted_miss' at a >2x gap (G1)")
        cmd_calibrate(_cal(metric="ttft_ms", floor=300, actual=320, verdict="exhausted_miss",
                           evidence="measured", leg="latency", untried=["fp8 weights"]))
        expect(cmd_stopcheck(_sc()) == 1, "stopcheck FAILS on 'exhausted_miss' with untried layers")
        cmd_calibrate(_cal(metric="ttft_ms", floor=300, actual=320, verdict="exhausted_miss",
                           evidence="measured", leg="latency", untried=[]))
        expect(cmd_stopcheck(_sc()) == 0,
               "stopcheck PASSES when both legs terminal (met / small-gap exhausted_miss)")
        cmd_blocker(_blk(stage="profile", command="vllm serve ...", error="teardown hang",
                         workaround="decode-only + SIGKILL", binding=True))
        expect(cmd_stopcheck(_sc()) == 1, "an OPEN binding blocker FAILS stopcheck")
        expect(cmd_blocker(_blk(resolve="b1")) == 1,
               "resolving a blocker with NO retry artifact is refused")
        retry = Path(tmp) / "retry_evidence.parquet"; retry.write_text("x\n")
        expect(cmd_blocker(_blk(resolve="b1", artifacts=[str(retry)])) == 0,
               "resolving a binding blocker WITH retry evidence is accepted")
        expect(cmd_stopcheck(_sc()) == 0, "stopcheck PASSES once the binding blocker is resolved")
        cmd_blocker(_blk(stage="profile", command="c", error="e", workaround="w", binding=True))
        expect(cmd_stopcheck(_sc()) == 1, "a second OPEN binding blocker re-fails stopcheck")
        expect(cmd_blocker(_blk(escalate="b2", reason="handed to stakeholder")) == 0,
               "escalating a binding blocker with a reason is accepted")
        expect(cmd_stopcheck(_sc()) == 0, "stopcheck PASSES once the binding blocker is escalated")

        # --- the cwd==NEURON_PROJECT_ROOT convention is enforced at the CLI boundary ---
        _prev_cwd = os.getcwd()
        try:
            os.chdir(tmp)
            os.environ["NEURON_PROJECT_ROOT"] = os.getcwd()          # exported == cwd
            match_ok = True
            try:
                _enforce_cwd_root()
            except SystemExit:
                match_ok = False
            expect(match_ok, "NEURON_PROJECT_ROOT == cwd passes the convention check")
            os.environ["NEURON_PROJECT_ROOT"] = str(Path(tmp) / "sub" / "dir")   # a subdir
            refused = False
            try:
                _enforce_cwd_root()
            except SystemExit:
                refused = True
            expect(refused, "NEURON_PROJECT_ROOT pinned to a subdir (!= cwd) is REFUSED")
        finally:
            os.chdir(_prev_cwd)
            os.environ["NEURON_PROJECT_ROOT"] = tmp                   # restore for cleanup

        # --- Gate A accepts every serving mode the parallelism planner emits ---
        def plan(rid, **kw):
            g = Path(tmp) / f"{rid}.json"
            g.write_text("{}\n")
            return cmd_complete(A(stage="plan", run_id=rid, artifacts=[str(g)], findings="",
                                  swept=None, ask_type="joint", cores_per_node=64, **kw))

        expect(plan("di1", serving="disaggregated", di_placement="single_node",
                    dp=2, tp=16, prefill_dp=1, prefill_tp=32) == 0,
               "'plan' ACCEPTS single_node DI with both roles inside half the node")
        expect(plan("di2", serving="disaggregated", di_placement="single_node",
                    dp=2, tp=32, prefill_dp=1, prefill_tp=32) != 0,
               "'plan' REFUSES a DI role that exceeds its half-node budget")
        expect(plan("di3", serving="disaggregated", di_placement="separate_nodes",
                    dp=2, tp=32, prefill_dp=4, prefill_tp=16) == 0,
               "'plan' ACCEPTS separate_nodes DI with a whole node per role")
        expect(plan("di4", serving="disaggregated", di_placement="single_node",
                    dp=2, tp=16) != 0,
               "'plan' REFUSES a DI plan with no prefill role")
        expect(plan("di5", dp=8, tp=8, prefill_dp=1, prefill_tp=8) != 0,
               "'plan' REFUSES a prefill role on a colocated plan")
        expect(plan("di6", dp=8, tp=16) != 0,
               "'plan' still REFUSES a colocated recipe larger than the node")
        rec = load_state("di1")["stages"]["plan"]["reconciliation"]
        expect(rec["serving"] == "disaggregated" and rec["kv_role"] == "kv_consumer"
               and rec["prefill"]["kv_role"] == "kv_producer" and rec["role_core_budget"] == 32,
               "the DI reconciliation records both roles and the per-role budget")
        st_di = load_state("di1")
        st_di["stages"]["plan"]["reconciliation"]["prefill"]["tp"] = 64   # hand-edited
        save_state("di1", st_di)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cmd_audit(A(stage=None, run_id="di1"))
        expect("SCOPE violation: prefill" in out.getvalue(),
               "'audit' catches a hand-edited DI prefill role over its budget")

    print(f"\nselftest: {'ALL PASSED' if not failures else str(len(failures)) + ' FAILED'}")
    return 0 if not failures else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", default="default",
                    help="run identifier grouping one optimization run; state lands in "
                         "<project root>/agent_artifacts/autobridge/<run-id>/. CLI-only: it labels "
                         "the run, and a label carried in an exported variable is invisible in the "
                         "transcript that cites its artifacts.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check", help="may this stage start? non-zero = NO.")
    c.add_argument("stage", choices=STAGES)
    c.set_defaults(func=cmd_check)

    c = sub.add_parser("complete", help="record a stage as complete (artifacts must exist).")
    c.add_argument("stage", choices=STAGES)
    c.add_argument("--artifacts", nargs="*", default=[],
                   help="paths to the primary evidence this stage produced.")
    c.add_argument("--findings", default="", help="one-line key finding.")
    c.add_argument("--swept", nargs="*", default=None,
                   help="for the model_optimize stage: which axes were swept.")
    c.add_argument("--phase", choices=("prefill", "decode"), default=None,
                   help="for the profile stage: the VERIFIED phase of the capture (KERNEL F1).")
    c.add_argument("--ask-type", choices=("latency", "throughput", "joint"), default=None,
                   help="for the plan stage (Gate A): which of the three asks this is.")
    c.add_argument("--dp", type=int, default=None,
                   help="for the plan stage (Gate A): reconciled DP replica count.")
    c.add_argument("--tp", type=int, default=None,
                   help="for the plan stage (Gate A): reconciled TP degree.")
    c.add_argument("--cores-per-node", type=int, default=None,
                   help="for the plan stage (Gate A): logical cores on ONE node "
                        "(trn2.48xlarge = 64 at LNC2). Each server role's DP x TP must fit "
                        "the budget its placement gives it.")
    c.add_argument("--serving", choices=("colocated", "disaggregated"), default="colocated",
                   help="for the plan stage (Gate A): the planner's serving mode. Colocated "
                        "serves both phases in one replica set; disaggregated splits them "
                        "into a prefill and a decode server.")
    c.add_argument("--di-placement", choices=("single_node", "separate_nodes"),
                   default="single_node",
                   help="for a disaggregated plan: single_node splits one node between the "
                        "two roles, separate_nodes gives each role a whole node.")
    c.add_argument("--prefill-dp", type=int, default=None,
                   help="for a disaggregated plan: the prefill server's DP (--dp/--tp then "
                        "describe the decode server).")
    c.add_argument("--prefill-tp", type=int, default=None,
                   help="for a disaggregated plan: the prefill server's TP.")
    # Optimize-stage WIN-gate (model_optimize / kernel_optimize). Device-metric improvement; the
    # verdict is COMPUTED from these, never asserted. --artifacts must cite the pre/post profiles.
    c.add_argument("--sub", choices=("config", "framework_model_code", "kernel"), default=None,
                   help="optimize-stage win: which lever produced the win.")
    c.add_argument("--baseline", type=float, default=None,
                   help="optimize-stage win: pre-change binding-leg DEVICE TIME (ns).")
    c.add_argument("--post", type=float, default=None,
                   help="optimize-stage win: post-change binding-leg DEVICE TIME (ns).")
    c.add_argument("--same-config", action="store_true",
                   help="optimize-stage win: config held fixed baseline vs post (required for code/kernel).")
    c.add_argument("--changed-path-executed", action="store_true",
                   help="optimize-stage win: the changed path/kernel executed in the post profile.")
    c.add_argument("--equivalence-passed", action="store_true",
                   help="optimize-stage win: numeric equivalence passed (required for code/kernel).")
    c.add_argument("--binding-op-moved", action="store_true",
                   help="optimize-stage win: ADVISORY -- whether the binding op ranking shifted.")
    c.set_defaults(func=cmd_complete)

    c = sub.add_parser("feasibility",
                       help="record an entitlement floor vs the SLA; blocks profiling if it misses.")
    c.add_argument("--metric", required=True)
    c.add_argument("--floor", type=float, required=True)
    c.add_argument("--sla", type=float, required=True)
    c.add_argument("--direction", choices=("max", "min"), required=True,
                   help="max = SLA is a ceiling (TTFT ms); min = SLA is a floor (tok/s).")
    c.add_argument("--resolved", action="store_true",
                   help="set when re-recording after changing config/precision.")
    c.add_argument("--evidence", choices=("measured", "projected", "dp_projected"),
                   default="measured",
                   help="'projected' = generic extrapolation (may motivate, not certify, E5); "
                        "'dp_projected' = per-replica MEASURED x N independent colocated DP "
                        "replicas (admissible for MET, E5 DP exception).")
    c.add_argument("--note", default="")
    c.set_defaults(func=cmd_feasibility)

    c = sub.add_parser("calibrate", help="record measured vs analytic floor (required before report).")
    c.add_argument("--metric", required=True)
    c.add_argument("--floor", type=float, required=True)
    c.add_argument("--actual", type=float, required=True)
    c.add_argument("--verdict", choices=("met", "not_yet", "ceiling", "infeasible",
                                         "exhausted_miss"),
                   default=None,
                   help="the verdict this calibration supports. 'ceiling'/'infeasible'/"
                        "'exhausted_miss' is refused at report/stopcheck when the gap is large "
                        "(G1/K1); 'met' is refused on a GENERIC projected aggregate but ALLOWED "
                        "on 'dp_projected' (E5); 'not_yet' is NON-TERMINAL (keep working).")
    c.add_argument("--evidence", choices=("measured", "projected", "dp_projected"),
                   default="measured",
                   help="'measured' = one concurrent run at the claimed config; 'projected' = "
                        "generic extrapolation (cannot certify MET, E5); 'dp_projected' = "
                        "per-replica MEASURED x N independent colocated DP replicas "
                        "(MET-admissible, E5 DP exception).")
    c.add_argument("--leg", choices=("latency", "throughput"), default=None,
                   help="which SLA leg this calibration certifies. REQUIRED for stopcheck: an "
                        "untagged calibration cannot certify a leg, so a skipped leg cannot hide.")
    c.add_argument("--untried", nargs="*", default=None,
                   help="named in-scope layers not yet driven to a verdict (config/precision/"
                        "kernel/measurement). A non-empty list forbids stopping on this leg.")
    c.add_argument("--artifacts", nargs="*", default=[])
    c.set_defaults(func=cmd_calibrate)

    c = sub.add_parser("blocker",
                       help="record / resolve / escalate a VERIFIED capture/tooling blocker.")
    c.add_argument("--stage", default="", help="which stage was blocked.")
    c.add_argument("--command", default="", help="the exact command that failed.")
    c.add_argument("--error", default="", help="the on-device / tool error observed.")
    c.add_argument("--log", default="", help="path to a log excerpt (must exist if given).")
    c.add_argument("--note", default="")
    c.add_argument("--workaround", default="",
                   help="the named unblock lever. Naming it does NOT close the blocker -- "
                        "it must be ATTEMPTED (--resolve) or ESCALATED before stopcheck passes.")
    c.add_argument("--binding", action="store_true",
                   help="this blocker gates a BINDING metric; stopcheck REFUSES campaign-done "
                        "while it is open.")
    c.add_argument("--resolve", default=None,
                   help="blocker id to close as RESOLVED (requires --artifact: retry evidence).")
    c.add_argument("--escalate", default=None,
                   help="blocker id to close as ESCALATED (requires --reason).")
    c.add_argument("--artifact", "--artifacts", dest="artifacts", nargs="*", default=[],
                   help="retry-evidence path(s) proving the workaround was attempted (--resolve).")
    c.add_argument("--reason", default="", help="stakeholder hand-off reason (--escalate).")
    c.set_defaults(func=cmd_blocker)

    c = sub.add_parser("stopcheck",
                       help="the ONLY gate that may declare a campaign DONE (per-leg measured "
                            "verdict + no open binding blocker). Non-zero = NOT done.")
    c.add_argument("--legs", nargs="*", default=None,
                   help="legs that must each be certified (default: latency throughput).")
    c.set_defaults(func=cmd_stopcheck)

    c = sub.add_parser("audit",
                       help="coverage audit on partial state: which stages carry real evidence.")
    c.set_defaults(func=cmd_audit)

    c = sub.add_parser("status", help="print the run's stage table.")
    c.set_defaults(func=cmd_status)

    c = sub.add_parser("selftest", help="verify the gate logic (temp dir only).")
    c.set_defaults(func=cmd_selftest)

    args = ap.parse_args(argv)
    if args.cmd != "selftest":   # selftest drives project_root() through its own temp dir
        _enforce_cwd_root()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
