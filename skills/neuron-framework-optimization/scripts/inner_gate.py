#!/usr/bin/env python3.12
"""Inner gate for the kernel-optimization loop (the answer-blind k=1 beam loop).

This is the loop-level analogue of the AutoBridge stage gate (`gate.py`). It holds the
loop's control state in a file and enforces the workflow that pi's `optimize.mjs` owns in
code — but WITHOUT executing anything. Like `gate.py`, it is PASSIVE and AGENT-INVOKED: the
orchestrator agent does the work (runs measure.py, dispatches the specialist/writer
subagents, runs the scaffold), and calls this gate at each transition to (a) get a go/no-go
and (b) persist state. The gate refuses illegal transitions; it never spawns a subagent and
never runs a measurement.

Why this exists (see PIDEV_REMOVAL_DUE_DILIGENCE.md §5.1): in the agent-driven Kiro path the
loop's sequencing, stall count, best-so-far, and termination lived only in the agent's
working memory, so they were not deterministic, not resumable after a context compaction, and
not auditable. This gate moves that bookkeeping into `loop_state.json` + refusal logic,
faithfully encoding `optimize.mjs`'s contract:

  * termination is ONLY stall (MAX_STALL consecutive non-improving iters) or N_ITERS;
  * accept iff a candidate is numerically correct AND cycles < best*(1-ACCEPT_MARGIN),
    CONFIRMED by a second re-measure that also clears the bar (the ~1-1.5% noise guard);
  * a candidate whose src diff is a no-op (reverted/unchanged) is not admissible;
  * best_cycles/best_sha chain across accepted iterations; finalize resets to the winner.

The loop's per-phase workflow (one iteration):
    check iterate -> record-analyze -> check implement -> record-candidates
                  -> record-remeasure -> verdict -> [confirm] -> (accept|stall)
Terminal -> finalize.

Usage
-----
    S=<kiro>/inner_gate.py ; RID=<model>-<ctx>-kern

    # once, after the baseline measure:
    python3.12 $S --run-id $RID baseline --base-cycles 74764049 --base-sha <sha> \
        --node '<pytest node>' --target trn2 --n-iters 5 --accept-margin 0.02
    # --max-stall defaults to --n-iters (iterations drive the stall cap); pass it only to cap
    # stalls BELOW the iteration budget.

    # each iteration:
    python3.12 $S --run-id $RID check iterate            # non-zero => STOP (do not iterate)
    #   ...agent runs the analyses, SAVES each one's findings to a file...
    #   record-analyze requires on-disk findings for every analysis (you cannot record one you did
    #   not run); --applicable-from cross-checks coverage vs analyze_local's dispatch_specialists.
    python3.12 $S --run-id $RID record-analyze --recs 4 \
        --applicable-from agent_artifacts/.../analyze_local.json \
        --specialist-findings '[{"specialist":"cost","findings_path":".../cost.md"},
                                {"specialist":"compute","findings_path":".../compute.md"}]'
    python3.12 $S --run-id $RID check implement
    #   ...agent creates worktrees + dispatches writers...
    python3.12 $S --run-id $RID record-candidates --candidates '[{"id":"a","sha":"<sha>","worktree":"..."}]'
    #   ...agent authoritatively re-measures each committed candidate (measure.py)...
    python3.12 $S --run-id $RID record-remeasure --candidates '[{"id":"a","cycles":73000000,"passed":true,"noop":false}]'
    python3.12 $S --run-id $RID verdict                  # -> ACCEPT_PENDING_CONFIRM | STALL
    #   if ACCEPT_PENDING_CONFIRM: agent re-measures the named candidate once more, then:
    python3.12 $S --run-id $RID confirm --candidate a --cycles 73010000 --passed true

    # at terminal (check iterate said STOP):
    python3.12 $S --run-id $RID finalize                 # -> winner sha + result; agent then
    #   runs kernel_loop_scaffold.py finalize --winner-sha <that sha>

    python3.12 $S --run-id $RID audit   # coverage: was baseline run, iters, accepts, stalls, stop
    python3.12 $S --run-id $RID status  # the loop state table
    python3.12 $S selftest              # no device; exercises accept/stall/termination/confirm/order

State: <project root>/agent_artifacts/kernel_loop/<run-id>/loop_state.json
       ($NEURON_PROJECT_ROOT, which MUST equal the cwd -- enforced; unset defaults to it). It composes with the outer gate: this file is the
       artifact the agent cites to `gate.py complete implement --artifacts <loop_state.json>`.
Exit codes: 0 = proceed / recorded / ACCEPT, 3 = STOP or STALL (a valid, non-error outcome),
            1 = gate CLOSED (illegal transition — fix the workflow), 2 = usage error.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

# The per-iteration phase order. `iterate` opens an iteration; `finalize` is terminal.
PHASES = ("iterate", "analyze", "implement", "remeasure", "verdict", "confirm", "finalize")

STATE_SUBDIR = Path("agent_artifacts") / "kernel_loop"

# Stall reasons (mirror optimize.mjs): why an iteration did not accept.
STALL_REASONS = ("no_recommendations", "no_correct_candidate", "below_margin",
                 "no_improvement", "confirm_failed", "worktree_or_impl_failed")


def project_root() -> Path:
    """The project directory: ALWAYS the harness cwd (see _enforce_cwd_root)."""
    root = os.environ.get("NEURON_PROJECT_ROOT")
    return Path(os.path.expanduser(root)) if root else Path.cwd()


def _enforce_cwd_root() -> None:
    """Refuse to run when $NEURON_PROJECT_ROOT is set to anything other than the cwd.

    Same convention as the outer gate.py: the project root is a SHARED input handed to every
    sub-agent, so pinning it to a subdirectory under the cwd scatters agent_artifacts off the
    one campaign trail the orchestrator audits. Unset (defaults to cwd) or exported-equal-to-cwd
    are the only accepted states; called from main() for every subcommand except selftest.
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
            f"  Fix: `unset NEURON_PROJECT_ROOT` (it defaults to the cwd), or `cd {rp}` first.",
            file=sys.stderr,
        )
        raise SystemExit(2)


def state_path(run_id: str) -> Path:
    return project_root() / STATE_SUBDIR / run_id / "loop_state.json"


def load_state(run_id: str) -> dict | None:
    p = state_path(run_id)
    if not p.exists():
        return None
    with open(p) as f:
        return json.load(f)


def save_state(run_id: str, st: dict) -> None:
    p = state_path(run_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(st, f, indent=2, sort_keys=True)
        f.write("\n")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _fail(msg: str) -> int:
    print(f"INNER GATE CLOSED: {msg}", file=sys.stderr)
    return 1


def _need_state(run_id: str) -> dict | None:
    st = load_state(run_id)
    if st is None:
        print(f"INNER GATE CLOSED: no loop_state for run-id {run_id!r}; run `baseline` first.",
              file=sys.stderr)
    return st


def _threshold(st: dict) -> float:
    return st["best_cycles"] * (1.0 - st["config"]["accept_margin"])


def _cur(st: dict) -> dict | None:
    """The open (not-yet-closed) iteration record, or None."""
    its = st.get("iterations", [])
    if its and not its[-1].get("closed"):
        return its[-1]
    return None


# ---------------------------------------------------------------------------
def cmd_baseline(a) -> int:
    if load_state(a.run_id) is not None and not a.force:
        return _fail(f"loop_state for {a.run_id!r} already exists; use --force to reinitialize.")
    if not a.base_cycles or not a.base_sha:
        return _fail("baseline requires --base-cycles and --base-sha (from the passing measure.py run).")
    # Config file (JSON): the AutoBridge `kernel_loop_job` contract is the single declarative
    # surface (PIDEV_REMOVAL_DISCREPANCIES Item 3, route (b) — the three NAKOS blocks
    # collect/analyze/optimize are folded into the job-spec). The inner gate consumes the
    # `optimize` block (loop knobs); analyze_local.py consumes `collect`/`analyze` via --job.
    # Precedence: the job's `optimize` block overrides the CLI defaults for the keys it names;
    # a FLAT job-spec (knobs at top level, no `optimize` block) is accepted as a fallback so
    # older job files keep working.
    if getattr(a, "config", None):
        cfgp = Path(os.path.expanduser(a.config))
        if not cfgp.exists():
            return _fail(f"--config file not found: {cfgp}")
        try:
            doc = json.loads(cfgp.read_text())
        except Exception as e:
            return _fail(f"--config {cfgp}: not valid JSON ({e}). Use a .json job-spec / optimize-block file.")
        root = doc.get("nakos_config", doc)          # allow an outer {nakos_config: {...}} wrapper
        opt = root.get("optimize") or {}
        _MAP = {"n_iters": "n_iters", "max_stall": "max_stall",
                "accept_margin": "accept_margin", "k_local": "k_local"}
        for k, dest in _MAP.items():
            if k in opt:                              # 1) the folded `optimize` block wins
                setattr(a, dest, opt[k])
            elif k in root:                           # 2) flat top-level job-spec fallback
                setattr(a, dest, root[k])
    # Iterations drive the stall cap: if --max-stall was not given (and the config did not name
    # it), default it to --n-iters so the loop runs its full iteration budget rather than being
    # cut short by a smaller stall cap. An explicit --max-stall (CLI or job) still wins.
    if getattr(a, "max_stall", None) is None:
        a.max_stall = a.n_iters
    st = {
        "run_id": a.run_id,
        "node": a.node or "",
        "target": a.target or "trn2",
        "config": {
            "n_iters": a.n_iters, "max_stall": a.max_stall,
            "accept_margin": a.accept_margin, "k_local": a.k_local,
        },
        "base_cycles": a.base_cycles, "base_sha": a.base_sha,
        "best_cycles": a.base_cycles, "best_sha": a.base_sha,
        "iter": 0, "stall": 0, "status": "open",
        "stop_reason": None,
        "iterations": [],
        "created": _now(), "updated": _now(),
    }
    save_state(a.run_id, st)
    thr = _threshold(st)
    print(f"RECORDED baseline: {a.base_cycles} cycles @ {a.base_sha[:12]}  "
          f"(accept < {thr:.0f} = base*(1-{a.accept_margin}))")
    print(f"  config: n_iters={a.n_iters} max_stall={a.max_stall} margin={a.accept_margin} k_local={a.k_local}")
    print(f"  Next: inner_gate.py --run-id {a.run_id} check iterate")
    return 0


def cmd_check(a) -> int:
    if a.phase not in PHASES:
        print(f"unknown phase {a.phase!r}; expected one of {PHASES}", file=sys.stderr)
        return 2
    st = _need_state(a.run_id)
    if st is None:
        return 1

    if a.phase == "iterate":
        if st["status"] == "done":
            return _fail("loop is already finalized (status=done). Nothing more to iterate.")
        cur = _cur(st)
        if cur is not None:
            return _fail(f"iteration {cur['iter']} is still open (phase reached: {cur.get('phase')}). "
                         f"Close it (verdict/confirm) before starting a new one.")
        # termination check — THE loop-control gate (mirrors optimize.mjs stall/N_ITERS)
        if st["stall"] >= st["config"]["max_stall"]:
            st["status"], st["stop_reason"] = "terminal", f"max_stall({st['config']['max_stall']})"
            save_state(a.run_id, st)
            print(f"STOP: max_stall reached ({st['stall']}/{st['config']['max_stall']}). "
                  f"Do NOT iterate; run `finalize`.")
            return 3
        if st["iter"] >= st["config"]["n_iters"]:
            st["status"], st["stop_reason"] = "terminal", f"n_iters({st['config']['n_iters']})"
            save_state(a.run_id, st)
            print(f"STOP: n_iters reached ({st['iter']}/{st['config']['n_iters']}). "
                  f"Do NOT iterate; run `finalize`.")
            return 3
        # open the next iteration
        st["iter"] += 1
        st["iterations"].append({
            "iter": st["iter"], "phase": "iterate", "closed": False,
            "best_cycles_at_start": st["best_cycles"], "best_sha_at_start": st["best_sha"],
            "accept_threshold": round(_threshold(st), 1),
            "opened": _now(),
        })
        save_state(a.run_id, st)
        print(f"ITERATE: opened iteration {st['iter']}/{st['config']['n_iters']} "
              f"(stall {st['stall']}/{st['config']['max_stall']}; best={st['best_cycles']} "
              f"@ {st['best_sha'][:12]}; accept < {_threshold(st):.0f}).")
        print(f"  Next: dispatch analysis specialists, then record-analyze.")
        return 0

    # finalize is terminal: it needs status terminal/done and NO open iteration.
    if a.phase == "finalize":
        if st["status"] not in ("terminal", "done"):
            return _fail("cannot 'finalize': loop is not at a terminal condition "
                         "(check iterate must have returned STOP first).")
        if _cur(st) is not None:
            return _fail("cannot 'finalize': an iteration is still open — close it "
                         "(verdict/confirm) first.")
        print("OK: 'finalize' may proceed.")
        return 0

    # non-iterate phases require an open iteration with the right predecessor recorded
    cur = _cur(st)
    if cur is None:
        return _fail(f"cannot '{a.phase}': no open iteration. Run `check iterate` first.")
    if a.phase == "implement" and "analyze" not in cur:
        return _fail("cannot 'implement': analyze not recorded this iteration (record-analyze first).")
    if a.phase == "verdict" and "remeasure" not in cur:
        return _fail("cannot 'verdict': re-measure not recorded this iteration (record-remeasure first).")
    print(f"OK: '{a.phase}' may proceed for iteration {cur['iter']}.")
    return 0


def cmd_record_analyze(a) -> int:
    st = _need_state(a.run_id)
    if st is None:
        return 1
    cur = _cur(st)
    if cur is None:
        return _fail("record-analyze: no open iteration (run check iterate).")

    # 0 recommendations is an explicit auto-stall (mirrors optimize.mjs no_recommendations) and is
    # the ONLY way to record analyze without on-disk specialist findings.
    if a.recs is not None and a.recs <= 0:
        cur["analyze"] = {"specialists": [], "findings": [], "recommendations": 0}
        cur["phase"] = "analyze"
        _close_iter(st, cur, accepted=False, reason="no_recommendations")
        save_state(a.run_id, st)
        print(f"RECORDED analyze: 0 recommendations -> STALL (no_recommendations). "
              f"stall={st['stall']}/{st['config']['max_stall']}.")
        return 3

    # ENFORCEMENT (mirrors gate.py's 'cited artifact must exist on disk'): a non-stall analyze MUST
    # cite an EXISTING findings file for every specialist that ran. This makes bypassing the
    # specialist dispatch impossible to record -- you cannot name a specialist whose output file is
    # not on disk, so you cannot record an analysis you did not actually run. `--specialists` alone
    # is display-only and NOT sufficient.
    if not (a.specialist_findings or "").strip():
        return _fail(
            "record-analyze requires --specialist-findings for a non-stall analyze:\n"
            "  --specialist-findings '[{\"specialist\":\"<name>\",\"findings_path\":\"<file>\"}, ...]'\n"
            "Each analysis you ran must cite an EXISTING findings file (save its output to disk,\n"
            "then cite it). You cannot record an analysis you did not run.\n"
            "Use --recs 0 to record an explicit no-recommendations stall instead.")
    try:
        findings = json.loads(a.specialist_findings)
    except Exception as e:
        return _fail(f"--specialist-findings is not valid JSON: {e}")
    if not isinstance(findings, list) or not findings:
        return _fail("--specialist-findings must be a non-empty JSON list of {specialist, findings_path}.")
    specialists, missing = [], []
    for f in findings:
        if not isinstance(f, dict):
            return _fail("each --specialist-findings entry must be an object {specialist, findings_path}.")
        sp = (f.get("specialist") or "").strip()
        fp = (f.get("findings_path") or "").strip()
        if not sp or not fp:
            return _fail("each --specialist-findings entry needs both 'specialist' and 'findings_path'.")
        specialists.append(sp)
        if not Path(os.path.expanduser(fp)).exists():
            missing.append({"specialist": sp, "findings_path": fp})
    if missing:
        return _fail(
            "record-analyze: these specialists cite findings files that do NOT exist on disk: "
            f"{missing}.\nAn analysis you did not run (or whose output you did not save) cannot be "
            "recorded. Launch it, save its findings to the cited path, then re-run record-analyze.")

    # Cross-check the dispatched set COVERS the applicable set analyze_local computed for the
    # artifacts present, so fewer specialists than the profile supports cannot be silently recorded.
    if (a.applicable_from or "").strip():
        ap = Path(os.path.expanduser(a.applicable_from))
        if not ap.exists():
            return _fail(f"--applicable-from file does not exist: {ap}")
        try:
            applicable = set(json.loads(ap.read_text()).get("dispatch_specialists", []) or [])
        except Exception as e:
            return _fail(f"--applicable-from {ap}: not valid analyze_local JSON ({e})")
        uncovered = applicable - set(specialists)
        if uncovered and not (a.accept_partial or "").strip():
            return _fail(
                f"record-analyze: the applicable specialist set (from {ap}) is not covered.\n"
                f"  applicable: {sorted(applicable)}\n  dispatched: {sorted(set(specialists))}\n"
                f"  MISSING:    {sorted(uncovered)}\n"
                "Launch the missing specialists and cite their findings, or pass "
                "--accept-partial '<reason>' to deliberately record a partial set.")

    recs = a.recs if a.recs is not None else len(findings)
    cur["analyze"] = {
        "specialists": specialists,
        "findings": findings,
        "recommendations": recs,
        "applicable_from": (a.applicable_from or ""),
        "accept_partial": (a.accept_partial or ""),
    }
    cur["phase"] = "analyze"
    if recs <= 0:
        _close_iter(st, cur, accepted=False, reason="no_recommendations")
        save_state(a.run_id, st)
        print(f"RECORDED analyze: 0 recommendations -> STALL (no_recommendations). "
              f"stall={st['stall']}/{st['config']['max_stall']}.")
        return 3
    save_state(a.run_id, st)
    part = f" (partial: {a.accept_partial})" if (a.accept_partial or "").strip() else ""
    print(f"RECORDED analyze: {recs} recommendation(s) from {len(specialists)} specialist(s) "
          f"with on-disk findings{part}: {specialists}.")
    print(f"  Next: check implement, create worktrees, dispatch writers, record-candidates.")
    return 0


def cmd_record_candidates(a) -> int:
    st = _need_state(a.run_id)
    if st is None:
        return 1
    cur = _cur(st)
    if cur is None or "analyze" not in cur:
        return _fail("record-candidates: analyze not recorded this iteration.")
    cands = json.loads(a.candidates)
    if not isinstance(cands, list) or not cands:
        return _fail("record-candidates: --candidates must be a non-empty JSON list of {id,sha,worktree}.")
    cur["candidates"] = cands
    cur["phase"] = "candidates"
    save_state(a.run_id, st)
    print(f"RECORDED {len(cands)} candidate(s): {[c.get('id') for c in cands]}.")
    print(f"  Next: authoritatively re-measure each committed candidate (measure.py), then record-remeasure.")
    return 0


def cmd_record_remeasure(a) -> int:
    st = _need_state(a.run_id)
    if st is None:
        return 1
    cur = _cur(st)
    if cur is None or "candidates" not in cur:
        return _fail("record-remeasure: candidates not recorded this iteration.")
    meas = json.loads(a.candidates)
    if not isinstance(meas, list):
        return _fail("record-remeasure: --candidates must be a JSON list of {id,cycles,passed,noop}.")

    # Each NON-no-op candidate is a kernel IMPLEMENTATION the loop tried; it MUST leave a
    # per-implementation deep dive (specialist input + kernel output + test input + test output +
    # resulting measure). Enforce an EXISTING deep-dive file per implementation -- mirroring
    # record-analyze's on-disk findings rule -- so a kernel tried without a recorded rationale,
    # diff, test, and measure cannot be banked. A no-op candidate (discarded diff) is exempt.
    missing = []
    for m in meas:
        if m.get("noop"):
            continue
        dd = (m.get("deepdive") or "").strip()
        if not dd:
            missing.append({"id": m.get("id"), "reason": "no 'deepdive' path"})
        elif not Path(os.path.expanduser(dd)).exists():
            missing.append({"id": m.get("id"), "deepdive": dd, "reason": "file not on disk"})
    if missing:
        return _fail(
            "record-remeasure: every non-no-op candidate must cite an EXISTING per-implementation "
            f"deep-dive file via 'deepdive'; these do not: {missing}.\n"
            "Produce it with: kernel_loop_scaffold.py deepdive --candidate-id <id> --repo <repo> "
            "--worktree <wt> --base <sha> --node <node> --measure-log <log> "
            "--specialist-findings '<the record-analyze findings JSON>' [--out <path>]\n"
            "The deep dive must capture specialist input, kernel output (src diff), test input, "
            "test output, and the resulting measure. A kernel implementation with no deep dive is "
            "not recordable.")

    cur["remeasure"] = meas
    cur["deepdives"] = [m.get("deepdive") for m in meas if m.get("deepdive")]
    cur["phase"] = "remeasure"
    save_state(a.run_id, st)
    noops = [m.get("id") for m in meas if m.get("noop")]
    print(f"RECORDED re-measure for {len(meas)} candidate(s)"
          f"{'; no-op (discarded): ' + str(noops) if noops else ''}"
          f"; deep dives: {cur['deepdives']}.")
    print(f"  Next: verdict.")
    return 0


def _valid(meas: list) -> list:
    """Candidates admissible for the verdict: passed, real cycles, not a no-op diff."""
    return [m for m in meas if m.get("passed") and m.get("cycles") and not m.get("noop")]


def cmd_verdict(a) -> int:
    st = _need_state(a.run_id)
    if st is None:
        return 1
    cur = _cur(st)
    if cur is None or "remeasure" not in cur:
        return _fail("verdict: re-measure not recorded this iteration (record-remeasure first).")
    thr = _threshold(st)
    ranked = sorted(_valid(cur["remeasure"]), key=lambda m: m["cycles"])
    best = ranked[0] if ranked else None
    accept = bool(best and best["cycles"] < thr)
    cur["phase"] = "verdict"
    cur["verdict"] = {
        "accept_threshold": round(thr, 1),
        "ranked": [{"id": m.get("id"), "cycles": m["cycles"],
                    "pct_vs_best": round(100.0 * (m["cycles"] - st["best_cycles"]) / st["best_cycles"], 3)}
                   for m in ranked],
        "best_candidate": (best.get("id") if best else None),
    }
    if accept:
        cur["verdict"]["result"] = "ACCEPT_PENDING_CONFIRM"
        cur["verdict"]["confirm"] = best["id"]
        save_state(a.run_id, st)
        print(f"ACCEPT_PENDING_CONFIRM: candidate {best['id']} @ {best['cycles']} < {thr:.0f}.")
        print(f"  Re-measure candidate {best['id']} ONCE MORE, then: confirm --candidate {best['id']} "
              f"--cycles <c> --passed <bool>. Accept only if it ALSO clears the threshold (noise guard).")
        return 0
    # STALL — classify the reason (mirrors optimize.mjs)
    if not ranked:
        reason = "no_correct_candidate"
    elif ranked[0]["cycles"] < st["best_cycles"]:
        reason = "below_margin"        # a real improvement, but < margin
    else:
        reason = "no_improvement"
    _close_iter(st, cur, accepted=False, reason=reason)
    save_state(a.run_id, st)
    bc = f" best_correct={ranked[0]['cycles']}" if ranked else ""
    print(f"STALL ({reason}){bc}; no candidate cleared < {thr:.0f}. "
          f"stall={st['stall']}/{st['config']['max_stall']}.")
    print(f"  Next: check iterate (or finalize if STOP).")
    return 3


def cmd_confirm(a) -> int:
    st = _need_state(a.run_id)
    if st is None:
        return 1
    cur = _cur(st)
    if cur is None or cur.get("verdict", {}).get("result") != "ACCEPT_PENDING_CONFIRM":
        return _fail("confirm: the current iteration is not ACCEPT_PENDING_CONFIRM (run verdict first).")
    if a.candidate != cur["verdict"]["confirm"]:
        return _fail(f"confirm: candidate {a.candidate!r} is not the pending winner "
                     f"({cur['verdict']['confirm']!r}).")
    thr = _threshold(st)
    cur["phase"] = "confirm"
    cur["confirm"] = {"candidate": a.candidate, "cycles": a.cycles, "passed": a.passed}
    if a.passed and a.cycles and a.cycles < thr:
        # resolve the winner's sha from the recorded candidates
        sha = next((c.get("sha") for c in cur.get("candidates", []) if c.get("id") == a.candidate), "")
        prev = st["best_cycles"]
        st["best_cycles"] = a.cycles          # use confirm cycles (matches optimize.mjs)
        st["best_sha"] = sha or st["best_sha"]
        _close_iter(st, cur, accepted=True, reason=None, winner=a.candidate)
        save_state(a.run_id, st)
        print(f"ACCEPT: {a.candidate} confirmed @ {a.cycles} < {thr:.0f}. "
              f"best {prev} -> {st['best_cycles']} @ {st['best_sha'][:12]}  "
              f"(speedup {st['base_cycles']/st['best_cycles']:.3f}x). stall reset to 0.")
        print(f"  Next: check iterate.")
        return 0
    _close_iter(st, cur, accepted=False, reason="confirm_failed")
    save_state(a.run_id, st)
    print(f"STALL (confirm_failed): {a.candidate} did NOT reproduce < {thr:.0f} on confirm "
          f"({'passed' if a.passed else 'failed'} @ {a.cycles}). stall={st['stall']}/{st['config']['max_stall']}.")
    print(f"  Next: check iterate (or finalize if STOP).")
    return 3


def _close_iter(st: dict, cur: dict, accepted: bool, reason, winner=None) -> None:
    cur["closed"] = True
    cur["accepted"] = accepted
    cur["stall_reason"] = reason
    cur["winner"] = winner
    cur["closed_at"] = _now()
    if accepted:
        st["stall"] = 0
    else:
        st["stall"] += 1
    st["updated"] = _now()


def cmd_finalize(a) -> int:
    st = _need_state(a.run_id)
    if st is None:
        return 1
    if st["status"] not in ("terminal", "done"):
        return _fail("finalize: loop is not terminal. `check iterate` must return STOP first "
                     "(max_stall or n_iters).")
    cur = _cur(st)
    if cur is not None:
        return _fail(f"finalize: iteration {cur['iter']} is still open — close it (verdict/confirm) first.")
    st["status"] = "done"
    st["finalized"] = _now()
    save_state(a.run_id, st)
    accepts = [it for it in st["iterations"] if it.get("accepted")]
    result = {
        "baseline_cycles": st["base_cycles"], "best_cycles": st["best_cycles"],
        "speedup": round(st["base_cycles"] / st["best_cycles"], 4),
        "best_sha": st["best_sha"], "winner_is_baseline": st["best_sha"] == st["base_sha"],
        "iters_run": st["iter"], "accepts": len(accepts), "stop_reason": st["stop_reason"],
    }
    print(json.dumps(result, indent=2))
    print(f"  Now run: kernel_loop_scaffold.py finalize --repo <repo> --base {st['base_sha'][:12]} "
          f"--winner-sha {'' if result['winner_is_baseline'] else st['best_sha'][:12]}")
    print(f"  And cite {state_path(a.run_id)} to: gate.py complete implement --artifacts <that path>")
    return 0


def cmd_audit(a) -> int:
    st = _need_state(a.run_id)
    if st is None:
        return 1
    print(f"INNER-LOOP AUDIT run-id={a.run_id}")
    print(f"  baseline: {'RUN' if st.get('base_cycles') else 'NOT RUN'} "
          f"({st.get('base_cycles')} @ {str(st.get('base_sha'))[:12]})")
    print(f"  iterations run: {st['iter']}/{st['config']['n_iters']}   stall: {st['stall']}/{st['config']['max_stall']}")
    for it in st["iterations"]:
        v = it.get("verdict", {})
        tag = ("ACCEPT " + str(it.get("winner"))) if it.get("accepted") else f"STALL/{it.get('stall_reason')}"
        dd = it.get("deepdives", [])
        print(f"    iter {it['iter']}: {'closed' if it.get('closed') else 'OPEN'}  {tag}"
              f"  ranked={[r.get('cycles') for r in v.get('ranked', [])]}"
              f"  deepdives={len(dd)}")
    print(f"  status={st['status']} stop_reason={st.get('stop_reason')} "
          f"best={st['best_cycles']} (speedup {st['base_cycles']/st['best_cycles']:.3f}x)")
    if st["status"] != "done":
        print("  => loop NOT finalized; do not issue a final verdict yet.")
    return 0


def cmd_status(a) -> int:
    st = _need_state(a.run_id)
    if st is None:
        return 1
    print(f"run-id={st['run_id']} state={state_path(a.run_id)}")
    print(f"  node={st['node']} target={st['target']}")
    print(f"  config={st['config']}")
    print(f"  base={st['base_cycles']}@{str(st['base_sha'])[:12]}  best={st['best_cycles']}@{str(st['best_sha'])[:12]}"
          f"  speedup={st['base_cycles']/st['best_cycles']:.3f}x")
    print(f"  iter={st['iter']} stall={st['stall']} status={st['status']} stop_reason={st.get('stop_reason')}")
    return 0


def cmd_selftest(a) -> int:
    failures = []

    def expect(cond, label):
        print(("  PASS  " if cond else "  FAIL  ") + label)
        if not cond:
            failures.append(label)

    A = argparse.Namespace
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["NEURON_PROJECT_ROOT"] = tmp
        rid = "selftest"

        # on-disk specialist findings (record-analyze enforcement): each dispatched specialist must
        # cite an EXISTING findings file. Build real files + a helper that references them.
        _fdir = Path(tmp) / "findings"; _fdir.mkdir(parents=True, exist_ok=True)
        def _sf(*specs):
            out = []
            for s in specs:
                p = _fdir / (s + ".md"); p.write_text("finding\n")
                out.append({"specialist": s, "findings_path": str(p)})
            return json.dumps(out)

        # per-candidate deep dives (what record-remeasure now requires for each non-no-op candidate)
        _ddir = Path(tmp) / "deepdives"; _ddir.mkdir(parents=True, exist_ok=True)
        def _dd(cid):
            p = _ddir / (cid + ".md"); p.write_text("# deep dive\n")
            return str(p)

        # baseline required before anything
        expect(cmd_check(A(run_id=rid, phase="iterate")) == 1,
               "check iterate is refused before baseline")
        expect(cmd_baseline(A(run_id=rid, base_cycles=1000, base_sha="a" * 40, node="n", target="trn2",
                              n_iters=3, max_stall=2, accept_margin=0.02, k_local=1, force=False)) == 0,
               "baseline initializes state")
        expect(cmd_baseline(A(run_id=rid, base_cycles=1000, base_sha="a" * 40, node="", target="trn2",
                              n_iters=3, max_stall=2, accept_margin=0.02, k_local=1, force=False)) == 1,
               "re-baseline without --force is refused")

        # n_iters -> max_stall mapping: when --max-stall is unset (None), it defaults to --n-iters;
        # an explicit --max-stall still wins.
        rid_map = "selftest_stallmap"
        cmd_baseline(A(run_id=rid_map, base_cycles=1000, base_sha="c" * 40, node="n", target="trn2",
                       n_iters=5, max_stall=None, accept_margin=0.02, k_local=1, force=False))
        expect(load_state(rid_map)["config"]["max_stall"] == 5,
               "unset --max-stall defaults to --n-iters (5)")
        cmd_baseline(A(run_id=rid_map, base_cycles=1000, base_sha="c" * 40, node="n", target="trn2",
                       n_iters=5, max_stall=2, accept_margin=0.02, k_local=1, force=True))
        expect(load_state(rid_map)["config"]["max_stall"] == 2,
               "explicit --max-stall (2) overrides the n_iters default")

        # order enforcement: cannot verdict before an iteration/remeasure
        expect(cmd_check(A(run_id=rid, phase="verdict")) == 1,
               "verdict refused with no open iteration")
        expect(cmd_check(A(run_id=rid, phase="iterate")) == 0, "iteration 1 opens")
        expect(cmd_check(A(run_id=rid, phase="iterate")) == 1,
               "cannot open a second iteration while one is open")
        expect(cmd_check(A(run_id=rid, phase="implement")) == 1,
               "implement refused before analyze recorded")

        # iter 1: a candidate that BEATS the margin on measure but FAILS confirm -> stall(confirm_failed)
        # ENFORCEMENT: a non-stall analyze without on-disk specialist findings is refused
        expect(cmd_record_analyze(A(run_id=rid, specialists="cost", recs=2,
               specialist_findings="", applicable_from="", accept_partial="")) == 1,
               "record-analyze refused: recs>0 but no --specialist-findings")
        # a cited findings file that does not exist on disk is refused
        expect(cmd_record_analyze(A(run_id=rid, specialists="", recs=1, applicable_from="", accept_partial="",
               specialist_findings=json.dumps([{"specialist": "cost",
                                                 "findings_path": str(Path(tmp) / "nope.md")}]))) == 1,
               "record-analyze refused: cited findings file missing on disk")
        # a valid analyze cites EXISTING findings files
        expect(cmd_record_analyze(A(run_id=rid, specialists="", recs=2, applicable_from="", accept_partial="",
               specialist_findings=_sf("cost", "compute"))) == 0,
               "record-analyze accepted with 2 on-disk specialist findings")
        expect(cmd_check(A(run_id=rid, phase="implement")) == 0, "implement opens after analyze")
        expect(cmd_record_candidates(A(run_id=rid,
               candidates='[{"id":"x","sha":"' + "b" * 40 + '","worktree":"/wt/x"}]')) == 0,
               "record 1 candidate")
        expect(cmd_record_remeasure(A(run_id=rid,
               candidates='[{"id":"x","cycles":900,"passed":true,"noop":false}]')) == 1,
               "record-remeasure refused: non-no-op candidate has no deep dive")
        expect(cmd_record_remeasure(A(run_id=rid,
               candidates=json.dumps([{"id": "x", "cycles": 900, "passed": True, "noop": False,
                                       "deepdive": str(Path(tmp) / "nope.md")}]))) == 1,
               "record-remeasure refused: cited deep dive missing on disk")
        expect(cmd_record_remeasure(A(run_id=rid,
               candidates=json.dumps([{"id": "x", "cycles": 900, "passed": True, "noop": False,
                                       "deepdive": _dd("x")}]))) == 0,
               "record re-measure (900 < 980 threshold) with a deep dive")
        expect(cmd_verdict(A(run_id=rid)) == 0, "verdict -> ACCEPT_PENDING_CONFIRM (900 < 980)")
        expect(cmd_confirm(A(run_id=rid, candidate="y", cycles=900, passed=True)) == 1,
               "confirm rejects a candidate that is not the pending winner")
        expect(cmd_confirm(A(run_id=rid, candidate="x", cycles=995, passed=True)) == 3,
               "confirm at 995 (>= 980) -> STALL confirm_failed (noise guard)")

        st = load_state(rid)
        expect(st["stall"] == 1 and st["best_cycles"] == 1000,
               "stall=1, best unchanged after confirm_failed")

        # iter 2: a real, confirmed win -> ACCEPT, stall resets, best advances
        expect(cmd_check(A(run_id=rid, phase="iterate")) == 0, "iteration 2 opens (stall 1 < 2)")
        cmd_record_analyze(A(run_id=rid, specialists="", recs=1, applicable_from="", accept_partial="",
                             specialist_findings=_sf("compute")))
        cmd_record_candidates(A(run_id=rid, candidates='[{"id":"z","sha":"' + "c" * 40 + '","worktree":"/wt/z"}]'))
        # a no-op candidate must be inadmissible even if "passed"
        cmd_record_remeasure(A(run_id=rid, candidates=json.dumps(
            [{"id": "z", "cycles": 800, "passed": True, "noop": False, "deepdive": _dd("z")},
             {"id": "n", "cycles": 700, "passed": True, "noop": True}])))
        expect(cmd_verdict(A(run_id=rid)) == 0, "verdict picks z (800), ignores the no-op n(700)")
        expect(load_state(rid)["iterations"][-1]["verdict"]["confirm"] == "z",
               "the no-op candidate was excluded from ranking")
        expect(cmd_confirm(A(run_id=rid, candidate="z", cycles=805, passed=True)) == 0,
               "confirm z @ 805 (< 980) -> ACCEPT")
        st = load_state(rid)
        expect(st["best_cycles"] == 805 and st["best_sha"] == "c" * 40 and st["stall"] == 0,
               "best advanced to 805@c.., stall reset to 0, best_sha = winner's sha")

        # iter 3: 0 recommendations -> immediate stall(no_recommendations); then n_iters/stall terminal
        expect(cmd_check(A(run_id=rid, phase="iterate")) == 0, "iteration 3 opens")
        expect(cmd_record_analyze(A(run_id=rid, specialists="", recs=0,
               specialist_findings="", applicable_from="", accept_partial="")) == 3,
               "record-analyze with 0 recs -> STALL no_recommendations (no findings required)")
        st = load_state(rid)
        expect(st["stall"] == 1, "stall incremented to 1 after the no_recommendations stall")
        # iter budget is 3 and we've run 3 -> next iterate must STOP on n_iters
        expect(cmd_check(A(run_id=rid, phase="iterate")) == 3, "check iterate STOPs at n_iters(3)")
        expect(load_state(rid)["status"] == "terminal", "status is terminal after STOP")
        expect(cmd_check(A(run_id=rid, phase="finalize")) == 0, "finalize gate opens at terminal")
        expect(cmd_finalize(A(run_id=rid)) == 0, "finalize emits the result")
        expect(load_state(rid)["status"] == "done", "status=done after finalize")
        expect(cmd_check(A(run_id=rid, phase="iterate")) == 1, "cannot iterate after done")

        # a stall-terminated run: max_stall=2 reached ends the loop
        rid2 = "selftest2"
        cmd_baseline(A(run_id=rid2, base_cycles=1000, base_sha="a" * 40, node="", target="trn2",
                       n_iters=10, max_stall=2, accept_margin=0.02, k_local=1, force=False))
        for _ in range(2):
            cmd_check(A(run_id=rid2, phase="iterate"))
            cmd_record_analyze(A(run_id=rid2, specialists="", recs=1, applicable_from="", accept_partial="",
                                 specialist_findings=_sf("x")))
            cmd_record_candidates(A(run_id=rid2, candidates='[{"id":"a","sha":"' + "d" * 40 + '","worktree":"/w"}]'))
            cmd_record_remeasure(A(run_id=rid2, candidates=json.dumps(
                [{"id": "a", "cycles": 1000, "passed": True, "noop": False, "deepdive": _dd("a")}])))
            cmd_verdict(A(run_id=rid2))   # 1000 not < 980 -> STALL no_improvement
        expect(load_state(rid2)["stall"] == 2, "two no_improvement stalls accumulated")
        expect(cmd_check(A(run_id=rid2, phase="iterate")) == 3, "check iterate STOPs at max_stall(2)")
        expect(load_state(rid2)["stop_reason"].startswith("max_stall"), "stop_reason = max_stall")

        # --applicable-from coverage: the dispatched specialists must COVER analyze_local's set
        rid3 = "selftest3"
        cmd_baseline(A(run_id=rid3, base_cycles=1000, base_sha="a" * 40, node="", target="trn2",
                       n_iters=3, max_stall=2, accept_margin=0.02, k_local=1, force=False))
        cmd_check(A(run_id=rid3, phase="iterate"))
        _appl = Path(tmp) / "analyze_local.json"
        _appl.write_text(json.dumps({"dispatch_specialists": ["cost", "compute"]}))
        expect(cmd_record_analyze(A(run_id=rid3, specialists="", recs=1, accept_partial="",
               applicable_from=str(_appl), specialist_findings=_sf("cost"))) == 1,
               "record-analyze refused: applicable set not covered (missing a specialist)")
        expect(cmd_record_analyze(A(run_id=rid3, specialists="", recs=1, accept_partial="known-degraded",
               applicable_from=str(_appl), specialist_findings=_sf("cost"))) == 0,
               "record-analyze accepted with --accept-partial despite uncovered set")
        expect(cmd_record_analyze(A(run_id=rid3, specialists="", recs=1, accept_partial="",
               applicable_from=str(_appl),
               specialist_findings=_sf("cost", "compute"))) == 0,
               "record-analyze accepted when the applicable set is fully covered")

        # --- the cwd==NEURON_PROJECT_ROOT convention is enforced at the CLI boundary ---
        _prev_cwd = os.getcwd()
        try:
            os.chdir(tmp)
            os.environ["NEURON_PROJECT_ROOT"] = os.getcwd()          # exported == cwd
            ok_match = True
            try:
                _enforce_cwd_root()
            except SystemExit:
                ok_match = False
            expect(ok_match, "NEURON_PROJECT_ROOT == cwd passes the convention check")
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

    print(f"\ninner_gate selftest: {'ALL PASSED' if not failures else str(len(failures)) + ' FAILED'}")
    return 0 if not failures else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", default="default")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("baseline", help="record the baseline + init loop state")
    c.add_argument("--base-cycles", type=int, required=True)
    c.add_argument("--base-sha", required=True)
    c.add_argument("--node", default="")
    c.add_argument("--target", default="trn2")
    c.add_argument("--n-iters", type=int, default=5,
                   help="iteration budget (DEFAULT 5). The loop runs up to this many iterations "
                        "across all applicable specialists; --max-stall defaults to this value.")
    c.add_argument("--max-stall", type=int, default=None,
                       help="consecutive non-improving iters that end the loop. DEFAULT: equal to "
                            "--n-iters (iterations drive the stall cap), so the loop runs its full "
                            "iteration budget instead of stopping early. Pass a smaller value to "
                            "cap stalls below the iteration count.")
    c.add_argument("--accept-margin", type=float, default=0.02)
    c.add_argument("--k-local", type=int, default=1)
    c.add_argument("--config", default="",
                   help="optional AutoBridge kernel_loop_job / NAKOS JSON; its `optimize` block "
                        "(n_iters/max_stall/accept_margin/k_local) — or flat top-level keys — "
                        "overrides the CLI defaults.")
    c.add_argument("--force", action="store_true")
    c.set_defaults(func=cmd_baseline)

    c = sub.add_parser("check", help="may this phase proceed? non-zero = NO / STOP.")
    c.add_argument("phase", choices=PHASES)
    c.set_defaults(func=cmd_check)

    c = sub.add_parser("record-analyze")
    c.add_argument("--specialists", default="",
                   help="display-only CSV of specialist names; NOT sufficient alone (see --specialist-findings).")
    c.add_argument("--specialist-findings", default="",
                   help="JSON list of {\"specialist\":name,\"findings_path\":path}; each findings_path MUST "
                        "exist on disk. Required for a non-stall analyze -- proves each dispatched specialist "
                        "actually ran and produced output.")
    c.add_argument("--applicable-from", default="",
                   help="path to analyze_local JSON; the dispatched specialists must COVER its "
                        "dispatch_specialists (else refused unless --accept-partial).")
    c.add_argument("--accept-partial", default="",
                   help="reason string to deliberately record a partial specialist set (bypasses the "
                        "--applicable-from coverage check, recorded in state for audit).")
    c.add_argument("--recs", type=int, default=None,
                   help="distinct fix-candidate count (frontier size). 0 = explicit no-recommendations "
                        "stall. Defaults to the number of cited specialist findings.")
    c.set_defaults(func=cmd_record_analyze)

    c = sub.add_parser("record-candidates")
    c.add_argument("--candidates", required=True, help="JSON list of {id, sha, worktree}")
    c.set_defaults(func=cmd_record_candidates)

    c = sub.add_parser("record-remeasure")
    c.add_argument("--candidates", required=True,
                   help="JSON list of {id, cycles, passed, noop, deepdive}. Every non-no-op "
                        "candidate MUST cite an EXISTING 'deepdive' file (build it with "
                        "kernel_loop_scaffold.py deepdive): specialist input + kernel output + "
                        "test input + test output + resulting measure.")
    c.set_defaults(func=cmd_record_remeasure)

    c = sub.add_parser("verdict", help="accept/stall decision for this iteration's batch")
    c.set_defaults(func=cmd_verdict)

    c = sub.add_parser("confirm", help="record the confirm re-measure of the pending winner")
    c.add_argument("--candidate", required=True)
    c.add_argument("--cycles", type=int, required=True)
    c.add_argument("--passed", type=lambda s: str(s).lower() in ("1", "true", "yes"), required=True)
    c.set_defaults(func=cmd_confirm)

    c = sub.add_parser("finalize", help="close the loop; emit the winner + result")
    c.set_defaults(func=cmd_finalize)

    c = sub.add_parser("audit", help="coverage audit of the loop")
    c.set_defaults(func=cmd_audit)
    c = sub.add_parser("status", help="print the loop state")
    c.set_defaults(func=cmd_status)
    c = sub.add_parser("selftest", help="exercise the gate logic (temp dir only)")
    c.set_defaults(func=cmd_selftest)

    args = ap.parse_args(argv)
    if args.cmd != "selftest":   # selftest drives project_root() through its own temp dir
        _enforce_cwd_root()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
