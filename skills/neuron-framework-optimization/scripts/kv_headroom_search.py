#!/usr/bin/env python3.12
"""KV-cap search (SKILL Step 2b) and the run-spec update for the re-plan (Step 2c).

    search   Precondition (else it records `skipped` and exits 0): the ladder smoke test's
             top rung failed `kv_capped` and the planner's KV budget binds on the cap
             (memory.kv_budget_binding == kv_gmu_budget_cap). Probes
             VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION on {0.4, ..., 0.8} at the top rung, at most
             3 probes, with the ladder's own server command, port and timeouts:
               0.6 first. Pass: 0.7, then 0.8 while they pass.
                          Fail on memory (load_oom or any non-KV failure): 0.4, then 0.5.
                          Fail kv_capped (still too little KV): 0.7, then 0.8.
             c* is the largest cap that passed. No pass: the ladder's operating rung stands.
             Writes kv_headroom.json with c* and the measured per-rank model memory.
    runspec  Write c* and the measured model_buffer_gib_per_rank into a copy of the run-spec,
             for the re-plan. Relative paths in the run-spec are made absolute.

Exit codes: 0 = done (found, none or skipped), 2 = usage error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ladder_smoke as ls  # noqa: E402

GRID = (0.4, 0.5, 0.6, 0.7, 0.8)
FIRST_PROBE = 0.6
MAX_PROBES = 3


def next_probe(history: list) -> float | None:
    """The next cap to try, from (cap, passed, failure_class) results; None = stop.

    Two monotone limits bound the passing caps: too little KV below (kv_capped), too little
    headroom for activations and scratch above (any other failure). A pass bounds neither
    limit from the other side, so after a pass only higher caps are of interest."""
    if len(history) >= MAX_PROBES:
        return None
    if not history:
        return FIRST_PROBE
    tried = {c for c, _, _ in history}
    low = max([c for c, p, k in history if not p and k == "kv_capped"], default=0.0)
    high = min([c for c, p, k in history if not p and k != "kv_capped"], default=1.0)
    best = max([c for c, p, _ in history if p], default=None)
    floor = max(low, best) if best is not None else low
    candidates = [c for c in GRID if floor < c < high and c not in tried]
    return min(candidates) if candidates else None


def measured_model_buffer(weights_gib: float | None, planned_gib: float | None) -> float | None:
    """vLLM Neuron's 'model weights' counts parameters and buffers; the planner's figure is
    parameters only. The difference is the run-spec's model_buffer_gib_per_rank."""
    if weights_gib is None or planned_gib is None:
        return None
    return round(max(weights_gib - planned_gib, 0.0), 3)


def cmd_search(args, runner=None) -> int:
    try:
        ladder = json.loads(Path(args.ladder).read_text())
    except (OSError, ValueError) as exc:
        print(f"kv_headroom_search: {exc}", file=sys.stderr)
        return 2
    if ladder.get("artifact_type") != "ladder_smoke":
        print(f"kv_headroom_search: {args.ladder} is not a ladder_smoke.json", file=sys.stderr)
        return 2
    out = Path(args.out)
    doc = {
        "artifact_type": "kv_headroom_search",
        "schema_version": ls.SCHEMA_VERSION,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ladder": str(Path(args.ladder).resolve()),
        "ladder_sha256": hashlib.sha256(Path(args.ladder).read_bytes()).hexdigest(),
        "fallback_rung": ladder.get("operating_rung"),
        "grid": list(GRID),
        "probes": [],
        "c_star": None,
    }
    reasons = []
    if ladder.get("top_rung", {}).get("passed"):
        reasons.append("the top rung passed")
    elif ladder.get("top_rung", {}).get("failure_class") != "kv_capped":
        reasons.append(f"the top rung failed {ladder.get('top_rung', {}).get('failure_class')}, "
                       "not kv_capped")
    if ladder.get("kv_budget_binding") != "kv_gmu_budget_cap":
        reasons.append(f"the planner's KV budget binds on {ladder.get('kv_budget_binding')}, "
                       "not the cap")
    if ladder.get("replan", 0) != 0:
        reasons.append("the ladder is a re-plan; the search runs once, on the first plan")
    if reasons:
        doc.update(status="skipped", reason="; ".join(reasons))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, indent=2) + "\n")
        print(f"SKIPPED: {doc['reason']}. The operating rung stands. Wrote {out}")
        return 0

    plan = ls.load_plan(ladder["result"], ladder["context"])
    launch = ls.rung_launch(plan["rungs"], 0)
    conc = int(plan["rungs"][0]["launch"]["client_concurrency_per_replica"])
    template = args.serve_cmd or ladder["serve_cmd"]
    port = args.port or ladder["port"]
    t = ladder.get("timeouts", {})
    if args.dry_run:
        print(f"probe order starts at {FIRST_PROBE}; top rung max_num_seqs="
              f"{launch['max_num_seqs']} concurrency={conc}")
        return 0
    runner = runner or ls.ServeRunner(args.ready_timeout or t.get("ready_s", 5400),
                                      args.stale or t.get("stale_s", 1800),
                                      args.request_timeout or t.get("request_s", 600))
    logs = out.parent / (out.stem + ".logs")
    logs.mkdir(parents=True, exist_ok=True)
    history = []
    while (cap := next_probe(history)) is not None:
        rec = ls.run_once(runner, template, launch, conc, plan["context"], cap, port, logs,
                          f"cap{cap:g}")
        doc["probes"].append(rec)
        history.append((cap, rec["passed"], rec["failure_class"]))
        print(f"cap {cap:g}: {'PASS' if rec['passed'] else 'FAIL ' + str(rec['failure_class'])} "
              f"{rec.get('detail', '')}")
    passed = [r for r in doc["probes"] if r["passed"]]
    best = max(passed, key=lambda r: r["cap"]) if passed else None
    weights = ((best or {}).get("kv") or {}).get("model_weights_gib")
    if weights is None:
        weights = (((ladder.get("rungs") or [{}])[0]).get("kv") or {}).get("model_weights_gib")
    planned = ladder.get("planned_model_weight_gib_per_rank")
    doc.update(
        status="found" if best else "none",
        c_star=best["cap"] if best else None,
        model_weights_gib_measured=weights,
        model_weight_gib_planned=planned,
        model_buffer_gib_per_rank=measured_model_buffer(weights, planned),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n")
    if best:
        print(f"c* = {best['cap']:g}. Next: kv_headroom_search.py runspec --run-spec <run-spec> "
              f"--kv {out} --out <new run-spec>, re-plan, and re-run ladder_smoke.py at "
              f"--cap {best['cap']:g} --replan 1. Wrote {out}")
    else:
        print(f"no cap passed: the operating rung {doc['fallback_rung']} stands. Wrote {out}")
    return 0


PATH_KEYS = ("hf_config", "hardware", "runtime_constraints")


def cmd_runspec(args) -> int:
    src = Path(args.run_spec)
    try:
        spec = json.loads(src.read_text())
        kv = json.loads(Path(args.kv).read_text())
    except (OSError, ValueError) as exc:
        print(f"kv_headroom_search: {exc}", file=sys.stderr)
        return 2
    if kv.get("artifact_type") != "kv_headroom_search" or kv.get("status") != "found":
        print(f"kv_headroom_search: {args.kv} has no c* (status {kv.get('status')!r}); "
              "keep the run-spec and the ladder's operating rung.", file=sys.stderr)
        return 2
    other = [k for k in ("reserved_hbm_gib", "usable_hbm_fraction") if spec.get(k) is not None]
    if other:
        print(f"kv_headroom_search: the run-spec sets {other}, which selects a memory policy "
              "without the KV cap. Remove it to plan with the cap.", file=sys.stderr)
        return 2
    for key in PATH_KEYS:
        val = spec.get(key)
        if isinstance(val, str) and not os.path.isabs(val):
            spec[key] = str((src.parent / val).resolve())
    spec["kv_gmu_budget_cap_fraction"] = kv["c_star"]
    if kv.get("model_buffer_gib_per_rank") is not None:
        spec.pop("model_buffer_bytes_per_rank", None)
        spec["model_buffer_gib_per_rank"] = kv["model_buffer_gib_per_rank"]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(spec, indent=2) + "\n")
    print(f"wrote {out}: kv_gmu_budget_cap_fraction={kv['c_star']:g}, "
          f"model_buffer_gib_per_rank={spec.get('model_buffer_gib_per_rank')}")
    return 0


def main(argv=None, runner=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("search", help="probe the KV cap at the top rung.")
    p.add_argument("--ladder", required=True, help="ladder_smoke.json from the first plan.")
    p.add_argument("--out", required=True, help="kv_headroom.json to write.")
    p.add_argument("--dry-run", action="store_true")
    ls.add_serve_args(p, required=False)
    p = sub.add_parser("runspec", help="write c* into a copy of the run-spec.")
    p.add_argument("--run-spec", required=True)
    p.add_argument("--kv", required=True, help="kv_headroom.json with status found.")
    p.add_argument("--out", required=True, help="the run-spec for the re-plan.")
    args = ap.parse_args(argv)
    if args.cmd == "search":
        return cmd_search(args, runner)
    return cmd_runspec(args)


if __name__ == "__main__":
    sys.exit(main())
