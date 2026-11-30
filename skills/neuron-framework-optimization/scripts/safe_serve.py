#!/usr/bin/env python3
"""safe_serve.py — launch and tear down device (Neuron) server / tool processes SAFELY.

WHY THIS EXISTS (a real incident this file prevents from recurring)
------------------------------------------------------------------
A teardown that ran `kill -9 -<PGID>` (negative PGID == "signal the whole process
group") together with box-wide `pkill -9 -f vllm` / `pkill -9 -f Worker_TP` KILLED THE
AGENT'S OWN SESSION. Two mechanisms combined:

  1. A child started with `nohup cmd &` (or a plain `&`) from a non-interactive shell
     INHERITS the launcher's process group. So the server and the agent shell shared one
     PGID. A negative-PGID SIGKILL on that shared group reached the agent too.
  2. `pkill -f <name>` matches command-line substrings across EVERY process on the host —
     it kills unrelated runs (other users, other device partitions) and anything whose
     args happen to match, with no scoping to "my" run.

THE FIX THIS SCRIPT ENFORCES
----------------------------
  * launch:   start the target command through os.setsid(), so the child becomes the
              leader of a NEW session + process group whose PGID EQUALS ITS OWN PID and is
              therefore GUARANTEED distinct from the caller's group. Record {pid, pgid,
              cmd, log} to a JSON runfile. The launcher returns immediately; the child is
              reparented to init and keeps running.
  * teardown: signal ONLY the recorded PGID, and REFUSE when that PGID equals the caller's
              own process group (self-guard), or is 0/1, or is already gone. Optional grace
              period sends SIGTERM first, then SIGKILL. This is the "kill-after-capture"
              lever — an immediate SIGKILL of the server's OWN isolated group, which never
              reaches the agent and never runs the hang-prone graceful teardown.
  * NO name-pattern kills anywhere. Orphan cleanup is by recorded PGID only.

USAGE
-----
    S=<this-dir>/safe_serve.py

    # 1) launch a server in its own isolated session (everything after `--` is the command):
    python3 $S launch --runfile run.json --log server.log -- \
        vllm serve /path/to/model --tensor-parallel-size 16 ...

    # 2) wait until it is ready (health URL and/or a log ready-pattern); distinguishes a
    #    benign compile (log still advancing) from a real wedge (log stale > --stale sec):
    python3 $S wait --runfile run.json --health http://localhost:8000/health \
        --timeout 1500 --log server.log --stale 900

    # 3) tear it down — SIGKILL the server's OWN process group (kill-after-capture lever):
    python3 $S teardown --runfile run.json            # immediate SIGKILL
    python3 $S teardown --runfile run.json --grace 10 # SIGTERM, wait 10s, then SIGKILL

    # status / device holders (read-only):
    python3 $S status --runfile run.json

    python3 $S selftest        # proves isolation + self-guard with a throwaway `sleep`

Exit codes: 0 = ok / ready / torn down; 1 = failure (not ready, refused, still alive); 2 = usage.
Stdlib only. Python 3.8+.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


# ----------------------------------------------------------------------------- helpers
def _now() -> float:
    return time.time()


def _pgid_alive(pgid: int) -> bool:
    """True if any process in the group is still alive (signal 0 probes without killing)."""
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        # Exists but owned such that we cannot signal — treat as alive so we do not
        # falsely report it gone.
        return True


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _caller_pgid() -> int:
    """The process group of THIS interpreter — the group teardown must NEVER signal."""
    return os.getpgrp()


def _reap_group(pgid: int) -> None:
    """Best-effort reap of any zombies in the group that are OUR children.

    In production teardown runs in a different process than the launcher, so the server
    processes are children of init and init reaps them — this is a no-op (ChildProcessError,
    caught). It only matters when the caller happens to be the parent (e.g. the selftest),
    where an unreaped zombie would otherwise keep the group id 'alive' to os.killpg(pgid, 0).
    """
    try:
        while True:
            wpid, _ = os.waitpid(-pgid, os.WNOHANG)
            if wpid == 0:
                break
    except ChildProcessError:
        pass
    except Exception:
        pass


def _load_runfile(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        print(f"safe_serve: runfile does not exist: {path}", file=sys.stderr)
        raise SystemExit(1)
    with open(p) as f:
        return json.load(f)


def _save_runfile(path: str, doc: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(doc, f, indent=2, sort_keys=True)
        f.write("\n")


# ------------------------------------------------------------------------------- launch
def cmd_launch(args) -> int:
    # argparse.REMAINDER keeps the literal `--` separator; drop a single leading one.
    if args.command and args.command[0] == "--":
        args.command = args.command[1:]
    if not args.command:
        print("safe_serve launch: no command given after `--`.", file=sys.stderr)
        return 2
    logf = args.log or (str(Path(args.runfile).with_suffix("")) + ".log")
    Path(logf).parent.mkdir(parents=True, exist_ok=True)

    # os.setsid in the child makes it a NEW session + process-group leader (pgid == pid),
    # guaranteed different from the caller's group. start_new_session=True calls setsid().
    log_fh = open(logf, "ab", buffering=0)
    proc = subprocess.Popen(
        args.command,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,      # == preexec setsid(): isolates the process group
        close_fds=True,
    )
    # For a session leader started this way, the process-group id equals its pid.
    pgid = os.getpgid(proc.pid)
    doc = {
        "pid": proc.pid,
        "pgid": pgid,
        "cmd": list(args.command),
        "log": os.path.abspath(logf),
        "launcher_pgid": _caller_pgid(),
        "start_ts": _now(),
    }
    _save_runfile(args.runfile, doc)

    # Sanity: the child's group MUST NOT be the caller's group. If it somehow is, kill the
    # child immediately and fail loudly rather than leave an un-teardownable process.
    if pgid == _caller_pgid():
        try:
            proc.kill()
        finally:
            print("safe_serve launch: FATAL — child shares the caller's process group; "
                  "isolation failed. Aborted.", file=sys.stderr)
        return 1

    print(f"safe_serve: launched pid={proc.pid} pgid={pgid} (isolated; caller pgid="
          f"{_caller_pgid()})")
    print(f"  log:     {doc['log']}")
    print(f"  runfile: {os.path.abspath(args.runfile)}")
    print(f"  teardown: python3 {os.path.abspath(__file__)} teardown --runfile "
          f"{os.path.abspath(args.runfile)}")
    return 0


# --------------------------------------------------------------------------------- wait
def _health_ok(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return 200 <= r.status < 300
    except Exception:
        return False


def cmd_wait(args) -> int:
    doc = _load_runfile(args.runfile)
    pid = int(doc["pid"])
    logf = args.log or doc.get("log")
    deadline = _now() + args.timeout
    last_report = 0.0

    if not args.health and not args.ready_pattern:
        print("safe_serve wait: give --health URL and/or --ready-pattern.", file=sys.stderr)
        return 2

    while _now() < deadline:
        # Server process died?
        if not _pid_alive(pid):
            print(f"safe_serve wait: FAILED — pid {pid} exited before ready.", file=sys.stderr)
            return 1
        # Ready by health endpoint?
        if args.health and _health_ok(args.health):
            print(f"safe_serve: READY (health {args.health}) after "
                  f"{_now() - doc.get('start_ts', _now()):.0f}s from launch.")
            return 0
        # Ready by log pattern?
        if args.ready_pattern and logf and Path(logf).exists():
            try:
                txt = Path(logf).read_text(errors="ignore")
                if args.ready_pattern in txt:
                    print(f"safe_serve: READY (log pattern {args.ready_pattern!r}).")
                    return 0
            except Exception:
                pass
        # Wedge detection: log stale for longer than --stale means no progress (a benign
        # compile keeps writing; a true wedge does not).
        if logf and Path(logf).exists() and args.stale > 0:
            stale = _now() - Path(logf).stat().st_mtime
            if stale > args.stale:
                print(f"safe_serve wait: WEDGE — log stale for {stale:.0f}s "
                      f"(> --stale {args.stale}s). Tear down and rethink.", file=sys.stderr)
                return 1
        # Periodic progress line (not a fixed sleep — we poll and report elapsed).
        if _now() - last_report >= args.report_every:
            last_report = _now()
            elapsed = _now() - doc.get("start_ts", _now())
            stale = (_now() - Path(logf).stat().st_mtime) if (logf and Path(logf).exists()) else -1
            print(f"safe_serve: waiting... elapsed={elapsed:.0f}s log_stale={stale:.0f}s")
        time.sleep(args.poll)

    print(f"safe_serve wait: TIMEOUT after {args.timeout}s.", file=sys.stderr)
    return 1


# ----------------------------------------------------------------------------- teardown
def cmd_teardown(args) -> int:
    doc = _load_runfile(args.runfile)
    pgid = int(doc["pgid"])
    my_pgid = _caller_pgid()

    # --- the self-guard: the whole reason this script exists ------------------------
    if pgid in (0, 1):
        print(f"safe_serve teardown: REFUSED — recorded pgid {pgid} is init/kernel.",
              file=sys.stderr)
        return 1
    if pgid == my_pgid:
        print(f"safe_serve teardown: REFUSED — recorded pgid {pgid} equals the CALLER's "
              f"process group. Signalling it would kill this session (the exact incident "
              f"this guard prevents). Not sending any signal.", file=sys.stderr)
        return 1

    if not _pgid_alive(pgid):
        print(f"safe_serve: process group {pgid} is already gone. Nothing to do.")
        return 0

    if args.grace and args.grace > 0:
        print(f"safe_serve: SIGTERM -> group {pgid}, grace {args.grace}s ...")
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            print(f"safe_serve: group {pgid} gone after SIGTERM.")
            return 0
        g_deadline = _now() + args.grace
        while _now() < g_deadline:
            _reap_group(pgid)
            if not _pgid_alive(pgid):
                print(f"safe_serve: group {pgid} exited on SIGTERM.")
                return 0
            time.sleep(0.5)

    # SIGKILL the server's OWN isolated group (the kill-after-capture lever).
    print(f"safe_serve: SIGKILL -> group {pgid} (caller pgid {my_pgid}, distinct).")
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        print(f"safe_serve: group {pgid} already gone.")
        return 0

    # Verify it is actually dead.
    v_deadline = _now() + 15
    while _now() < v_deadline:
        _reap_group(pgid)
        if not _pgid_alive(pgid):
            print(f"safe_serve: confirmed group {pgid} is gone.")
            return 0
        time.sleep(0.5)
    print(f"safe_serve teardown: WARNING — group {pgid} still alive 15s after SIGKILL.",
          file=sys.stderr)
    return 1


# ------------------------------------------------------------------------------- status
def cmd_status(args) -> int:
    doc = _load_runfile(args.runfile)
    pid, pgid = int(doc["pid"]), int(doc["pgid"])
    print(f"runfile : {os.path.abspath(args.runfile)}")
    print(f"cmd     : {' '.join(doc.get('cmd', []))}")
    print(f"log     : {doc.get('log')}")
    print(f"pid     : {pid} ({'alive' if _pid_alive(pid) else 'gone'})")
    print(f"pgid    : {pgid} ({'alive' if _pgid_alive(pgid) else 'gone'})  "
          f"caller_pgid={_caller_pgid()}"
          + ("  [WARNING: equals caller!]" if pgid == _caller_pgid() else "  [isolated]"))
    return 0


# ----------------------------------------------------------------------------- selftest
def cmd_selftest(args) -> int:
    """Prove isolation + the self-guard with a throwaway `sleep`, no devices touched."""
    import tempfile
    failures = []

    def expect(cond, label):
        print(("  PASS  " if cond else "  FAIL  ") + label)
        if not cond:
            failures.append(label)

    with tempfile.TemporaryDirectory() as tmp:
        rf = str(Path(tmp) / "run.json")
        # launch a harmless long sleep
        ns = argparse.Namespace(runfile=rf, log=str(Path(tmp) / "s.log"),
                                command=["sleep", "120"])
        rc = cmd_launch(ns)
        expect(rc == 0, "launch returns 0")
        doc = _load_runfile(rf)
        pid, pgid = doc["pid"], doc["pgid"]
        expect(pgid != _caller_pgid(), "child pgid is isolated from the caller's pgid")
        expect(pgid == pid, "setsid child is its own group leader (pgid == pid)")
        expect(_pgid_alive(pgid), "child group is alive after launch")

        # self-guard: refuse to tear down a runfile that names the CALLER's own pgid
        guard_rf = str(Path(tmp) / "self.json")
        _save_runfile(guard_rf, {"pid": os.getpid(), "pgid": _caller_pgid(),
                                 "cmd": ["python", "self"], "log": ""})
        rc_guard = cmd_teardown(argparse.Namespace(runfile=guard_rf, grace=0))
        expect(rc_guard == 1, "teardown REFUSES a pgid equal to the caller's group")
        expect(_pgid_alive(_caller_pgid()), "caller's own group survived the refused teardown")

        # real teardown of the isolated child
        rc_td = cmd_teardown(argparse.Namespace(runfile=rf, grace=0))
        expect(rc_td == 0, "teardown of the isolated group returns 0")
        expect(not _pgid_alive(pgid), "child group is gone after teardown")

    print(f"\nsafe_serve selftest: {'ALL PASSED' if not failures else str(len(failures)) + ' FAILED'}")
    return 0 if not failures else 1


# ---------------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("launch", help="start a command in its own isolated session (setsid).")
    p.add_argument("--runfile", required=True, help="JSON runfile to record pid/pgid/cmd/log.")
    p.add_argument("--log", default="", help="log file for the command's stdout+stderr.")
    p.add_argument("command", nargs=argparse.REMAINDER,
                   help="the command, after a literal `--`.")
    p.set_defaults(func=cmd_launch)

    p = sub.add_parser("wait", help="poll until ready (health URL and/or log pattern).")
    p.add_argument("--runfile", required=True)
    p.add_argument("--health", default="", help="health URL that returns 2xx when ready.")
    p.add_argument("--ready-pattern", default="", help="substring in the log that means ready.")
    p.add_argument("--log", default="", help="log file (defaults to the runfile's).")
    p.add_argument("--timeout", type=float, default=1500, help="overall readiness timeout (s).")
    p.add_argument("--stale", type=float, default=900,
                   help="declare a WEDGE if the log has not changed for this many seconds "
                        "(0 disables). A benign compile keeps writing; a wedge does not.")
    p.add_argument("--poll", type=float, default=5, help="poll interval (s).")
    p.add_argument("--report-every", type=float, default=60, help="progress line cadence (s).")
    p.set_defaults(func=cmd_wait)

    p = sub.add_parser("teardown", help="SIGKILL the recorded process group (self-guarded).")
    p.add_argument("--runfile", required=True)
    p.add_argument("--grace", type=float, default=0,
                   help="if >0, SIGTERM then wait this many seconds before SIGKILL. "
                        "Default 0 = immediate SIGKILL (the kill-after-capture lever).")
    p.set_defaults(func=cmd_teardown)

    p = sub.add_parser("status", help="show whether the recorded run is alive (read-only).")
    p.add_argument("--runfile", required=True)
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("selftest", help="prove isolation + self-guard (throwaway sleep).")
    p.set_defaults(func=cmd_selftest)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
