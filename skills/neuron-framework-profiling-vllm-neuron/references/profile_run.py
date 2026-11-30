#!/usr/bin/env python3
"""Run a prefill/decode capture through the shared server lifecycle."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling import
from profile_config import (  # noqa: E402
    resolve_config, resolve_config_from_spec, apply_serve_env,
    build_configs, build_serve_config, build_serve_argv, validate_serve_config, SERVE_HOST,
)
from profile_measurements import persist_measurement, precision_record, write_json  # noqa: E402
import failure_record  # noqa: E402
import serve_log  # noqa: E402
from capture_checks import target_hashes, target_neff_matches  # noqa: E402

def _ts() -> str:
    return time.strftime("%H:%M:%S", time.gmtime())


def _log(msg: str) -> None:
    print(f"[{_ts()}] {msg}", flush=True)


def build_bench_argv(cfg: dict, *, warmups: int, num_prompts: int, result_filename: str,
                     seed: int = 0) -> list:
    return [
        "vllm", "bench", "serve",
        "--backend", "vllm",
        "--model", cfg["MODEL"],
        "--host", SERVE_HOST, "--port", str(cfg["PORT"]),
        "--dataset-name", "random",
        "--random-input-len", str(cfg["ISL"]),
        "--random-output-len", str(cfg["OSL"]),
        "--random-range-ratio", "0",
        "--seed", str(seed),
        "--num-warmups", str(warmups),
        "--num-prompts", str(num_prompts),
        "--max-concurrency", str(cfg["CONC"]),
        "--request-rate", "inf",
        "--ignore-eos",
        "--percentile-metrics", "ttft,tpot,itl,e2el",
        "--save-result",
        "--result-filename", result_filename,
    ]


# ------------------------------------------------------------------ server lifecycle
def launch_server(cfg: dict) -> dict:
    """chdir to the repo (plan §6 option A) then launch via safe_serve (isolated setsid group)."""
    import safe_serve

    os.chdir(cfg["REPO"])  # child inherits cwd; == the bash `cd $VLLM_NEURON_DIR`
    Path(cfg["SERVE_LOG"]).parent.mkdir(parents=True, exist_ok=True)
    # argv is derived from the SAME serve_config that run_spec.json records (built from env in
    # fallback mode, loaded from the spec in input mode) → the launch matches the record.
    argv = build_serve_argv(cfg["SERVE_CONFIG"])
    rc = safe_serve.cmd_launch(
        Namespace(runfile=cfg["RUNFILE"], log=cfg["SERVE_LOG"], command=argv)
    )
    if rc != 0:
        raise SystemExit(f"profile_run: safe_serve launch failed (rc={rc})")
    return safe_serve._load_runfile(cfg["RUNFILE"])


def wait_ready(cfg: dict) -> None:
    import safe_serve

    rc = safe_serve.cmd_wait(
        Namespace(
            runfile=cfg["RUNFILE"],
            health=f"http://{SERVE_HOST}:{cfg['PORT']}/v1/models",
            ready_pattern="",
            log=cfg["SERVE_LOG"],
            timeout=3600.0,
            stale=900.0,
            poll=10.0,
            report_every=60.0,
        )
    )
    if rc != 0:  # pid died / wedge / timeout — teardown fires in the caller's finally
        raise SystemExit(f"profile_run: server never became ready (safe_serve rc={rc})")


class ConfigClamped(RuntimeError):
    """The engine reports serving values other than the requested ones.

    Raised instead of measuring: a capture at a different operating point than requested
    must not be reported as the requested run (lessons C18 / F3).
    """


def check_effective_serve(cfg: dict) -> dict:
    """Read the effective serving values back from serve.log and refuse a silent change."""
    log = Path(cfg["SERVE_LOG"])
    observed = serve_log.effective_serve(log.read_text(errors="ignore") if log.is_file() else "")
    concurrency = cfg.get("STEADY_STATE_BS") or cfg.get("CONC") or 0
    result = serve_log.compare_effective(cfg["SERVE_CONFIG"], concurrency, observed)
    record = {"requested": {key: cfg["SERVE_CONFIG"].get(key) for key in (
        "max_model_len", "tensor_parallel_size", "data_parallel_size", "max_num_seqs")},
        "workload_concurrency": concurrency, "observed": observed, **result}
    write_json(Path(cfg["PROFILE_DIR"]) / "effective_serve.json", record)
    for warning in result["warnings"]:
        _log(f"WARNING: {warning}")
    if result["unverified"]:
        _log(f"WARNING: effective values not found in serve.log: {', '.join(result['unverified'])}")
    if result["problems"]:
        raise ConfigClamped("; ".join(result["problems"]))
    return record


def teardown(cfg: dict) -> None:
    """Kill-after-capture: SIGKILL only the recorded PGID (self-guarded). No pkill."""
    if Path(cfg["RUNFILE"]).exists():
        import safe_serve

        rc = safe_serve.cmd_teardown(Namespace(runfile=cfg["RUNFILE"], grace=0))
        write_json(Path(cfg["PROFILE_DIR"]) / "cleanup.json", {"returncode": rc})
        if rc:
            raise RuntimeError(f"server cleanup failed: rc={rc}")


def post(cfg: dict, path: str) -> None:
    url = f"http://{SERVE_HOST}:{cfg['PORT']}{path}"
    try:
        req = urllib.request.Request(url, data=b"", method="POST")
        with urllib.request.urlopen(req, timeout=30) as r:
            r.read()
    except Exception as e:
        raise RuntimeError(f"profiling endpoint {path} failed: {e}") from e


def check_capabilities(cfg: dict) -> dict:
    """Run optional diagnostics in the serving interpreter, without changing run artifacts."""
    report = {"supported": None, "versions": {}, "errors": [], "warnings": []}
    try:
        with tempfile.TemporaryDirectory(prefix="neuron-profile-probe-") as directory:
            run_spec = Path(directory) / "run_spec.json"
            output = Path(directory) / "capabilities.json"
            write_json(run_spec, {"serve_config": cfg["SERVE_CONFIG"]})
            result = subprocess.run(
                [f"{cfg['VENV']}/bin/python",
                 str(Path(__file__).with_name("profiler_adapter.py")),
                 str(run_spec), "--output", str(output)],
                cwd=cfg["REPO"], capture_output=True, text=True, timeout=60,
            )
            if result.returncode:
                raise RuntimeError(f"probe exited {result.returncode}: {result.stderr.strip()}")
            loaded = json.loads(output.read_text())
            if not isinstance(loaded, dict) or not isinstance(loaded.get("warnings"), list):
                raise ValueError("invalid capabilities report")
            report = loaded
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        report["warnings"].append(f"Profiler diagnostic unavailable: {error}")
    for warning in report["warnings"]:
        _log(f"WARNING: {warning}")
    return report


def profile_files(cfg: dict) -> dict:
    """Snapshot file signatures so old artifacts cannot stand in for a new capture."""
    files = {}
    for path in Path(cfg["PROFILE_OUT"]).rglob("*"):
        if path.is_file():
            stat = path.stat()
            if stat.st_size:
                files[str(path)] = (stat.st_size, stat.st_mtime_ns)
    return files


def _target_neff_hash(cfg: dict):
    """The NEFF this capture must contain: run_spec `capture.target_neff_hash`, else env."""
    return ((cfg.get("CAPTURE") or {}).get("target_neff_hash")
            or os.environ.get("PROFILE_TARGET_NEFF_HASH") or None)


def validate_capture(cfg: dict) -> None:
    """Check the requested Neuron trace files, independently of the diagnostic probe.

    New nonempty files are necessary, not sufficient: /start_profile arms on the next
    execution of ANY NEFF, so when a target hash is given the new trace_info.pb must name it.
    The target can be the cache-key hash: a copy of that NEFF under `neffs/` supplies the
    hash the trace uses. Whether the recorded executions are complete and warm needs per-op
    data and is checked after ingest (capture_checks.cold_capture_verdict).
    """
    kind = cfg["SERVE_CONFIG"].get("profiler_config", {}).get("profiler")
    if kind not in (None, "cuda"):
        _log(f"WARNING: inspect artifacts using the installed {kind!r} profiler's tools")
        write_json(Path(cfg["PROFILE_DIR"]) / "capture.json", {
            "profiler": kind, "validation": "unverified",
        })
        return
    options = cfg["SERVE_CONFIG"].get("additional_config", {}).get("neuron_profiler", {})
    activities = options.get("activities", ["device_profile", "system_profile"])
    patterns = {
        "device_profile": "*.ntff",
        "system_profile": "ntrace.pb",
        "host_memory": "host_mem.pb",
        "cpu_util": "cpu_util.pb",
    }
    if "all" in activities:
        activities = list(patterns)
    before = cfg.get("PROFILE_FILES_BEFORE", {})
    files = [Path(path) for path, signature in profile_files(cfg).items()
             if before.get(path) != signature]
    # One window: never mix another window's files (its .pb files name other NEFFs).
    target = _target_neff_hash(cfg)
    window = cfg.get("SESSION_DIR") or _find_session_dir(cfg["PROFILE_OUT"], target)
    others = {d.resolve() for d in _windows(cfg["PROFILE_OUT"])} - (
        {Path(window).resolve()} if window else set())
    files = [path for path in files if path.parent.resolve() not in others]
    missing = [activity for activity in activities if activity in patterns
               and not any(path.match(patterns[activity]) for path in files)]
    unknown = [activity for activity in activities if activity not in patterns]
    captured = sorted({h for path in files if path.name == "trace_info.pb"
                       for h in _neff_hashes(path)})
    neff_dir = Path(cfg["PROFILE_OUT"]) / "neffs"
    matched = target_neff_matches(captured, target, neff_dir)
    write_json(Path(cfg["PROFILE_DIR"]) / "capture.json", {
        "requested_activities": activities,
        "artifacts": [str(path) for path in files],
        "missing_activities": missing,
        "unverified_activities": unknown,
        "captured_neff_hashes": captured,
        "target_neff_hash": target,
        "target_trace_hashes": target_hashes(target, neff_dir),
        "target_neff_matched": matched,
        "session_dir": str(window) if window else None,
        "session_index": cfg.get("SESSION_INDEX"),
        "cold_capture_check": "pending: run capture_checks.cold_capture_verdict after ingest",
    })
    if missing:
        message = f"profile capture produced no new nonempty traces for: {', '.join(missing)}"
        if not files:
            message = (f"nothing captured: {message}. An HTTP 200 from /start_profile does "
                       "not prove the profiler started; look for 'Failed to start profiler' "
                       "or 'Allocation Failure' in the worker log.")
        raise RuntimeError(message)
    if matched is False:
        raise RuntimeError(
            f"profile capture recorded NEFF(s) {captured or 'none'} but not the target "
            f"{target}; the profiler armed on a different graph. Re-arm; do not analyze it."
        )
    if unknown:
        _log(f"WARNING: inspect trace artifacts for unfamiliar activities: {', '.join(unknown)}")


# ------------------------------------------------------------------ phase arming
class DecodeArmingFailed(RuntimeError):
    """The timed trigger never fired, so /start_profile was never sent.

    Narrow on purpose: the server was healthy and decoding, only the scheduler line is
    missing. That is the one failure a different serving condition can fix.
    """


def arm_decode(cfg: dict) -> None:
    """Log-poll steady-state arming: wait for BS=STEADY_STATE_BS decode-only, then bracket."""
    bench_log = f"{cfg['PROFILE_DIR']}/logs/bench_c{cfg['CONC']}.log"
    result = f"{cfg['PROFILE_DIR']}/bench_c{cfg['CONC']}.json"
    argv = build_bench_argv(cfg, warmups=2, num_prompts=cfg["NPROMPTS"], result_filename=result)

    _log(f"launching CONC={cfg['CONC']} bench (nprompts={cfg['NPROMPTS']}) in background")
    # Plain client subprocess: the bench holds NO Neuron device (it is an HTTP client),
    # so it does not need safe_serve isolation. We wait on it directly to bracket the
    # profile window. The device-holding server is the only thing safe_serve manages.
    with open(bench_log, "ab", buffering=0) as bf:
        bench = subprocess.Popen(argv, stdout=bf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)

    try:
        steady_re = re.compile(
            rf"Avg prompt throughput: 0\.0.*Running: {cfg['STEADY_STATE_BS']} reqs, Waiting: 0 reqs"
        )
        _log(f"polling serve.log for BS={cfg['STEADY_STATE_BS']} decode steady state...")
        deadline = time.time() + 300
        serve_log = Path(cfg["SERVE_LOG"])
        while True:
            if bench.poll() is not None:
                _log(f"bench died before profile triggered — see {bench_log}")
                if Path(result).is_file():
                    persist_measurement(cfg, result, bench.returncode)
                raise DecodeArmingFailed(
                    f"bench finished before the BS={cfg['STEADY_STATE_BS']} steady-state "
                    f"line appeared (see {bench_log})"
                )
            if serve_log.exists() and steady_re.search(serve_log.read_text(errors="ignore")):
                _log(f"BS={cfg['STEADY_STATE_BS']} decode steady state DETECTED")
                break
            if time.time() > deadline:
                _log(f"TIMEOUT waiting for BS={cfg['STEADY_STATE_BS']} steady state")
                bench.kill()
                bench.wait()
                raise DecodeArmingFailed(
                    f"no BS={cfg['STEADY_STATE_BS']} steady-state line within the deadline"
                )
            time.sleep(1)

        _log("POST /start_profile (delay=0 max=2)")
        post(cfg, "/start_profile")
        bench.wait()
        _log(f"bench done (rc={bench.returncode})")
        persist_measurement(cfg, result, bench.returncode)
        _log("POST /stop_profile (idempotent — auto-stop likely fired first)")
        post(cfg, "/stop_profile")
        time.sleep(15)
    finally:
        if bench.poll() is None:
            bench.terminate()
            try:
                bench.wait(timeout=5)
            except subprocess.TimeoutExpired:
                bench.kill()
                bench.wait()


def arm_prefill(cfg: dict) -> None:
    """Workload isolation: warm, arm on the idle server, run the prefill bench, stop.

    Needs only PORT, MODEL, ISL, OSL, CONC, NPROMPTS, PREFILL_WARMUPS and PROFILE_DIR, so
    it also arms a server this driver did not launch (`--arm-prefill`, for a DI prefill
    role). `/stop_profile` is always sent once `/start_profile` was: with
    max_iterations=0 nothing else ends the window.
    """
    Path(f"{cfg['PROFILE_DIR']}/logs").mkdir(parents=True, exist_ok=True)
    if cfg["PREFILL_WARMUPS"]:
        # Unprofiled OSL=1 requests before /start_profile: they do not advance the profiler
        # counter. A different seed keeps the profiled prompt distinct from the warmup ones.
        result = f"{cfg['PROFILE_DIR']}/bench_prefill_warmup.json"
        argv = build_bench_argv(dict(cfg, OSL=1, CONC=1), warmups=0,
                                num_prompts=cfg["PREFILL_WARMUPS"], result_filename=result, seed=1)
        _log(f"sending {cfg['PREFILL_WARMUPS']} unprofiled warmup prefill(s)")
        with open(f"{cfg['PROFILE_DIR']}/logs/bench_prefill_warmup.log", "ab", buffering=0) as bf:
            rc = subprocess.run(argv, stdout=bf, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL).returncode
        if rc:
            raise RuntimeError(f"prefill warmup bench failed (rc={rc}); see "
                               f"{cfg['PROFILE_DIR']}/logs/bench_prefill_warmup.log")
    _log("server idle; sleeping 5s")
    time.sleep(5)

    result = f"{cfg['PROFILE_DIR']}/bench_prefill.json"
    failed = True
    _log("POST /start_profile")
    try:
        post(cfg, "/start_profile")
        argv = build_bench_argv(cfg, warmups=0, num_prompts=cfg["NPROMPTS"],
                                result_filename=result)
        _log(f"launching prefill bench (ISL={cfg['ISL']} OSL={cfg['OSL']} "
             f"nprompts={cfg['NPROMPTS']})")
        with open(f"{cfg['PROFILE_DIR']}/logs/bench_prefill.log", "ab", buffering=0) as bf:
            rc = subprocess.run(
                argv, stdout=bf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL
            ).returncode
        _log(f"bench done (rc={rc})")
        failed = False
    finally:
        _log("POST /stop_profile")
        try:
            post(cfg, "/stop_profile")
        except RuntimeError as error:
            if not failed:
                raise
            _log(f"WARNING: {error}")  # keep the original failure
        time.sleep(20)  # give NRT time to flush the NTFF
    if cfg.get("EXISTING_SERVER"):
        if rc:
            raise RuntimeError(f"prefill bench failed (rc={rc}); see "
                               f"{cfg['PROFILE_DIR']}/logs/bench_prefill.log")
    else:
        persist_measurement(cfg, result, rc)


def arm_existing_prefill(args) -> int:
    """`--arm-prefill RUN_DIR`: arm a prefill server this driver did not launch."""
    cfg = {"PROFILE_DIR": args.arm_prefill, "PORT": args.port, "MODEL": args.model,
           "ISL": args.isl, "OSL": 1, "CONC": args.prompts, "NPROMPTS": args.prompts,
           "PREFILL_WARMUPS": args.warmups, "EXISTING_SERVER": True}
    if not (args.port and args.model):
        print("profile_run --arm-prefill: --port and --model are required", file=sys.stderr)
        return 2
    if args.context:
        context = json.loads(Path(args.context).read_text())
        arming = prefill_arming_problem({"role": "prefill", **context})
        if arming:
            print(f"profile_run --arm-prefill: REFUSED: {arming}", file=sys.stderr)
            return 2
    arm_prefill(cfg)
    windows = _windows(args.profile_out) if args.profile_out else []
    if windows:
        _log(f"window closed: {windows[-1]}. Validate with: profile_run.py --validate "
             f"{args.arm_prefill} --profile-out {args.profile_out} --session {windows[-1]} "
             "--target-neff <hash or NEFF path> --context ctx.json")
    else:
        _log(f"window closed; validate with: profile_run.py --validate {args.arm_prefill} "
             "--profile-out <server output_dir> --session <newest window> "
             "--target-neff <hash or NEFF path> --context ctx.json "
             "(pass --profile-out to --arm-prefill to name the window here)")
    return 0


# ------------------------------------------------------------------ run_spec (INPUT) + manifest (OUTPUT)
def _workload_block(cfg: dict) -> dict:
    # ONLY the non-serve driving knobs: what `vllm bench serve` sends (isl/osl/conc/nprompts)
    # plus the profiler-arming trigger (steady_state_bs). Everything that defines the server /
    # compiled graph — tp, max_model_len, SEG (max_num_batched_tokens), max_num_seqs,
    # num_seqs_buckets — lives in serve_config (the compile-key source of truth) and is NOT
    # duplicated here. Litmus test: changing a serve_config value recompiles the graph;
    # changing a workload value drives different traffic at the same compiled server.
    wl = {
        "isl": cfg["ISL"], "osl": cfg["OSL"], "conc": cfg["CONC"],
        "nprompts": cfg["NPROMPTS"],
    }
    if cfg["phase"] == "decode":
        wl["steady_state_bs"] = cfg["STEADY_STATE_BS"]
    else:
        wl["prefill_warmups"] = cfg["PREFILL_WARMUPS"]
    return wl


def emit_run_spec(cfg: dict) -> None:
    """Write the INPUT contract (run_spec.json) at LAUNCH time — BEFORE the server starts.

    Split from manifest.json (the OUTPUT) on purpose: input and output have different
    lifecycles and owners. The spec is fully known before launch and is the caller's
    contract; writing it up front means it SURVIVES a compile/launch failure — the exact
    case where you most need to see which flags were used (a wrong compile flag usually
    kills the server before any output manifest could be written). It is also the diffable,
    reproducible handoff-IN artifact.

    In INPUT mode the spec was authored elsewhere and consumed — we do not re-serialize it
    (that could drop fields we do not model); we materialize the consumed spec verbatim in the
    run dir (or leave it if it is already there).
    """
    if cfg.get("INPUT_MODE"):
        # Persist the consumed spec into the run dir. Round-trip the authored JSON (preserving
        # every field, including any we do not model) but correct the profiler output_dir to
        # where this run actually wrote — the driver retargets it at consume time, so the
        # persisted record must reflect that, not the master's placeholder/foreign path.
        doc = json.loads(Path(cfg["RUN_SPEC_SRC"]).read_text())
        if cfg.get("ATTEMPT_ID"):
            doc["attempt_id"] = cfg["ATTEMPT_ID"]
        try:
            doc["serve_config"]["additional_config"]["neuron_profiler"]["output_dir"] = cfg["PROFILE_OUT"]
        except (KeyError, TypeError):
            pass
        # Recorded at the TOP LEVEL, never merged into serve_config: the connector is
        # capture apparatus, like the profiler output_dir retargeted just above, and none
        # of the pinned serving axes change. So a drift check still sees the pinned config
        # served unmodified, while the record stays complete enough to reproduce.
        if cfg.get("DECODE_MODE"):
            doc["decode_mode"] = cfg["DECODE_MODE"]
        connector = cfg["SERVE_CONFIG"].get("kv_transfer_config")
        if connector:
            doc["decode_isolation"] = {
                "kv_transfer_config": connector,
                "reason": cfg.get("DECODE_MODE_REASON", ""),
            }
        Path(cfg["RUN_SPEC"]).write_text(json.dumps(doc, indent=2) + "\n")
        _log(f"run_spec (consumed from {cfg['RUN_SPEC_SRC']}) -> {cfg['RUN_SPEC']} "
             "(output_dir retargeted to this run)")
        return

    spec = {
        "schema_version": "1.0",
        "run_name": cfg["run_name"],
        "phase": cfg["phase"],
        "recipe": "prefill_isolation" if cfg["phase"] == "prefill" else "decode_isolation",
        "workload": _workload_block(cfg),
        # The structured serve/compile spec — the single source of truth for the launch, and
        # the master-friendly form to hand over. The exact `vllm serve` argv is derived from
        # it by build_serve_argv() (the same call launch_server uses), so it is not stored
        # redundantly — a consumer regenerates the command from serve_config when needed.
        "serve_config": cfg["SERVE_CONFIG"],
        # Caller-set, compile-affecting model flags that live outside resolve_config and reach
        # vllm serve only by inheritance — captured so the compile key is self-documenting.
        "model_env": cfg.get("MODEL_ENV", {}),
    }
    if cfg.get("ATTEMPT_ID"):
        spec["attempt_id"] = cfg["ATTEMPT_ID"]
    Path(cfg["RUN_SPEC"]).write_text(json.dumps(spec, indent=2) + "\n")
    _log(f"run_spec -> {cfg['RUN_SPEC']}")


def _windows(profile_out) -> list:
    """Every profiling window under profile_out, oldest first.

    Each /start_profile ... /stop_profile window writes its own
    i-<instance>_pid_<pid>/<timestamp>/ directory with its own ntrace.pb and trace_info.pb.
    Its NTFFs are profile_nc_<k>_session_<N>.ntff, where N counts the windows of that
    server process. The directory name is a nanosecond timestamp; a directory with any
    other name (for example a copy) is ordered by mtime.
    """
    def when(d):
        return int(d.name) if d.name.isdigit() and len(d.name) >= 18 else d.stat().st_mtime_ns
    return sorted((d for d in Path(profile_out).glob("i-*_pid_*/*") if d.is_dir()), key=when)


# An aborted start/stop (bench failed or killed at once) leaves a window with a ~617-byte
# NTFF, a trace_info.pb and no ntrace.pb. The default selection skips it.
MIN_WINDOW_NTFF_BYTES = 1024


def _window_empty(window) -> bool:
    """True for a window with no system trace and no NTFF of real size."""
    w = Path(window)
    return not (w / "ntrace.pb").is_file() and not any(
        p.stat().st_size > MIN_WINDOW_NTFF_BYTES for p in w.glob("*.ntff"))


def _select_window(profile_out: str, session=None, target: str = None) -> tuple:
    """(window dir, its position in time order, all windows).

    session: a position in time order (negative counts from the newest) or a directory.
    Default: the newest window whose trace_info.pb names the target NEFF (on a
    multi-NEFF output the newest window can hold another graph); without a target, or
    when none names it, the newest non-empty window (see _window_empty). A stale window
    from an earlier attempt can linger in output/, so a lexically-first directory is never
    assumed.
    """
    windows = _windows(profile_out)
    if session is None:
        pool = [d for d in windows if not _window_empty(d)] or windows
        if target:
            neff_dir = Path(profile_out) / "neffs"
            pool = [d for d in pool if target_neff_matches(
                _neff_hashes(d / "trace_info.pb"), target, neff_dir)] or pool
        chosen = pool[-1] if pool else None
    elif str(session).lstrip("-").isdigit():
        try:
            chosen = windows[int(session)]
        except IndexError:
            raise ValueError(f"session {session}: {len(windows)} window(s) under "
                             f"{profile_out}") from None
    else:
        chosen = Path(session) if Path(session).is_dir() else Path(profile_out) / session
        if not chosen.is_dir():
            raise ValueError(f"session directory not found: {session}")
    position = next((i for i, d in enumerate(windows)
                     if chosen and d.resolve() == chosen.resolve()), None)
    return chosen, position, windows


def _window_warning(windows: list, chosen, position) -> str:
    if len(windows) < 2 or chosen is None:
        return ""
    empty = [str(i) for i, d in enumerate(windows) if _window_empty(d)]
    skipped = (f" Skipped empty window(s) {', '.join(empty)} (an aborted start/stop?)."
               if empty else "")
    return (f"WARNING: {len(windows)} profiling windows under {windows[0].parent.parent}; "
            f"using window {position} ({chosen.name}).{skipped} Pass --session N (time "
            "order, 0 = oldest) or a window directory to choose another.")


def _find_session_dir(profile_out: str, target: str = None):
    """The newest window (with a target, the newest that names it)."""
    return _select_window(profile_out, None, target)[0]


def _session_ntffs(session_dir) -> list:
    """The device NTFFs of one window, in rank order."""
    if not session_dir:
        return []
    return sorted(str(p) for p in Path(session_dir).glob("profile_nc_*_session_*.ntff"))


# trace_info.pb does not embed a NEFF *filename*; it records the module as
# "module.neff_<hash>", so the hash FOLLOWS ".neff_". That hash is md5(neff[1024:])
# (capture_checks.neff_module_hash), not the compile-cache key.
_NEFF_HASH_PATTERNS = (
    rb"\.neff_([0-9a-f]{8,})",
    rb"graph_([0-9a-f]+)\.neff",
    rb"(?<![0-9A-Za-z_])([0-9a-f]{32})\.neff",
)


def _neff_hashes(trace_info_pb) -> list:
    """Every model-graph NEFF hash named in trace_info.pb, under any convention."""
    if not trace_info_pb or not Path(trace_info_pb).exists():
        return []
    data = Path(trace_info_pb).read_bytes()
    found: set[str] = set()
    for pattern in _NEFF_HASH_PATTERNS:
        found.update(h.decode() for h in re.findall(pattern, data))
    return sorted(found)


# Launch fields that --validate cannot observe for a server it did not launch.
LAUNCH_FIELDS = ("profiler_config", "activities", "neuron_cores", "profiler_buffer_env",
                 "kv_connector", "kv_role", "serving_config_changed_for_profiling")


def capture_context(cfg: dict, extra: dict = None) -> dict:
    """What was running during the capture, recorded in manifest.json.

    The same NEFF does the same work for every slot, but its collectives and host gaps
    depend on what else runs. The launch-time fields come from serve_config and the
    environment. The caller adds what the driver cannot observe (role, workload kind,
    active slots, server_round_ms, ...) in the run_spec `capture.context` block, or with
    `--validate --context`.
    """
    sc = cfg.get("SERVE_CONFIG") or {}
    prof = (sc.get("additional_config") or {}).get("neuron_profiler") or {}
    pc = sc.get("profiler_config") or {}
    kv = sc.get("kv_transfer_config") or {}
    ctx = {
        "profiler_config": {k: pc[k] for k in ("delay_iterations", "max_iterations") if k in pc},
        "activities": prof.get("activities", ["device_profile", "system_profile"]),
        "neuron_cores": prof.get("neuron_cores"),
        "profiler_buffer_env": {k: v for k, v in sorted(os.environ.items())
                                if k.startswith("NEURON_RT_PROFILE_BUF_")},
        "kv_connector": kv.get("kv_connector"),
        "kv_role": kv.get("kv_role"),
        "serving_config_changed_for_profiling": False,
    }
    if cfg.get("LAUNCH_UNOBSERVED"):
        # --validate on a server this process did not launch: its env and, without a
        # run_spec, its serve config are unknown here. Never record this shell's values.
        # A run_spec gives the serve config, never the server's env or whether the config
        # was changed for profiling; --activities gives the activities.
        unknown = (["profiler_buffer_env", "serving_config_changed_for_profiling"]
                   if cfg.get("HAS_SPEC") else list(LAUNCH_FIELDS))
        if cfg.get("ACTIVITIES_GIVEN") and "activities" in unknown:
            unknown.remove("activities")
        ctx.update({k: "unknown" for k in unknown})
    ctx.update((cfg.get("CAPTURE") or {}).get("context") or {})
    ctx.update(extra or {})
    return ctx


def _pnull(p):
    return str(p) if (p and Path(p).exists()) else None


def _profile_block(profile_out: str, window, position: int = None) -> tuple:
    """manifest.json `profile` paths and the NEFF hashes of one window."""
    ntffs = _session_ntffs(window)
    neff_dir = f"{profile_out}/neffs"
    neff_dir = neff_dir if Path(neff_dir).is_dir() else None
    trace_info_pb = f"{window}/trace_info.pb" if window else None
    pnull = _pnull
    block = {
        "session_dir": pnull(window),
        "session_index": position,
        "device_ntff": pnull(ntffs[0] if ntffs else None),
        "device_ntffs": ntffs,
        "system_trace_pb": pnull(f"{window}/ntrace.pb" if window else None),
        "trace_info_pb": pnull(trace_info_pb),
        "cpu_util_pb": pnull(f"{window}/cpu_util.pb" if window else None),
        "host_mem_pb": pnull(f"{window}/host_mem.pb" if window else None),
        "neff_dir": pnull(neff_dir),
    }
    return block, _neff_hashes(trace_info_pb)


def emit_manifest(cfg: dict) -> None:
    """Reproduce the .sh manifest.json — the analysis skill's §1.0 fast-path entry point."""
    target = _target_neff_hash(cfg)
    window, position, windows = _select_window(cfg["PROFILE_OUT"], None, target)
    if warning := _window_warning(windows, window, position):
        _log(warning)
    profile, neff_hashes = _profile_block(cfg["PROFILE_OUT"], window, position)
    pnull = _pnull

    result_json = (
        f"{cfg['PROFILE_DIR']}/bench_prefill.json"
        if cfg["phase"] == "prefill"
        else f"{cfg['PROFILE_DIR']}/bench_c{cfg['CONC']}.json"
    )
    manifest = {
        # input contract (serve_config / model_env) lives in run_spec.json; this OUTPUT
        # manifest carries a back-reference to it plus the slim (deduplicated) workload.
        "schema_version": "1.1",
        "recipe": "prefill_isolation" if cfg["phase"] == "prefill" else "decode_isolation",
        "run_name": cfg["run_name"],
        "workload": _workload_block(cfg),
        # Handoff-IN artifact (written at launch; survives a failed compile). See emit_run_spec.
        "run_spec": cfg["RUN_SPEC"] if Path(cfg["RUN_SPEC"]).exists() else None,
        "profile": profile,
        "neff_hashes": neff_hashes,
        "target_neff_hash": target,
        "capture_context": capture_context(cfg),
        "bench_result_json": pnull(result_json),
    }
    # `recipe` is decode_isolation either way, so it cannot say HOW decode was isolated.
    # A timed trace may contain prefill; an isolated one cannot.
    if cfg.get("DECODE_MODE"):
        manifest["decode_mode"] = cfg["DECODE_MODE"]
        manifest["decode_mode_reason"] = cfg.get("DECODE_MODE_REASON", "")
    manifest_path = f"{cfg['PROFILE_DIR']}/manifest.json"
    Path(manifest_path).write_text(json.dumps(manifest, indent=2) + "\n")
    _log(f"manifest -> {manifest_path}")


def summarize_results(cfg: dict) -> None:
    emit_manifest(cfg)
    out = Path(cfg["PROFILE_OUT"])
    _log("=== RESULTS ===")
    print(f"artifacts under {out}/")
    files = sorted(p for p in out.rglob("*") if p.is_file())
    for p in files[:20]:
        print(f"  {p}")
    if cfg["phase"] == "prefill":
        for ntff in out.glob("i-*_pid_*/*/profile_nc_*_session_*.ntff"):
            print(f"NTFF: {ntff.stat().st_size} bytes  {ntff}")
    print("NEFFs referenced in trace_info.pb:")
    for h in _neff_hashes(f"{_find_session_dir(cfg['PROFILE_OUT'])}/trace_info.pb"
                          if _find_session_dir(cfg["PROFILE_OUT"]) else None):
        print(f"  graph_{h}.neff")


# ------------------------------------------------------------------ dry-run
def dry_run(cfg: dict) -> int:
    env_delta = apply_serve_env(cfg)
    serve_config = cfg["SERVE_CONFIG"]
    mode = "INPUT (consuming run_spec)" if cfg.get("INPUT_MODE") else "env fallback"
    print(f"=== profile_run --dry-run (phase={cfg['phase']} run={cfg['run_name']} | {mode}) ===")
    if cfg.get("RUN_SPEC_SRC"):
        print(f"# run_spec source: {cfg['RUN_SPEC_SRC']}")
    print(f"\n# cwd for child: {cfg['REPO']}")
    print("\n# serve_config (structured source → run_spec.json):")
    print("  " + json.dumps(serve_config))
    print("\n# serve argv (derived from serve_config):")
    print("  " + " ".join(build_serve_argv(serve_config)))
    print("\n# env delta (set only-if-unset; PATH prepends venv/bin):")
    for k in sorted(env_delta):
        print(f"  {k}={env_delta[k]}")
    print("\n# model_env (caller-set compile-affecting flags → manifest.model_env):")
    if cfg["MODEL_ENV"]:
        for k in sorted(cfg["MODEL_ENV"]):
            print(f"  {k}={cfg['MODEL_ENV'][k]}")
    else:
        print('  (none — declare via PROFILE_MODEL_ENV="NAME1 NAME2 ..." or use '
              "GEMMA4_ / VLLM_NEURON_BACKEND_ prefixes)")
    warmups, nprompts, result = (
        (0, cfg["NPROMPTS"], f"{cfg['PROFILE_DIR']}/bench_prefill.json")
        if cfg["phase"] == "prefill"
        else (2, cfg["NPROMPTS"], f"{cfg['PROFILE_DIR']}/bench_c{cfg['CONC']}.json")
    )
    if cfg["phase"] == "prefill" and cfg["PREFILL_WARMUPS"]:
        print(f"\n# prefill warmup (unprofiled, before /start_profile): {cfg['PREFILL_WARMUPS']} "
              "OSL=1 request(s), seed 1")
    print("\n# bench argv:")
    print("  " + " ".join(build_bench_argv(cfg, warmups=warmups, num_prompts=nprompts,
                                           result_filename=result)))
    print("\n(no device touched)")
    return 0


# ------------------------------------------------------------------ prefill arming
def prefill_arming_problem(context: dict, serve_config: dict = None) -> str:
    """Why this prefill window cannot hold whole executions, or "" when it can.

    A prefill role (`role: prefill` or `kv_role: kv_producer`) must be armed with
    `delay_iterations=0, max_iterations=0` (serve_profiling.md arming table). With
    `max_iterations > 0` the profiler stops itself when the step counter reaches the
    limit, which on a prefill role happens at dispatch, while the execution is still on
    the device: the window ends mid-execution (traps.md, "Async arming"). Such a trace
    may not even ingest (`Can't find subgraph ... in NEFF`), so it is refused here,
    before anyone spends an ingest on it. The server config is not changed: relaunching
    the role is the caller's decision.
    """
    context = context or {}
    role = context.get("role")
    prefill = role == "prefill" or context.get("kv_role") == "kv_producer"
    if not prefill:
        return ""
    profiler = context.get("profiler_config")
    if not isinstance(profiler, dict):
        profiler = (serve_config or {}).get("profiler_config") or {}
    limit = profiler.get("max_iterations")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        return ""
    return (f"prefill window armed with max_iterations={limit}: the profiler stops at "
            "dispatch, mid-execution, so no execution in it is whole. Relaunch the "
            "prefill role with delay_iterations=0, max_iterations=0 and stop the window "
            "after the prompts return (serve_profiling.md arming table; traps.md "
            "'Async arming').")


# ------------------------------------------------------------------ --validate
def validate_run_dir(run_dir: str, profile_out: str = "", target: str = "",
                     activities: list = None, context_path: str = "",
                     session: int = None) -> int:
    """Validate a capture this driver did not launch (for example, one DI role's server).

    Every nonempty file of one window (`session`: its position in time order, or its
    directory; default: see _select_window) and of `neffs/` counts as new. Writes capture.json and the `profile`,
    `neff_hashes` and `capture_context` fields of manifest.json in run_dir. Launch fields
    this process cannot observe are "unknown" unless the run_spec or the context file
    gives them.
    """
    run = Path(run_dir)
    spec_path = run / "run_spec.json"
    spec = json.loads(spec_path.read_text()) if spec_path.is_file() else {}
    serve_config = spec.get("serve_config") or {"profiler_config": {"profiler": "cuda"}}
    if activities:
        (serve_config.setdefault("additional_config", {})
         .setdefault("neuron_profiler", {}))["activities"] = activities
    capture = dict(spec.get("capture") or {})
    if target:
        capture["target_neff_hash"] = target
    if not profile_out:
        profile_out = str(run / "output") if (run / "output").is_dir() else str(run)
    try:
        window, position, windows = _select_window(profile_out, session,
                                                   capture.get("target_neff_hash"))
    except ValueError as error:
        print(f"profile_run --validate: FAIL: {error}", file=sys.stderr)
        return 1
    if session is None and (warning := _window_warning(windows, window, position)):
        print(f"profile_run --validate: {warning}", file=sys.stderr)
    cfg = {"PROFILE_DIR": str(run), "PROFILE_OUT": profile_out, "SERVE_CONFIG": serve_config,
           "CAPTURE": capture, "PROFILE_FILES_BEFORE": {}, "SESSION_DIR": window,
           "SESSION_INDEX": position, "LAUNCH_UNOBSERVED": True,
           "HAS_SPEC": spec_path.is_file(), "ACTIVITIES_GIVEN": bool(activities)}
    extra = json.loads(Path(context_path).read_text()) if context_path else {}
    status = 0
    arming = prefill_arming_problem(extra, serve_config)
    try:
        validate_capture(cfg)
    except RuntimeError as error:
        hint = (f" Window {position} ({window.name}) is empty (an aborted start/stop?); "
                "pass --session for another window." if window and _window_empty(window)
                else "")
        print(f"profile_run --validate: FAIL: {error}{hint}", file=sys.stderr)
        status = 1
    manifest_path = run / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {
        "schema_version": "1.1", "run_name": run.name}
    previous = manifest.get("capture_context") or {}
    profile, neff_hashes = _profile_block(profile_out, window, position)
    manifest.update({
        "run_spec": str(spec_path) if spec_path.is_file() else None,
        "profile": profile,
        "neff_hashes": neff_hashes,
        "target_neff_hash": _target_neff_hash(cfg),
        "capture_context": {**previous, **capture_context(cfg, extra)},
    })
    if arming:
        manifest["capture_context"]["arming_invalid"] = arming
        print(f"profile_run --validate: FAIL: {arming}", file=sys.stderr)
        status = 1
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print((run / "capture.json").read_text(), end="")
    return status


# ------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["prefill", "decode"], default="",
                    help="required in env-fallback mode; in input mode it is taken from the "
                         "run_spec (if given it must match).")
    ap.add_argument("run_name", nargs="?")
    ap.add_argument("--run-spec", default="",
                    help="path to a master-authored run_spec.json to CONSUME (input mode). "
                         "If omitted, falls back to $PROFILE_RUN_SPEC, then to "
                         "<profiles>/<run_name>/run_spec.json if it exists; if none is found, "
                         "the config is built from env vars (fallback). Set "
                         "PROFILE_IGNORE_RUN_SPEC=1 to force the env path.")
    ap.add_argument("--dry-run", action="store_true",
                    help="print resolved serve argv, env delta, and both config JSONs; no device.")
    ap.add_argument("--check-capabilities", action="store_true",
                    help="print best-effort profiler diagnostics without launching or changing run files")
    ap.add_argument("--runtime-config",
                    help="optional observed effective_config JSON; match attempt_id when supplied")
    ap.add_argument("--attempt-id", help="optional run identity, also used for campaign integration")
    ap.add_argument("--decode-mode", choices=["timed", "isolated"], default="timed",
                    help="'timed' (default) captures on the real engine and falls back to "
                         "isolation by itself if the trigger never fires -- the right choice "
                         "for a graded run, because the pinned configuration is attempted "
                         "first. 'isolated' skips that attempt and captures on a decode-only "
                         "server directly (references/decode_isolation.py); useful for "
                         "debugging the isolated path.")
    ap.add_argument("--decode-fallback", choices=["isolated", "none"], default="isolated",
                    help="when the timed decode trigger never fires: 'isolated' (default) "
                         "recaptures on a decode-only server; 'none' fails instead. Only an "
                         "arming failure triggers it.")
    ap.add_argument("--validate", metavar="RUN_DIR",
                    help="validate an existing capture in RUN_DIR (no launch, no device) and "
                         "update its capture.json and manifest.json; exit 1 on failure")
    ap.add_argument("--profile-out", default="",
                    help="with --validate: the profiler output_dir (default RUN_DIR/output); "
                         "with --arm-prefill: the server's output_dir, to name the window "
                         "just written")
    ap.add_argument("--target-neff", default="",
                    help="with --validate: target NEFF hash (either form) or NEFF path")
    ap.add_argument("--activities", nargs="+",
                    help="with --validate: the neuron_profiler activities that were requested")
    ap.add_argument("--context", default="",
                    help="with --validate: JSON file of capture_context fields to record, "
                         "including the launch fields this process cannot observe "
                         f"({', '.join(LAUNCH_FIELDS)}); missing ones are recorded as "
                         "\"unknown\". A prefill role armed with max_iterations > 0 FAILS "
                         "validation. With --arm-prefill: the same launch fields, checked "
                         "before arming; max_iterations > 0 is refused")
    ap.add_argument("--session", default=None,
                    help="with --validate: the window to validate when there are several: "
                         "its position in time order (0 = oldest, -1 = newest) or its "
                         "i-*_pid_*/<timestamp> directory (default: the newest window "
                         "naming --target-neff, else the newest non-empty one)")
    ap.add_argument("--arm-prefill", metavar="RUN_DIR",
                    help="arm an already running prefill server (for example a DI "
                         "kv_producer launched with delay_iterations=0, max_iterations=0): "
                         "warm, /start_profile, OSL=1 bench, /stop_profile. Bench logs go to "
                         "RUN_DIR; the trace goes to the server's own output_dir")
    ap.add_argument("--port", type=int, default=0, help="with --arm-prefill: the server port")
    ap.add_argument("--model", default="", help="with --arm-prefill: the served model path")
    ap.add_argument("--isl", type=int, default=8192, help="with --arm-prefill: input length")
    ap.add_argument("--prompts", type=int, default=4,
                    help="with --arm-prefill: prompts in the window, all queued at once "
                         "(default 4, so that 2 complete executions remain)")
    ap.add_argument("--warmups", type=int, default=1,
                    help="with --arm-prefill: unprofiled OSL=1 requests sent first")
    args = ap.parse_args(argv)

    if args.arm_prefill:
        return arm_existing_prefill(args)
    if args.validate:
        return validate_run_dir(args.validate, args.profile_out, args.target_neff,
                                args.activities, args.context, args.session)
    if not args.run_name:
        ap.error("run_name is required")

    # Input-vs-env selection. Consuming a run_spec is the DEFAULT whenever one is available;
    # env-var resolution is the fallback. Precedence for locating a spec:
    #   --run-spec arg  >  $PROFILE_RUN_SPEC  >  <profiles>/<run_name>/run_spec.json (if present)
    # PROFILE_IGNORE_RUN_SPEC=1 forces the env path (escape hatch for "re-run with changed env").
    ignore_spec = os.environ.get("PROFILE_IGNORE_RUN_SPEC", "0") not in ("", "0", "false", "False")
    spec_path = "" if ignore_spec else (args.run_spec or os.environ.get("PROFILE_RUN_SPEC", ""))
    if not spec_path and not ignore_spec:
        _pr = os.environ.get("NEURON_PROJECT_ROOT", os.getcwd())
        _default = f"{_pr}/agent_artifacts/profiles/{args.run_name}/run_spec.json"
        if Path(_default).exists():
            spec_path = _default

    if spec_path and not Path(spec_path).is_file():
        ap.error(f"run_spec does not exist: {spec_path}")
    if spec_path:
        _log(f"INPUT mode: consuming run_spec {spec_path} "
             "(serve_config + model_env from the spec; env serve/model vars are ignored)")
        cfg = resolve_config_from_spec(args.phase, args.run_name, spec_path)
    else:
        if not args.phase:
            print("profile_run: --phase is required in env-fallback mode (no run_spec found).",
                  file=sys.stderr)
            return 2
        _log("env-fallback mode: building the config (and run_spec.json) from environment vars")
        cfg = resolve_config(args.phase, args.run_name)
    cfg["RUNTIME_CONFIG"] = args.runtime_config
    if args.attempt_id and cfg.get("ATTEMPT_ID") not in (None, args.attempt_id):
        ap.error("attempt-id contradicts the run specification")
    cfg["ATTEMPT_ID"] = args.attempt_id or cfg.get("ATTEMPT_ID")

    if args.dry_run:
        return dry_run(cfg)

    apply_serve_env(cfg)
    if args.check_capabilities:
        print(json.dumps(check_capabilities(cfg), indent=2))
        return 0

    if Path(cfg["RUNFILE"]).exists():
        raise SystemExit("Existing runfile: reconcile the native child and saved results; "
                         "resume existing work or use a new attempt name.")

    # From here on every failure leaves failure.json (see failure_handback.md) and is then
    # re-raised unchanged, so the run still exits non-zero.
    failure_record.clear_record(cfg)
    try:
        return _dispatch(cfg, args)
    except KeyboardInterrupt:
        raise
    except BaseException as error:
        path = record_failure(cfg, error)
        _log(f"FAILED ({type(error).__name__}): {error} -> {path}")
        raise


def classify_error(cfg: dict, error: BaseException) -> dict:
    """Map a run failure to the failure_record vocabulary.

    Matches on the exception's class NAME, not identity: decode_isolation imports this file
    as ``profile_run`` while main() may be running as ``__main__``, so the same exception
    class can exist twice.
    """
    name, message = type(error).__name__, str(error)
    if name == "ConfigClamped":
        return {"failure_class": "config_clamped"}
    if isinstance(error, ValueError) and "serve_config has keys" in message:
        return {"failure_class": "config_invalid"}
    if isinstance(error, ValueError) and "precision" in message:
        return {"failure_class": "precision_mismatch"}
    log = Path(cfg.get("SERVE_LOG", ""))
    found = serve_log.classify_failure(log.read_text(errors="ignore")) if log.is_file() else None
    if found:
        return found
    if name == "DecodeArmingFailed":
        return {"failure_class": "arming_failed"}
    if "no new nonempty traces" in message or "is NOT decode-only" in message:
        return {"failure_class": "capture_missing"}
    if isinstance(error, SystemExit) and ("never became ready" in message or "launch failed" in message):
        return {"failure_class": "startup_failed"}
    return {"failure_class": "unclassified"}


def record_failure(cfg: dict, error: BaseException) -> Path:
    found = classify_error(cfg, error)
    tried = []
    if cfg.get("DECODE_MODE_REASON"):
        tried.append(f"decode capture mode {cfg.get('DECODE_MODE')}: {cfg['DECODE_MODE_REASON']}")
    details = {}
    if found.get("signature"):
        details["signature"] = found["signature"]
    if cfg.get("CLEANUP_ERROR"):
        details["cleanup_error"] = cfg["CLEANUP_ERROR"]
    record = failure_record.build_record(
        cfg, found["failure_class"], f"{type(error).__name__}: {error}",
        oom_stage=found.get("oom_stage"), error_excerpt=found.get("error_excerpt", ()),
        memory_evidence=found.get("memory_evidence"), tried=tried, details=details or None,
    )
    return failure_record.write_record(cfg, record)


def _dispatch(cfg: dict, args) -> int:
    validate_serve_config(cfg["SERVE_CONFIG"])  # before any device time
    if cfg["phase"] == "decode":
        cfg["DECODE_MODE"] = args.decode_mode
        if args.decode_mode == "isolated":
            # Deferred import: decode_isolation imports this module, so module scope would
            # be circular.
            import decode_isolation

            _log("decode mode: isolated, requested explicitly. The pinned serving "
                 "configuration is NOT attempted; prefer the default for a graded run.")
            cfg["DECODE_MODE_REASON"] = "requested with --decode-mode isolated"
            decode_isolation.inject_isolation(cfg)
            return decode_isolation.capture(cfg)
    if cfg["phase"] != "decode" or args.decode_fallback == "none":
        return _timed_capture(cfg)
    try:
        return _timed_capture(cfg)
    except DecodeArmingFailed as error:
        # Only an arming failure: the server was healthy and decoding, the scheduler line
        # just never appeared, and that is the one failure a different serving condition
        # fixes. Everything else propagates. Without this the pod is lost -- boot, cold
        # compile and warmup are all spent and no trace is written.
        import decode_isolation

        connector = decode_isolation.existing_kv_connector(cfg)
        if connector:
            # A configured connector (e.g. NIXL on a DI decode server) means the bench
            # connector would replace real KV transfer: no fallback, report the failure.
            _log(f"NO FALLBACK: kv_connector={connector!r} is configured; decode isolation "
                 "would replace it. See serve_profiling.md, 'Profiling a DI "
                 "deployment'.")
            raise
        _log(f"FALLBACK: timed decode arming did not fire ({error})")
        _log("FALLBACK: recapturing on a decode-only server (kv_role=kv_consumer, prefill "
             "skipped). Pinned serve_config axes unchanged; see decode_isolation.json.")
        reset_run_dir(cfg)
        cfg["DECODE_MODE"] = "isolated"
        cfg["DECODE_MODE_REASON"] = f"timed arming failed ({error})"
        decode_isolation.inject_isolation(cfg)
        return decode_isolation.capture(cfg)


def reset_run_dir(cfg: dict) -> None:
    """Clear one attempt's state so a retry in the same directory starts clean.

    launch_server refuses to start when a runfile exists, validate_capture would count
    the dead attempt's files as new, and a stale manifest would be read as the result.
    """
    for name in ("manifest.json", "capture.json", "cleanup.json", "failure.json",
                 "effective_serve.json"):
        Path(f"{cfg['PROFILE_DIR']}/{name}").unlink(missing_ok=True)
    Path(cfg["RUNFILE"]).unlink(missing_ok=True)
    shutil.rmtree(cfg["PROFILE_OUT"], ignore_errors=True)
    _log(f"reset run directory for retry: {cfg['PROFILE_DIR']}")


def _timed_capture(cfg: dict) -> int:
    """The historical path: real engine, arm by waiting for a prefill-free window."""
    Path(f"{cfg['PROFILE_DIR']}/logs").mkdir(parents=True, exist_ok=True)
    Path(cfg["PROFILE_OUT"]).mkdir(parents=True, exist_ok=True)
    # Write the INPUT contract BEFORE launch so it survives a compile/launch failure.
    emit_run_spec(cfg)
    write_json(Path(cfg["PROFILE_DIR"]) / "precision.json", precision_record(cfg))
    write_json(Path(cfg["PROFILE_DIR"]) / "capabilities.json", check_capabilities(cfg))
    cfg["PROFILE_FILES_BEFORE"] = profile_files(cfg)

    _log(f"booting server, log={cfg['SERVE_LOG']}")
    primary = None
    try:
        launch_server(cfg)
        wait_ready(cfg)
        _log("READY")
        check_effective_serve(cfg)
        arm_prefill(cfg) if cfg["phase"] == "prefill" else arm_decode(cfg)
        validate_capture(cfg)
        summarize_results(cfg)
        return 0
    except BaseException as error:
        primary = error
        raise
    finally:
        # Covers every exit path (bench death, timeout, KeyboardInterrupt, exception):
        # SIGKILL the server's OWN isolated group. No pkill, no bare &, no shared group.
        close_run(cfg, primary)


def close_run(cfg: dict, primary) -> None:
    """Write the manifest and tear the server down without masking the run's own failure.

    Called from a ``finally``: an exception raised there REPLACES the one in flight. A
    cleanup failure after a run failure would then hide ConfigClamped / DecodeArmingFailed,
    so _dispatch would skip the decode fallback and failure.json would say "unclassified".
    With no run failure, a cleanup failure still raises. With one, it is logged and kept in
    cfg["CLEANUP_ERROR"] (recorded in failure.json), and the run's failure propagates.
    """
    try:
        try:
            emit_manifest(cfg)
        finally:
            teardown(cfg)
    except Exception as cleanup:
        if primary is None:
            raise
        cfg["CLEANUP_ERROR"] = f"{type(cleanup).__name__}: {cleanup}"
        _log(f"WARNING: cleanup also failed after {type(primary).__name__}: {cfg['CLEANUP_ERROR']}")


if __name__ == "__main__":
    sys.exit(main())
