#!/usr/bin/env python3.12
"""Greedy ladder smoke test (SKILL Step 2a), and the single-rung probe the KV-cap search uses.

    ladder    Walk the planner's branch ladder from the top rung. The first rung that passes
              is the operating rung. Writes ladder_smoke.json. Exit 0 = a rung passed,
              1 = no rung passed (re-plan), 2 = usage error.
    classify  Print the failure class of a server log.

Every launch is ONE server started from --serve-cmd, with these tokens substituted:

    __MAX_NUM_SEQS__      the launch's max_num_seqs
    __NUM_SEQS_BUCKETS__  the launch's decode buckets as a JSON list, e.g. [1,2,4,8,14]
    __PORT__              --port

and VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION set to --cap. Write the command once, from the
planner's launch block (SKILL Step 5's launch rules), with `--max-num-seqs __MAX_NUM_SEQS__` and
the buckets in `--additional-config`. The server binds 127.0.0.1: `--host 127.0.0.1` is added
when the command has no --host, and any other host is refused. The lifecycle goes through
safe_serve.py (own process group, teardown by the recorded PGID only). `vllm serve` compiles at
startup, so --ready-timeout covers the compile; keep the compile cache for Step 3 and Step 5.

A rung passes when the server reports ready, one greedy completion at concurrency 1 and one batch
at the rung's client concurrency all return text, the server log shows no runtime error, and
the engine admits the rung's concurrency (vLLM's "Maximum concurrency for N tokens per request").

Failure classes (first match wins): kv_capped, load_oom, compile, runtime. A launch failure that
matches none is `unknown`.

Ladder walk (the planner's fallback): a failure after the server is ready steps down on the same
server; a launch failure relaunches with max_num_seqs = the next rung. Batch only: TP/DP/EP and
the component routes stay as planned.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

CAP_ENV = "VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION"
DEFAULT_CAP = 0.30
SCHEMA_VERSION = 1
MAX_REPLANS = 2
SAFE_SERVE = Path(__file__).resolve().with_name("safe_serve.py")

FAILURE_PATTERNS = (
    ("kv_capped", (
        r"Computed KV cache budget is below minimum threshold",
        r"larger than the available KV cache memory",
        r"No available memory for the cache blocks",
        r"[Ii]nsufficient KV cache",
        r"To serve at least one request with the models?'?s max seq len",
    )),
    ("load_oom", (
        r"[Oo]ut of (device )?memory",
        r"\bOOM\b",
        r"[Ff]ailed to allocate",
        r"[Aa]llocation fail",
        r"NRT_RESOURCE",
        r"Could not load the model status=4\b",
        r"RESOURCE_EXHAUSTED",
        r"[Nn]ot enough (device )?memory",
    )),
    ("compile", (
        r"[Cc]ompil(ation|er) (failed|error)",
        r"\bNCC_[A-Z]{3,5}\d+",
        r"neuronx-cc.*(failed|non-zero|exit (code|status) [1-9])",
        r"CompilationError",
        r"Failed compilation",
    )),
)
RUNTIME_ERROR = re.compile(r"\bERROR\b|Traceback \(most recent call last\)|EngineDeadError")

_KV_FRACTIONAL = re.compile(
    r"KV cache fractional budget: ([\d.]+) GiB logical-core HBM with "
    r"gpu_memory_utilization=([\d.]+), ([\d.]+) GiB model weights, and "
    r"cap_fraction=([\d.]+) = ([\d.]+) GiB")
_KV_HEADROOM = re.compile(
    r"KV cache budget: ([\d.]+) GiB logical-core HBM - ([\d.]+) GiB model weights - "
    r"([\d.]+) GiB headroom")
_KV_SIZE = re.compile(
    r"GPU KV cache size: ([\d,]+) tokens, Maximum concurrency for ([\d,]+) tokens per "
    r"request: ([\d.]+)x")

PROMPT = "The capital of France is"


# ------------------------------------------------------------------------------ log parsing
def _num(s: str) -> float:
    return float(s.replace(",", ""))


def parse_kv(text: str) -> dict:
    """KV sizing lines vLLM Neuron prints at startup. With several ranks or engines, keep the
    binding one: the smallest budget and admitted concurrency, the largest weights."""
    out: dict = {}
    for m in _KV_FRACTIONAL.finditer(text):
        weights, cap, budget = float(m.group(3)), float(m.group(4)), float(m.group(5))
        out["hbm_gib"] = float(m.group(1))
        out["gpu_memory_utilization"] = float(m.group(2))
        out["model_weights_gib"] = max(weights, out.get("model_weights_gib", 0.0))
        out["cap_fraction"] = cap
        out["kv_budget_gib"] = min(budget, out.get("kv_budget_gib", budget))
    for m in _KV_HEADROOM.finditer(text):
        out["hbm_gib"] = float(m.group(1))
        out["model_weights_gib"] = max(float(m.group(2)), out.get("model_weights_gib", 0.0))
        out["reserved_headroom_gib"] = float(m.group(3))
    for m in _KV_SIZE.finditer(text):
        conc = float(m.group(3))
        if "max_concurrency" not in out or conc < out["max_concurrency"]:
            out["kv_cache_tokens"] = int(_num(m.group(1)))
            out["max_concurrency_tokens_per_request"] = int(_num(m.group(2)))
            out["max_concurrency"] = conc
    return out


def admitted_concurrency(kv: dict, context: int) -> int | None:
    """Requests of `context` tokens the engine admits at once, or None when the log has no
    'Maximum concurrency' line."""
    if "max_concurrency" not in kv:
        return None
    per_req = kv.get("max_concurrency_tokens_per_request") or context
    return int(math.floor(kv["max_concurrency"] * per_req / context + 1e-9))


def classify(text: str) -> str | None:
    for cls, patterns in FAILURE_PATTERNS:
        if any(re.search(p, text) for p in patterns):
            return cls
    return None


def error_excerpt(text: str, lines: int = 12) -> str:
    """The first line matching a failure pattern, with what follows; else the log's tail."""
    rows = text.splitlines()
    for i, row in enumerate(rows):
        if classify(row) or RUNTIME_ERROR.search(row):
            return "\n".join(rows[i:i + lines])[-2000:]
    return "\n".join(rows[-lines:])[-2000:]


# ------------------------------------------------------------------------------ plan reading
class UsageError(Exception):
    pass


def load_plan(result_path: str, context: int) -> dict:
    """The selected candidate's ladder, launch block and memory point for one context."""
    doc = json.loads(Path(result_path).read_text())
    ctx = (doc.get("contexts") or {}).get(str(context))
    if ctx is None:
        raise UsageError(f"{result_path}: no context {context}; have "
                         f"{sorted((doc.get('contexts') or {}).keys(), key=int)}")
    cid = ctx.get("selected_candidate_id")
    ladder = sorted(ctx.get("branch_ladder") or [], key=lambda r: r["fallback_order"])
    if not cid or not ladder:
        raise UsageError(f"{result_path}: context {context} has no selected candidate or no "
                         f"branch ladder (selection_status={ctx.get('selection_status')!r}). "
                         "Re-plan until a candidate meets the SLA.")
    cand = next(c for c in ctx["pareto_candidates"] if c["candidate_id"] == cid)
    cfg = next((c for c in doc.get("configurations", [])
                if c.get("configuration_id") == cand["configuration_id"]), {})
    memory = cand["operating_point"].get("memory") or {}
    return {
        "result": str(Path(result_path).resolve()),
        "result_sha256": hashlib.sha256(Path(result_path).read_bytes()).hexdigest(),
        "context": context,
        "candidate_id": cid,
        "configuration_id": cand["configuration_id"],
        "launch": cfg.get("launch") or {},
        "memory": memory,
        "rungs": ladder,
    }


def rung_launch(rungs: list, index: int) -> dict:
    """The server launch for a rung. The top rung uses the planner's launch block as emitted.
    A relaunch at a lower rung uses that rung's max_num_seqs and the top rung's buckets at or
    below it (vLLM Neuron compiles one decode graph per bucket)."""
    top = rungs[0]["launch"]
    if index == 0:
        return {"max_num_seqs": int(top["server_max_num_seqs"]),
                "num_seqs_buckets": [int(b) for b in top["num_seqs_buckets"]]}
    rung = rungs[index]
    seqs = int(rung.get("recommended_max_num_seqs")
               or rung["launch"]["client_concurrency_per_replica"])
    buckets = sorted({int(b) for b in top["num_seqs_buckets"] if int(b) <= seqs} | {seqs})
    return {"max_num_seqs": seqs, "num_seqs_buckets": buckets}


# ------------------------------------------------------------------------------ the command
def build_command(template: str, max_num_seqs: int, buckets: list, port: int) -> list:
    """Substitute the launch tokens and pin the bind to loopback."""
    for token in ("__MAX_NUM_SEQS__", "__PORT__"):
        if token not in template:
            raise UsageError(f"--serve-cmd must contain {token}")
    text = (template.replace("__MAX_NUM_SEQS__", str(max_num_seqs))
            .replace("__NUM_SEQS_BUCKETS__", json.dumps(buckets, separators=(",", ":")))
            .replace("__PORT__", str(port)))
    argv = shlex.split(text)
    hosts = [argv[i + 1] for i, a in enumerate(argv[:-1]) if a == "--host"]
    hosts += [a.split("=", 1)[1] for a in argv if a.startswith("--host=")]
    if any(h not in ("127.0.0.1", "localhost") for h in hosts):
        raise UsageError(f"--serve-cmd binds {hosts}: the smoke server must bind 127.0.0.1")
    if not hosts:
        argv += ["--host", "127.0.0.1"]
    return argv


def split_env(argv: list) -> tuple[dict, list]:
    """Leading KEY=VALUE words become environment variables, as in a shell."""
    env = {}
    while argv and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", argv[0]):
        k, v = argv[0].split("=", 1)
        env[k] = v
        argv = argv[1:]
    return env, argv


# ------------------------------------------------------------------------------ the runner
class ServeRunner:
    """Real server lifecycle: safe_serve.py for launch/wait/teardown, HTTP for requests."""

    def __init__(self, ready_timeout: float, stale: float, request_timeout: float):
        self.ready_timeout = ready_timeout
        self.stale = stale
        self.request_timeout = request_timeout

    def _safe(self, *argv, env=None) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, str(SAFE_SERVE), *argv], env=env,
                              capture_output=True, text=True)

    def launch(self, argv: list, env: dict, log: str, runfile: str) -> tuple[bool, str]:
        r = self._safe("launch", "--runfile", runfile, "--log", log, "--", *argv,
                       env={**os.environ, **env})
        return r.returncode == 0, (r.stdout + r.stderr).strip()

    def wait_ready(self, runfile: str, port: int) -> tuple[bool, str]:
        r = self._safe("wait", "--runfile", runfile,
                       "--health", f"http://127.0.0.1:{port}/health",
                       "--timeout", str(self.ready_timeout), "--stale", str(self.stale),
                       "--report-every", "300")
        return r.returncode == 0, (r.stderr.strip().splitlines() or [""])[-1]

    def alive(self, runfile: str) -> bool:
        r = self._safe("status", "--runfile", runfile)
        return r.returncode == 0 and re.search(r"^pid\s*:\s*\d+ \(alive\)", r.stdout, re.M) is not None

    def teardown(self, runfile: str) -> None:
        if Path(runfile).exists():
            self._safe("teardown", "--runfile", runfile, "--grace", "10")

    def _get(self, url: str):
        with urllib.request.urlopen(url, timeout=30) as r:
            return json.loads(r.read())

    def requests(self, port: int, concurrency: int) -> tuple[bool, str]:
        base = f"http://127.0.0.1:{port}"
        try:
            model = self._get(f"{base}/v1/models")["data"][0]["id"]
        except Exception as exc:  # noqa: BLE001 -- any failure is a failed rung
            return False, f"GET /v1/models failed: {exc}"
        body = json.dumps({"model": model, "prompt": PROMPT, "max_tokens": 16,
                           "temperature": 0}).encode()

        def one(_):
            req = urllib.request.Request(f"{base}/v1/completions", data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=self.request_timeout) as r:
                return json.loads(r.read())["choices"][0].get("text") or ""

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                texts = list(pool.map(one, range(concurrency)))
        except Exception as exc:  # noqa: BLE001
            return False, f"completion request failed: {exc}"
        empty = sum(1 for t in texts if not t.strip())
        if empty:
            return False, f"{empty}/{concurrency} completions were empty"
        return True, f"{concurrency} completions returned text"


# ------------------------------------------------------------------------------ one server
class Server:
    def __init__(self, runner, argv, env, outdir: Path, tag: str, port: int):
        self.runner, self.port = runner, port
        self.log = str(outdir / f"{tag}.server.log")
        self.runfile = str(outdir / f"{tag}.run.json")
        self.argv, self.env = argv, env
        self.ready_s = None

    def start(self) -> tuple[bool, str, str | None]:
        """(ready, reason, failure class)"""
        Path(self.log).unlink(missing_ok=True)
        t0 = time.time()
        ok, msg = self.runner.launch(self.argv, self.env, self.log, self.runfile)
        if not ok:
            return False, f"launch refused: {msg}", "unknown"
        ok, msg = self.runner.wait_ready(self.runfile, self.port)
        if ok:
            self.ready_s = round(time.time() - t0, 1)
            return True, msg, None
        text = self.text()
        return False, msg, classify(text) or "unknown"

    def text(self) -> str:
        try:
            return Path(self.log).read_text(errors="ignore")
        except OSError:
            return ""

    def stop(self) -> None:
        self.runner.teardown(self.runfile)


def try_rung(server: Server, concurrency: int, context: int) -> dict:
    """Run a rung's requests on a ready server: (passed, stage, class, detail)."""
    before = len(server.text())
    kv = parse_kv(server.text())
    admitted = admitted_concurrency(kv, context)
    if admitted is not None and admitted < concurrency:
        return {"passed": False, "stage": "admission", "failure_class": "kv_capped",
                "detail": f"engine admits {admitted} requests of {context} tokens; the rung "
                          f"needs {concurrency}", "kv": kv}
    for conc in sorted({1, concurrency}):
        ok, detail = server.runner.requests(server.port, conc)
        if not ok:
            text = server.text()
            return {"passed": False, "stage": f"requests_c{conc}",
                    "failure_class": classify(text[before:]) or "runtime",
                    "detail": detail, "error": error_excerpt(text[before:]), "kv": kv}
    after = server.text()[before:]
    if RUNTIME_ERROR.search(after):
        return {"passed": False, "stage": "server_log",
                "failure_class": classify(after) or "runtime",
                "detail": "the server logged an error during the requests",
                "error": error_excerpt(after), "kv": kv}
    return {"passed": True, "stage": "requests", "failure_class": None,
            "detail": f"completions at concurrency 1 and {concurrency}", "kv": kv}


def run_once(runner, template: str, launch: dict, concurrency: int, context: int, cap: float,
             port: int, outdir: Path, tag: str) -> dict:
    """Launch one server, try one rung, tear down. Used by the KV-cap probes."""
    env, argv = split_env(build_command(template, launch["max_num_seqs"],
                                        launch["num_seqs_buckets"], port))
    env[CAP_ENV] = f"{cap:g}"
    srv = Server(runner, argv, env, outdir, tag, port)
    try:
        ready, reason, cls = srv.start()
        rec = {"cap": cap, "max_num_seqs": launch["max_num_seqs"],
               "num_seqs_buckets": launch["num_seqs_buckets"],
               "client_concurrency": concurrency, "log": srv.log}
        if not ready:
            text = srv.text()
            rec.update(passed=False, stage="launch", failure_class=cls, detail=reason,
                       error=error_excerpt(text), kv=parse_kv(text))
            return rec
        rec["ready_s"] = srv.ready_s
        rec.update(try_rung(srv, concurrency, context))
        return rec
    finally:
        srv.stop()


def walk_ladder(runner, plan: dict, template: str, cap: float, port: int, outdir: Path) -> dict:
    rungs = plan["rungs"]
    records, operating, server = [], None, None
    try:
        for i, rung in enumerate(rungs):
            conc = int(rung["launch"]["client_concurrency_per_replica"])
            base = {"fallback_order": rung["fallback_order"], "system_batch": rung["system_batch"],
                    "client_concurrency": conc, "cap": cap}
            if server is None:
                launch = rung_launch(rungs, i)
                env, argv = split_env(build_command(template, launch["max_num_seqs"],
                                                    launch["num_seqs_buckets"], port))
                env[CAP_ENV] = f"{cap:g}"
                server = Server(runner, argv, env, outdir, f"rung{i}", port)
                server.launch_block = launch
                ready, reason, cls = server.start()
                if not ready:
                    text = server.text()
                    records.append({**base, **launch, "relaunched": True, "passed": False,
                                    "stage": "launch", "failure_class": cls, "detail": reason,
                                    "error": error_excerpt(text), "kv": parse_kv(text),
                                    "log": server.log})
                    server.stop()
                    server = None
                    continue
                relaunched = True
            else:
                relaunched = False
            rec = {**base, **server.launch_block, "relaunched": relaunched, "log": server.log,
                   "ready_s": server.ready_s, **try_rung(server, conc, plan["context"])}
            records.append(rec)
            if rec["passed"]:
                operating = {k: rec[k] for k in ("fallback_order", "system_batch",
                                                 "client_concurrency", "max_num_seqs",
                                                 "num_seqs_buckets")}
                break
            if not runner.alive(server.runfile):
                server.stop()
                server = None
    finally:
        if server is not None:
            server.stop()
    return {"rungs": records, "operating_rung": operating}


# ------------------------------------------------------------------------------ commands
def cmd_ladder(args, runner=None) -> int:
    try:
        plan = load_plan(args.result, args.context)
        build_command(args.serve_cmd, 1, [1], args.port)  # validate the template up front
    except (UsageError, OSError, ValueError, KeyError, StopIteration) as exc:
        print(f"ladder_smoke: {exc}", file=sys.stderr)
        return 2
    out = Path(args.out)
    outdir = out.parent / (out.stem + ".logs")
    outdir.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        launch = rung_launch(plan["rungs"], 0)
        env, argv = split_env(build_command(args.serve_cmd, launch["max_num_seqs"],
                                            launch["num_seqs_buckets"], args.port))
        env[CAP_ENV] = f"{args.cap:g}"
        print("rung 1 launch:", " ".join(f"{k}={v}" for k, v in env.items()), shlex.join(argv))
        for r in plan["rungs"]:
            print(f"  rung {r['fallback_order']}: system_batch={r['system_batch']} "
                  f"client_concurrency={r['launch']['client_concurrency_per_replica']}")
        return 0
    runner = runner or ServeRunner(args.ready_timeout, args.stale, args.request_timeout)
    walked = walk_ladder(runner, plan, args.serve_cmd, args.cap, args.port, outdir)
    rung0 = walked["rungs"][0] if walked["rungs"] else {}
    binding = plan["memory"].get("kv_budget_binding")
    doc = {
        "artifact_type": "ladder_smoke",
        "schema_version": SCHEMA_VERSION,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "replan": args.replan,
        **{k: plan[k] for k in ("result", "result_sha256", "context", "candidate_id",
                                "configuration_id")},
        "launch": plan["launch"],
        "kv_budget_binding": binding,
        "planned_kv_budget_gb_per_rank": plan["memory"].get("kv_budget_gb_per_rank"),
        "planned_model_weight_gib_per_rank": plan["memory"].get("model_weight_gib_per_rank"),
        "cap": args.cap,
        "serve_cmd": args.serve_cmd,
        "port": args.port,
        "timeouts": {"ready_s": args.ready_timeout, "stale_s": args.stale,
                     "request_s": args.request_timeout},
        "rungs": walked["rungs"],
        "operating_rung": walked["operating_rung"],
        "top_rung": {"passed": bool(rung0.get("passed")),
                  "failure_class": rung0.get("failure_class")},
        "kv_search_eligible": (args.replan == 0 and not rung0.get("passed")
                               and rung0.get("failure_class") == "kv_capped"
                               and binding == "kv_gmu_budget_cap"),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n")
    for r in walked["rungs"]:
        verdict = "PASS" if r["passed"] else f"FAIL {r['stage']} [{r['failure_class']}]"
        print(f"rung {r['fallback_order']} (batch {r['system_batch']}, max_num_seqs "
              f"{r['max_num_seqs']}, concurrency {r['client_concurrency']}): {verdict} "
              f"{r.get('detail', '')}")
    op = walked["operating_rung"]
    print(f"wrote {out}")
    if op is None:
        print("NO RUNG PASSED: the config is infeasible as planned. Re-plan (Step 1) with the "
              "failure logs.")
        return 1
    print(f"operating rung {op['fallback_order']}: system_batch={op['system_batch']} "
          f"max_num_seqs={op['max_num_seqs']}")
    if doc["kv_search_eligible"]:
        print(f"rung 1 failed kv_capped while the KV cap binds: run kv_headroom_search.py "
              f"search --ladder {out}")
    return 0


def cmd_classify(args) -> int:
    text = Path(args.log).read_text(errors="ignore")
    print(json.dumps({"failure_class": classify(text), "kv": parse_kv(text)}))
    return 0


def add_serve_args(p: argparse.ArgumentParser, required: bool = True) -> None:
    p.add_argument("--serve-cmd", required=required, default=None,
                   help="server command with __MAX_NUM_SEQS__, __NUM_SEQS_BUCKETS__, __PORT__.")
    p.add_argument("--port", type=int, default=None if not required else 8000)
    p.add_argument("--ready-timeout", type=float, default=None if not required else 5400,
                   help="seconds from launch to /health; covers the compile.")
    p.add_argument("--stale", type=float, default=None if not required else 1800,
                   help="seconds without log output that count as a wedge.")
    p.add_argument("--request-timeout", type=float, default=None if not required else 600)


def main(argv=None, runner=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ladder", help="greedy ladder smoke test from the top rung.")
    p.add_argument("--result", required=True, help="the planner's result.json.")
    p.add_argument("--context", type=int, required=True, help="the context to serve.")
    p.add_argument("--out", required=True, help="ladder_smoke.json to write.")
    p.add_argument("--cap", type=float, default=DEFAULT_CAP,
                   help=f"{CAP_ENV} for every launch (default {DEFAULT_CAP}).")
    p.add_argument("--replan", type=int, choices=range(MAX_REPLANS + 1), default=0,
                   help="0 for the first plan; 1 or 2 for a plan re-made at the searched cap.")
    p.add_argument("--dry-run", action="store_true", help="print the rung-1 launch and exit.")
    add_serve_args(p)
    p = sub.add_parser("classify", help="print a server log's failure class and KV lines.")
    p.add_argument("--log", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "ladder":
        if not 0 < args.cap <= 1:
            print("ladder_smoke: --cap must be in (0, 1]", file=sys.stderr)
            return 2
        return cmd_ladder(args, runner)
    return cmd_classify(args)


if __name__ == "__main__":
    sys.exit(main())
