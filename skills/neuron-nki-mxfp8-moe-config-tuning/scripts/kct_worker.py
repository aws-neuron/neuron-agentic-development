#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""kct.py worker: one subprocess per job, pinned to one logical core by the runner.

  kct_worker.py env                 print library versions/paths and resolver checks as JSON
  kct_worker.py prepare JOB.json    build + cache a site's operands and fp32 CPU reference
  kct_worker.py job JOB.json        compile + run one call with the job's entries, check it,
                                    and report the kernel NEFF for neuron-explorer timing

The runner sets NEURON_RT_VISIBLE_CORES, NKI_ENABLE_TRACE_CACHE=0 and a per-job torch-neuronx
NEFF cache (TORCH_NEURONX_NEFF_CACHE_DIR=<outdir>/neff) before starting this process, so the
job compiles fresh and its kernel NEFF is the (largest) NEFF in that directory. Results go to
<outdir>/result.json: {status, err, neff, n_neffs, check, hits, compile_s}.
"""

import glob
import json
import os
import re
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# Order matters: the first pattern family that matches classifies the failure.
# Kernel validation (kernel_assert, NCC_INKI*) and compiler errors raised while lowering the NKI
# call are deterministic results of the config, even though torch-neuronx reports them from the
# dispatch: compile_fail, checked before the runtime patterns.
_VALIDATION = re.compile(r"Kernel validation exception|lower_func failed|NCC_INKI\d+|NCC_I[A-Z]*\d+|kernel_assert|"
                         r"NCC_E[A-Z]*\d+|state buffer|SBUF overflow", re.I)
_INFRA = re.compile(r"NRT_RESOURCE|nrt_init|Logical Neuron Core|not available|device (is )?busy|"
                    r"Failed to allocate.*core|No neuron device|NEURON_RT_VISIBLE_CORES|CUDA|Connection|"
                    r"No space left|Too many open files|Killed", re.I)
_RUN = re.compile(r"\bNRT\b|nrt_execute|NERR|execution (failed|error)|Failed to execute|DMA (error|fault)|"
                  r"hardware error|timed out waiting|SEMAPHORE_ERROR|NRT_EXEC", re.I)
_COMPILE = re.compile(r"neuronx-cc|NCC_[A-Z0-9]+|[Cc]ompil|kernel_assert|AssertionError|SBUF|PSUM|allocat|"
                      r"Tracer|trace|nki\.|IndexError|ValueError|TypeError|KeyError|lowering|MLIR|penguin", re.I)


def classify(text, after_run=False):
    if _VALIDATION.search(text):
        return "compile_fail"
    if _INFRA.search(text):
        return "infra_fail"
    if _RUN.search(text):
        return "run_fail"
    if after_run:
        return "run_fail"
    if _COMPILE.search(text):
        return "compile_fail"
    return "compile_fail"


_CODE = re.compile(r"\bNCC_[A-Z]+[0-9]+\b")
_CACHE_KEY = re.compile(r"cache_key=\S*(\([^\n]*\))?:?[0-9a-f]{0,64}")


def exception_status(exc_name, text, tb, stage):
    """Result status for an exception raised while a job was in ``stage``.

    OverlayMiss means the resolver dropped a config the plugin's legal() accepted. That is
    deterministic for the config, so it is a result (run_fail: the config is not re-planned for
    the key), not infra_fail, which ``run --retry-infra`` would re-queue on every round.
    """
    if exc_name == "OverlayMiss":
        return "run_fail"
    if stage == "build":
        return "infra_fail"
    return classify(text + "\n" + tb[-3000:], after_run=(stage == "check"))


def err_code(text):
    """First NCC_* code in the text (e.g. NCC_IBIR229, NCC_INKI016), else the exception type."""
    m = _CODE.search(text)
    if m:
        return m.group(0)
    m = re.findall(r"^(\w+(?:Error|Exception|Miss))\b", text, re.M)
    return m[-1] if m else None


def err_msg(text):
    """One readable line: the line holding the NCC code, else the last '*Error:' line; the long
    cache_key=... repr torch-neuronx embeds is stripped."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    pick = next((ln for ln in lines if _CODE.search(ln)), None)
    if pick is None:
        errs = [ln for ln in lines if re.match(r"^\w+(Error|Exception|Miss)\b", ln)]
        pick = errs[-1] if errs else (lines[-1] if lines else "")
    pick = _CACHE_KEY.sub("cache_key=<...>", pick)
    m = _CODE.search(pick)
    if m and m.start() > 120:  # keep the code and what follows it
        pick = pick[m.start():]
    return pick[:300]


def _write(outdir, res):
    os.makedirs(outdir, exist_ok=True)
    tmp = os.path.join(outdir, "result.json.tmp")
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1, default=str)
    os.replace(tmp, os.path.join(outdir, "result.json"))


def _kernel_neff(outdir):
    neffs = [p for p in glob.glob(os.path.join(outdir, "neff", "**", "*.neff"), recursive=True)]
    if not neffs:
        return None, 0
    # The kernel is the only (or largest) NEFF the job executes: operands are built and
    # quantized in `prepare`, so no other device graph runs in this process.
    return max(neffs, key=os.path.getsize), len(neffs)


def run_job(payload):
    import plugins

    job, site, outdir = payload["job"], payload["site"], payload["outdir"]
    P = plugins.load(site["plugin"]) if site.get("plugin") else plugins.for_kernel(site["kernel"])
    res = dict(job_id=job["job_id"], status=None, err=None)
    t0 = time.time()
    stage = "build"
    try:
        ctx = P.build(site, payload["cache_dir"])
        res["build_s"] = round(time.time() - t0, 1)
        stage = "call"
        t1 = time.time()
        out = P.call(ctx, job["phase_entries"])
        out = [o.cpu() for o in out]  # materialise (compile + first execution)
        res["compile_s"] = round(time.time() - t1, 1)
        res["hits"] = getattr(ctx, "last_hits", None)
        stage = "check"
        chk = P.check(ctx, out)
        res["check"] = chk
        neff, n = _kernel_neff(outdir)
        res["neff"], res["n_neffs"] = neff, n
        if hasattr(P, "ifmaps"):  # real operands for the profiler (kernels that gather through tables)
            res["ifmaps"] = P.ifmaps(ctx)
        timed = getattr(P, "TIMING", None) == "worker"
        if not chk.get("passed"):
            res["status"], res["err"] = "wrong_output", json.dumps(chk.get("parts", chk), default=str)[:600]
            res["err_code"], res["err_msg"] = "WRONG_OUTPUT", f"cos {chk.get('cos')} euc {chk.get('euc')}"
        elif timed:
            # The plugin times the call itself (its NEFF can't be replayed on generated inputs).
            stage = "time"
            warm = int(payload.get("warmup", 1))
            lats = P.time_call(ctx, job["phase_entries"], int(payload.get("reps", 1)) + warm, warmup=0)
            res["warm_us"], res["latencies"] = [round(x, 3) for x in lats[:warm]], [round(x, 3) for x in lats[warm:]]
            res["status"] = "ok"
        elif not neff:
            res["status"], res["err"] = "infra_fail", "no NEFF in the per-job NEFF cache dir"
        else:
            res["status"] = "ok"
    except Exception as e:  # noqa: BLE001
        tb = traceback.format_exc()
        text = f"{type(e).__name__}: {e}"
        res["status"] = exception_status(type(e).__name__, text, tb, stage)
        if stage == "build" and res["status"] == "infra_fail":
            text = "build: " + text
        full = text + "\n" + tb
        res["err_code"] = err_code(full)
        res["err_msg"] = err_msg(text if _CODE.search(text) else full)
        res["err"] = (text[:300] + " ... " + text[-900:]) if len(text) > 1200 else text
        res["tb"] = tb[-6000:]
        print(tb, file=sys.stderr)
    res["wall_s"] = round(time.time() - t0, 1)
    _write(outdir, res)
    print("RESULT", json.dumps({k: v for k, v in res.items() if k != "tb"}, default=str)[:2000])


def run_prepare(payload):
    import plugins

    site = payload["site"]
    out = os.path.dirname(os.path.abspath(sys.argv[2]))
    P = plugins.load(site["plugin"]) if site.get("plugin") else plugins.for_kernel(site["kernel"])
    t0 = time.time()
    try:
        meta = P.prepare(site, payload["cache_dir"])
        res = dict(status="ok", meta=meta)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        res = dict(status="infra_fail", err=f"{type(e).__name__}: {e}"[-1500:], tb=traceback.format_exc()[-6000:])
    res["wall_s"] = round(time.time() - t0, 1)
    _write(out, res)


def _dist_versions():
    try:
        from importlib.metadata import packages_distributions, version

        pd = packages_distributions()
        return lambda mod: ",".join(f"{d}=={version(d)}" for d in sorted(set(pd.get(mod, []))))
    except Exception:  # noqa: BLE001
        return lambda mod: None


def collect_env():
    """Library versions and paths plus resolver / torchao checks (no device work)."""
    ver = _dist_versions()
    env = {"trace_cache_env": os.environ.get("NKI_ENABLE_TRACE_CACHE"), "python": sys.executable}
    for mod in ("torch", "torch_neuronx", "nki", "nkilib", "torchao", "neuronxcc"):
        try:
            m = __import__(mod)
            env[mod] = dict(path=os.path.dirname(getattr(m, "__file__", "") or ""), version=ver(mod) or
                            getattr(m, "__version__", None))
        except Exception as e:  # noqa: BLE001
            env[mod] = dict(error=f"{type(e).__name__}: {e}"[:300])
    moe = {}
    try:  # nkilib: per-block-size phase configs and TILES_IN_LOAD_K reaching the matmuls
        import inspect

        from nkilib.experimental.moe_mxfp8 import moe_mxfp8_block_matmul_config  # noqa: F401
        from nkilib.experimental.moe_mxfp8.bwd import config as bc
        from nkilib.experimental.moe_mxfp8.fwd import bwmm_fwd_dropless_mxfp8 as fk

        moe["block_configs"] = "phase1_block_configs" in inspect.getsource(bc)
        moe["load_k"] = "TILES_IN_LOAD_K=gu_cfg.TILES_IN_LOAD_K" in inspect.getsource(fk)
        moe["nkilib_msg"] = bc.__file__
    except Exception as e:  # noqa: BLE001
        moe["block_configs"], moe["nkilib_msg"] = False, f"{type(e).__name__}: {e}"[:400]
    try:  # torchtitan-neuron: the experts converter's tuning JSON and its kernel ops
        from torchtitan_neuron.components.quantization import mx_moe
        from torchtitan_neuron.models.common import nki_mxfp8_utils as U

        moe["ntt"] = all(hasattr(U, n) for n in ("read_tuning", "parse_tuning", "mxfp8_moe_fwd", "mxfp8_moe_bwd"))
        moe["tuning_path"] = "tuning_path" in mx_moe.NeuronMXFP8GroupedExpertsConverter.Config.__dataclass_fields__
        moe["ntt_msg"] = U.__file__
    except Exception as e:  # noqa: BLE001  (e.g. an image whose NTT is newer than its nkilib)
        moe["ntt"], moe["ntt_msg"] = False, f"{type(e).__name__}: {e}"[:400]
    env["moe"] = moe
    return env


def main():
    mode = sys.argv[1]
    if mode == "env":
        print(json.dumps(collect_env(), default=str))
        return
    with open(sys.argv[2]) as f:
        payload = json.load(f)
    if mode == "prepare":
        run_prepare(payload)
    elif mode == "job":
        run_job(payload)
    else:
        sys.exit(f"unknown mode {mode}")


if __name__ == "__main__":
    main()
