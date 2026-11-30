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
        if not chk.get("passed"):
            res["status"], res["err"] = "wrong_output", json.dumps(chk.get("parts", chk), default=str)[:600]
            res["err_code"], res["err_msg"] = "WRONG_OUTPUT", f"cos {chk.get('cos')} euc {chk.get('euc')}"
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


def _owning_dist(path):
    """name==version of the installed distribution that ships the file at path, or None.

    packages_distributions() maps a top-level name to every dist that ever claimed it: on images whose
    nkilib ships inside neuronx-cc it reports neuronx-cc even after an nki-library wheel shadows it."""
    try:
        from importlib.metadata import distributions

        path = os.path.realpath(path)
        for d in distributions():
            for f in d.files or []:
                if str(f).endswith("__init__.py") and os.path.realpath(d.locate_file(f)) == path:
                    return f"{d.metadata['Name']}=={d.version}"
    except Exception:  # noqa: BLE001
        pass
    return None


def collect_env():
    """Library versions and paths plus resolver / torchao checks (no device work)."""
    ver = _dist_versions()
    env = {"trace_cache_env": os.environ.get("NKI_ENABLE_TRACE_CACHE"), "python": sys.executable}
    for mod in ("torch", "torch_neuronx", "nki", "nkilib", "torchao", "neuronxcc"):
        try:
            m = __import__(mod)
            f = getattr(m, "__file__", "") or ""
            env[mod] = dict(path=os.path.dirname(f), version=(_owning_dist(f) if f and mod == "nkilib" else None)
                            or ver(mod) or getattr(m, "__version__", None))
        except Exception as e:  # noqa: BLE001
            env[mod] = dict(error=f"{type(e).__name__}: {e}"[:300])
    try:
        from nkilib.experimental.matmul_mxfp8 import matmul_mxfp8_tuning as T

        t = T.resolve_matmul_mxfp8_configs((8192, 5120), (2560, 5120), lhs_is_swizzled=False, rhs_is_swizzled=False,
                                          fast_dma_transpose=True, run_with_lnc2=True)
        _, key, _ = T._resolve_call((8192, 5120), (2560, 5120), [], False, lhs_is_swizzled=False,
                                    rhs_is_swizzled=False, fast_dma_transpose=True)
        env["resolver"] = dict(ok=True, path=T.__file__, dump_hook=hasattr(T, "_dump_call"),
                               msg=f"{T.__file__}: 8192x5120x2560 wrapX fast-DMA -> {key} (miss -> {t})")
    except Exception as e:  # noqa: BLE001
        env["resolver"] = dict(ok=False, msg=f"{type(e).__name__}: {e}"[:500])
    try:
        import torch
        import torch_neuronx  # noqa: F401
        import torchao.prototype.mx_formats.kernels as K

        def _takes_tuned_configs(name):  # torchao's NKI ops pass the tuned file through a tuned_configs argument
            try:
                return "tuned_configs" in [x.name for x in getattr(torch.ops.neuron, name).default._schema.arguments]
            except Exception:  # noqa: BLE001
                return False

        tops = dict(tuned_plumbing=_takes_tuned_configs("fused_quantize_mx_scaled_mm_nki")
                    and hasattr(K, "wrap_nki_with_tuned_configs"), msg=K.__file__)
        try:
            op = torch.ops.neuron.quantize_mx_nki
            tops["quantize_mx_nki"] = True
            tops["k_by_f"] = "k_by_f" in [x.name for x in op.default._schema.arguments]
        except Exception:  # noqa: BLE001
            tops["quantize_mx_nki"] = False
        for name in ("fused_quantize_mx_scaled_mm_nki", "prequantized_mx_scaled_mm_nki",
                     "fused_quantize_mx_linear_backward_nki", "prequantized_mx_linear_backward_nki"):
            tops[name] = hasattr(torch.ops.neuron, name)
        try:
            from torchao.prototype.mx_formats import neuron_mxfp8  # noqa: F401

            tops["neuron_mxfp8"] = True
        except ImportError:
            tops["neuron_mxfp8"] = False
        env["torchao_ops"] = tops
    except Exception as e:  # noqa: BLE001
        env["torchao_ops"] = dict(msg=f"{type(e).__name__}: {e}"[:500])
    try:  # the training framework's override (--mxfp8_matmul_configs) lands in this hook
        import torchtitan
        from torchtitan.components.quantization import mx as TMX

        env["torchtitan"] = dict(path=os.path.dirname(torchtitan.__file__ or ""),
                                 version=ver("torchtitan") or getattr(torchtitan, "__version__", None),
                                 tuned_hook=hasattr(TMX, "set_mxfp8_tuned_configs"))
    except Exception as e:  # noqa: BLE001
        env["torchtitan"] = dict(error=f"{type(e).__name__}: {e}"[:300])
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
