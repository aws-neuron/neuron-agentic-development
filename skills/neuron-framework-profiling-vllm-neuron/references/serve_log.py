"""Read a vllm-neuron serve log: why a launch or capture failed, and what config actually ran.

Stdlib only; copied to the Trainium host with the rest of references/. Both readers are
deliberately conservative. A failure signature that is not listed here classifies as
nothing (the caller then reports the failure as unclassified rather than guessing), and an
effective-config line that is missing is reported as unverified rather than as a mismatch:
log wording changes across vllm / vllm-neuron releases, and an absent line is not evidence
that the config changed.
"""
from __future__ import annotations

import re

# Ordered: the first matching signature wins. Profiler-buffer OOM is checked first because
# its log lines also contain the generic "Allocation Failure" text, and it is the one OOM the
# profiling specialist can fix without touching the serving config.
OOM_SIGNATURES = (
    ("profiler_buffer", (
        r"usage: profiler buffers",
        r"nrt_profile_notification_subscribe_nc failed",
        r"Failed to start profiler.*Allocation Failure",
    )),
    ("compile", (
        r"NCC_EOOM\d+",
    )),
    ("load", (
        r"Could not load the model status=4 message=Allocation Failure",
    )),
    ("kv_alloc", (
        r"No available memory for the cache blocks",
        r"larger than the maximum number of tokens that can be stored in KV cache",
    )),
    ("unknown", (
        r"status=4 message=Allocation Failure",
        r"Failed to allocate [0-9.]+ ?[KMG]B",
        r"[Oo]ut of memory",
    )),
)
# Any other neuronx-cc error code, e.g. [NCC_ELUR015] (instruction count over the limit).
COMPILE_SIGNATURES = (
    r"\[NCC_[A-Z]{4}\d{3}\]",
)
EXCERPT_LINES = 5
EXCERPT_WIDTH = 400


def _excerpt(text: str, pattern: str) -> list:
    """Distinct matching lines, verbatim but truncated, so a report stays readable."""
    lines = []
    for line in text.splitlines():
        if re.search(pattern, line):
            line = line.strip()[:EXCERPT_WIDTH]
            if line not in lines:
                lines.append(line)
            if len(lines) == EXCERPT_LINES:
                break
    return lines


def _memory_evidence(text: str, stage: str) -> dict:
    evidence = {}
    peak = re.search(r"Maximum peak HBM usage of ([0-9.]+) ?GB exceeds HBM limit of ([0-9.]+) ?GB", text)
    if peak:
        evidence.update(peak_gb=float(peak.group(1)), limit_gb=float(peak.group(2)))
    request = re.search(r"Failed to allocate ([0-9.]+) ?([KMG]B) \(usage: ([^)]+)\)", text)
    if request:
        evidence["failed_request"] = f"{request.group(1)} {request.group(2)} ({request.group(3)})"
    if stage == "profiler_buffer":
        evidence["profiler_need_per_core"] = "~3.4 GB pool + ~128 MB notification buffer per profiled core"
    return evidence


def classify_failure(text: str):
    """Return the first known failure signature in ``text``, or None.

    ``{"failure_class": "oom" | "compile_failed", "oom_stage": str | None,
    "signature": pattern, "error_excerpt": [lines], "memory_evidence": {...}}``
    """
    for stage, patterns in OOM_SIGNATURES:
        for pattern in patterns:
            if re.search(pattern, text):
                return {
                    "failure_class": "oom", "oom_stage": stage, "signature": pattern,
                    "error_excerpt": _excerpt(text, pattern),
                    "memory_evidence": _memory_evidence(text, stage),
                }
    for pattern in COMPILE_SIGNATURES:
        if re.search(pattern, text):
            return {
                "failure_class": "compile_failed", "oom_stage": None, "signature": pattern,
                "error_excerpt": _excerpt(text, pattern), "memory_evidence": {},
            }
    return None


def _int(value: str) -> int:
    return int(value.replace(",", ""))


def effective_serve(text: str) -> dict:
    """The serving values the engine reports it is actually using.

    Fields are present only when their log line is. Sources (vllm 0.27 / vllm-neuron):
      * engine:  "Initializing a V1 LLM engine ... with config: ... max_seq_len=N,
                 ... tensor_parallel_size=N, ... data_parallel_size=N, ... kv_cache_dtype=X,"
      * runner:  "Initialized NeuronModelRunner with config: max_num_reqs=N, ...
                 max_model_len=N, ..."
      * cap:     "max_num_seqs (A) exceeds worst-case KV cache capacity (B concurrent
                 requests ...). Effective concurrency will be capped at B ..."
      * kv:      "GPU KV cache size: N tokens"
    """
    observed = {}
    engine = re.search(r"with config: (.*)", text)
    if engine:
        line = engine.group(1)
        for key in ("max_seq_len", "tensor_parallel_size", "data_parallel_size"):
            match = re.search(rf"\b{key}=(\d+)", line)
            if match:
                observed[key] = int(match.group(1))
        match = re.search(r"\bkv_cache_dtype=([\w.]+)", line)
        if match:
            observed["kv_cache_dtype"] = match.group(1)
    runner = re.search(r"Initialized NeuronModelRunner with config: (.*)", text)
    if runner:
        for key in ("max_num_reqs", "max_model_len"):
            match = re.search(rf"\b{key}=(\d+)", runner.group(1))
            if match:
                observed[f"runner_{key}"] = int(match.group(1))
    cap = re.search(r"max_num_seqs \((\d+)\) exceeds worst-case KV cache capacity \((\d+) concurrent", text)
    if cap:
        observed["kv_concurrency_cap"] = {"max_num_seqs": int(cap.group(1)), "capped_at": int(cap.group(2))}
    kv = re.search(r"KV cache size: ([\d,]+) tokens", text)
    if kv:
        observed["kv_cache_tokens"] = _int(kv.group(1))
    return observed


def compare_effective(serve_config: dict, workload_concurrency: int, observed: dict) -> dict:
    """Compare requested vs observed. ``problems`` mean the requested operating point did not
    run; ``warnings`` are recorded but do not change this workload's operating point."""
    problems, warnings, unverified = [], [], []

    def check(name: str, requested, key: str) -> None:
        if requested is None:
            return
        if key not in observed:
            unverified.append(name)
        elif observed[key] != requested:
            problems.append(f"{name}: requested {requested}, engine reports {observed[key]}")

    check("max_model_len", serve_config.get("max_model_len"), "max_seq_len")
    check("max_model_len (model runner)", serve_config.get("max_model_len"), "runner_max_model_len")
    check("tensor_parallel_size", serve_config.get("tensor_parallel_size"), "tensor_parallel_size")
    check("data_parallel_size", serve_config.get("data_parallel_size"), "data_parallel_size")
    check("max_num_seqs (model runner max_num_reqs)", serve_config.get("max_num_seqs"), "runner_max_num_reqs")

    cap = observed.get("kv_concurrency_cap")
    if cap:
        message = (f"KV cache capacity caps concurrency at {cap['capped_at']} "
                   f"(max_num_seqs={cap['max_num_seqs']})")
        if workload_concurrency and cap["capped_at"] < workload_concurrency:
            problems.append(f"{message}, below the requested concurrency {workload_concurrency}: "
                            "the requested operating point cannot be served")
        else:
            warnings.append(f"{message}; the requested concurrency {workload_concurrency} still fits")
    return {"problems": problems, "warnings": warnings, "unverified": unverified}
