"""Write failure.json: why a capture failed, in the shape a campaign submission needs.

The campaign controller requires ``failure: {class, message, command}`` (non-empty strings)
on every blocked/failed AgentSubmission. This module fixes the vocabulary of ``class`` for
the profile capability and puts the rest of the evidence where the submission schema
already has room for it: ``payload`` (structured facts), ``artifacts`` (paths) and
``next_actions`` (campaign capability identifiers). See failure_handback.md.

Stdlib only. Written by profile_run.py on every failed run, before it re-raises.
"""
from __future__ import annotations

import json
import shlex
from pathlib import Path

SCHEMA_VERSION = "1.0"

# class -> (submission status, campaign capabilities that can act on it)
#   blocked: the run cannot proceed without a decision or grant from the caller
#   failed:  the attempt itself failed; the cause is diagnosable from its artifacts
FAILURE_CLASSES = {
    "oom": ("blocked", ["parallelism_plan", "compiler_debug"]),
    "compile_failed": ("failed", ["compiler_debug"]),
    "startup_failed": ("failed", ["compiler_debug"]),
    "config_clamped": ("blocked", ["parallelism_plan"]),
    "config_invalid": ("failed", []),
    "precision_mismatch": ("blocked", []),
    "arming_failed": ("blocked", ["profile"]),
    "capture_missing": ("failed", ["profile"]),
    "unclassified": ("failed", []),
}
OOM_STAGES = ("compile", "load", "kv_alloc", "profiler_buffer", "unknown")

# Options the caller can choose from, per OOM stage. Each one changes the compiled graph or
# the operating point, which is why the profiling specialist reports them instead of
# applying them.
OOM_OPTIONS = {
    "compile": ["max_num_seqs", "max_model_len", "max_num_batched_tokens", "tensor_parallel_size"],
    "load": ["tensor_parallel_size", "gpu_memory_utilization", "kv_cache_dtype"],
    "kv_alloc": ["gpu_memory_utilization", "num_gpu_blocks_override", "max_num_seqs",
                 "max_model_len", "kv_cache_dtype"],
    "profiler_buffer": ["gpu_memory_utilization", "num_gpu_blocks_override", "max_num_seqs"],
    "unknown": ["gpu_memory_utilization", "max_num_seqs", "tensor_parallel_size"],
}
_ARTIFACT_NAMES = ("run_spec.json", "capabilities.json", "precision.json", "measurement.json",
                   "capture.json", "effective_serve.json", "decode_isolation.json")


def serve_command(cfg: dict) -> str:
    """The exact launch command, or the serve_config itself when no argv can be derived."""
    try:
        from profile_config import build_serve_argv
        return shlex.join(build_serve_argv(cfg["SERVE_CONFIG"]))
    except Exception as error:  # an invalid serve_config is itself a reportable failure
        return f"vllm serve (argv not derivable: {error}); serve_config=" + json.dumps(
            cfg.get("SERVE_CONFIG", {}), sort_keys=True)


def build_record(cfg: dict, failure_class: str, message: str, *, oom_stage=None,
                 error_excerpt=(), memory_evidence=None, tried=(), details=None) -> dict:
    if failure_class not in FAILURE_CLASSES:
        raise ValueError(f"unknown failure class {failure_class!r}; use one of {sorted(FAILURE_CLASSES)}")
    if failure_class == "oom" and oom_stage not in OOM_STAGES:
        raise ValueError(f"oom failures need oom_stage in {OOM_STAGES}")
    status, next_actions = FAILURE_CLASSES[failure_class]
    profile_dir = Path(cfg["PROFILE_DIR"])
    artifacts = [str(profile_dir / name) for name in _ARTIFACT_NAMES if (profile_dir / name).is_file()]
    if Path(cfg.get("SERVE_LOG", "")).is_file():
        artifacts.insert(0, cfg["SERVE_LOG"])
    payload = {
        "failure_kind": failure_class,
        "oom_stage": oom_stage,
        "error_excerpt": list(error_excerpt),
        "memory_evidence": memory_evidence or {},
        "tried": list(tried),
        "options": OOM_OPTIONS.get(oom_stage, []) if failure_class == "oom" else [],
        "phase": cfg.get("phase"),
        "decode_mode": cfg.get("DECODE_MODE"),
    }
    if details:
        payload["details"] = details
    return {
        "schema_version": SCHEMA_VERSION,
        "attempt_id": cfg.get("ATTEMPT_ID"),
        "run_name": cfg.get("run_name"),
        "status": status,
        "failure": {"class": failure_class, "message": message or failure_class,
                    "command": serve_command(cfg)},
        # The launched serve_config, NOT the campaign's requested_config: a submission copies
        # requested_config from task.inputs.config, and admission rejects any other value.
        "serve_config": cfg.get("SERVE_CONFIG", {}),
        "payload": payload,
        "artifacts": artifacts,
        "next_actions": list(next_actions),
    }


def write_record(cfg: dict, record: dict) -> Path:
    path = Path(cfg["PROFILE_DIR"]) / "failure.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n")
    return path


def clear_record(cfg: dict) -> None:
    (Path(cfg["PROFILE_DIR"]) / "failure.json").unlink(missing_ok=True)
