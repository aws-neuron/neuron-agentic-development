#!/usr/bin/env python3
"""Pure checks for one serve-mode capture: right NEFF, complete and warm executions.

Three questions decide whether a capture can be used for timing. A capture with nonempty
files can still fail each one, so validate_capture's file check does not answer them:

1. Did the profiler record the TARGET graph? On a live server `/start_profile` arms on
   the next `execute_model` call, whichever NEFF that is. Bracketing a live request on a
   multi-node decode server once recorded a barrier NEFF and no decode round. The
   NEFF hashes in `trace_info.pb` answer this before ingest.
   (`target_neff_matches`)
   `trace_info.pb` names a NEFF by md5(neff[1024:]), the hash after the 1024-byte
   header. The compile cache, `neffs/` and the serve log name it by its cache key, which
   is a different hash. `neff_module_hash` converts a NEFF file to the trace name.
2. Is each recorded execution complete? Under async scheduling the profiler starts and
   stops while an execution is in flight, so the first and last recorded executions can
   be partial. Measured on gemma4 TP16 decode: 2.24 M and 0.66 M instructions against
   2.74 M for a complete round. The INSTRUCTION profiler buffer also ends the trace inside
   an execution once it holds 2^23 instructions (default size). A gemma4 TP16 prefill
   execution has 8.86 M, so a default-buffer prefill capture holds no complete execution:
   its one execution (8,388,571 instructions, 694.7 ms against 735.0 ms) is the largest in
   the capture, and only the capacity or span test catches it.
   (`cold_capture_verdict`, verdict "truncated")
3. Is each recorded execution warm? The first execution after arming can carry the
   launch barrier and cold collectives. Measured on a 2-node decode gigakernel:
   a 72 ms launch barrier and 9-13 ms AllGathers made a 180 ms round, against ~67 ms
   steady. This needs per-op durations, so it runs after ingest.
   (`cold_capture_verdict`)

No dependencies beyond the standard library. The analysis skill imports this module
from here, so both skills apply the same thresholds.
"""
from __future__ import annotations

import hashlib
import math
import statistics
from pathlib import Path
from typing import Iterable, Optional, Sequence

# A NEFF hash shorter than this is too ambiguous to match on a prefix.
MIN_HASH_PREFIX = 8
# An op at or above this multiple of its class median is a cold or skew signature.
COLD_OP_RATIO = 10.0
# A device round more than (1 + this) times the server round is not a steady round.
ROUND_TOLERANCE = 0.5
# Only the first few ops of a round carry the launch barrier.
FIRST_OPS = 3
# An execution with fewer than (1 - this) times the most instructions of any execution
# in the capture is partial.
SHORT_TOL = 0.02
# Without instruction counts, an execution shorter than (1 - this) times the server round
# (else the median device round) is partial.
SHORT_ROUND_TOL = 0.25
# A timing capture needs at least this many accepted executions (the CcOp lower bound).
MIN_ACCEPTED = 2
# The INSTRUCTION profiler buffer holds this many instructions per MB of
# NEURON_RT_PROFILE_BUF_INSTRUCTION_MB, per profiled core. Measured: the default holds 2^23
# (8,388,4xx-8,388,5xx recorded in five captures), 512 MB holds 2^25.
INSTRUCTIONS_PER_MB = 1 << 16
DEFAULT_INSTRUCTION_BUF_MB = 128
# A capture whose instruction total is within this fraction of the capacity filled it.
CAPACITY_TOL = 0.001
# An execution whose device span is shorter than (1 - this) times its runtime span
# (ExecutionInfo or nc_exec_running) is partial.
SPAN_TOL = 0.02
# trace_info.pb hashes the NEFF bytes after this header.
NEFF_HEADER_BYTES = 1024


def neff_module_hash(neff_path) -> str:
    """The hash trace_info.pb records for this NEFF: md5 of the bytes after the header."""
    data = Path(neff_path).read_bytes()
    return hashlib.md5(data[NEFF_HEADER_BYTES:]).hexdigest()


def _target_stem(target: str) -> str:
    return Path(target).name.lower().removeprefix("graph_").removesuffix(".neff")


def target_hashes(target: Optional[str], neff_dir=None) -> list:
    """Every hash that names the target NEFF in a trace.

    target: a hash in either form, or the path of the target NEFF file.
    neff_dir: the capture's `neffs/` directory (nested `xx/yy/<hash>.neff`). A NEFF there
      whose file name matches a cache-key target adds its module hash.
    """
    if not target:
        return []
    if Path(target).is_file():
        return [neff_module_hash(target)]
    t = _target_stem(target)
    if len(t) < MIN_HASH_PREFIX:
        raise ValueError(f"target NEFF hash {target!r} is shorter than {MIN_HASH_PREFIX} hex chars")
    found = [t]
    if neff_dir and Path(neff_dir).is_dir():
        for path in sorted(Path(neff_dir).rglob("*.neff")):
            stem = _target_stem(path.name)
            n = min(len(stem), len(t))
            if n >= MIN_HASH_PREFIX and stem[:n] == t[:n]:
                found.append(neff_module_hash(path))
    return found


def target_neff_matches(hashes: Iterable[str], target: Optional[str],
                        neff_dir=None) -> Optional[bool]:
    """True if any captured hash names the target NEFF.

    None when there is no target or nothing was captured. Hashes are compared on a common
    prefix of at least MIN_HASH_PREFIX hex characters, because trace_info.pb, `neffs/` and
    the serve log can each print a different length of the same hash. See target_hashes
    for the accepted target forms.
    """
    hashes = [h.lower() for h in hashes]
    targets = target_hashes(target, neff_dir)
    if not targets or not hashes:
        return None
    for t in targets:
        for h in hashes:
            n = min(len(h), len(t))
            if n >= MIN_HASH_PREFIX and h[:n] == t[:n]:
                return True
    return False


def instruction_capacity(buffer_env: Optional[dict] = None) -> int:
    """Instructions the INSTRUCTION profiler buffer holds per profiled core.

    buffer_env: the server's NEURON_RT_PROFILE_BUF_* settings (manifest.json
      `capture_context.profiler_buffer_env`), not the analysing shell's environment.
    """
    mb = (buffer_env or {}).get("NEURON_RT_PROFILE_BUF_INSTRUCTION_MB")
    mb = int(mb) if mb not in (None, "", "unknown") else DEFAULT_INSTRUCTION_BUF_MB
    return mb * INSTRUCTIONS_PER_MB


def cold_capture_verdict(
    execs: Sequence[dict],
    server_round_ms: Optional[float] = None,
    ratio: float = COLD_OP_RATIO,
    round_tol: float = ROUND_TOLERANCE,
    first_ops: int = FIRST_OPS,
    short_tol: float = SHORT_TOL,
    min_accepted: int = MIN_ACCEPTED,
    buffer_env: Optional[dict] = None,
    capture_instructions: Optional[int] = None,
    system_only: bool = False,
    expected_instructions: Optional[int] = None,
) -> dict:
    """Classify each recorded execution as accept, suspect, cold or truncated.

    execs: one dict per execution of the target NEFF, in time order:
        {"device_ms": float, "ops": [(op_key, ms), ...], "instructions": int,
         "exec_span_ms": float}
      `instructions` is the execution's instruction count. It is optional, but it is the
      reliable test for a partial execution. Without it, only an execution far shorter
      than the server round (else the median round) is marked "truncated".
      `exec_span_ms` (optional) is the runtime's own span for the same execution
      (`ExecutionInfo` end - start, or the matching `nc_exec_running`). A device span
      shorter than that is partial even when it is the largest execution in the capture.
      A NaN span (the runtime did not record the end; measured on a `max_iterations=1`
      cut), or no span while other executions have one, leaves the execution "suspect".
      `ops` lists that execution's collectives and barriers in start order. `op_key` is a
      class such as "AllGather/w2" or "BARRIER". Each op is compared with the median of its
      own class over the whole capture, so a slow but normal class is not flagged. Pass
      every op of the round, not a sample: the class median is only robust when most of
      the class is warm (a gigakernel round has tens of ops per class).
    server_round_ms: the server-side round time for the same workload (client ITL or the
      engine's per-step log). Optional, but without it no execution is marked "cold".
    buffer_env, capture_instructions: when the capture's instruction total (every NEFF in
      it; default: the sum over `execs`) fills the INSTRUCTION buffer
      (`instruction_capacity(buffer_env)`), the buffer ended the trace inside the last
      execution, which is then "truncated".
    expected_instructions: the instruction count of a complete execution of this NEFF
      (from another capture). Without it the reference is the largest count in this
      capture, which a capture holding only cut executions cannot provide.
    system_only: rounds from the system trace (`nc_exec_running`), with no instruction
      counts. The first and last rounds of the window carry profiler start and stop
      overhead (measured +19 and +11 ms on a 1209 ms round), so they are "suspect".

    An execution is:
      * "truncated": fewer than (1 - short_tol) x `expected_instructions` (else the most
        instructions of any execution); the last execution of a capture that filled the
        INSTRUCTION buffer; a device span below (1 - SPAN_TOL) x its `exec_span_ms`; or,
        when no execution is known complete (no span and no expected count confirms one),
        a device round below (1 - SHORT_ROUND_TOL) x server_round_ms (else the median).
        The profiler cut it. Reject it.
      * "cold": op signature (one of its first `first_ops` ops >= ratio x class
        median) and its device round > (1 + round_tol) x server_round_ms. Reject it.
      * "suspect": exactly one of those two holds; its span is NaN or missing (see
        `exec_span_ms`); or it is the only execution and nothing (span, expected count,
        server round) proves it complete. Report it separately and do not use it as the
        steady-state step.
      * "accept": none of these holds.

    `usable_for_timing` needs at least `min_accepted` accepted executions.
    """
    by_class: dict = {}
    for e in execs:
        for key, ms in e.get("ops", []):
            by_class.setdefault(key, []).append(float(ms))
    medians = {k: statistics.median(v) for k, v in by_class.items() if v}
    counts = [int(e["instructions"]) for e in execs if e.get("instructions")]
    full_count = int(expected_instructions or 0) or (max(counts) if counts else 0)

    def span_of(e):
        span = e.get("exec_span_ms")
        return float(span) if span is not None and not math.isnan(float(span)) \
            and float(span) > 0 else None

    any_span = any(span_of(e) for e in execs)

    def span_missing(e):
        # NaN: the runtime listed the execution but recorded no end. None (not passed):
        # missing only when other executions have a span.
        raw = e.get("exec_span_ms")
        return span_of(e) is None and (raw is not None or any_span)

    # Known complete: its runtime span confirms it, or it matches a given complete count.
    known_complete = any(
        (span_of(e) and float(e["device_ms"]) >= (1.0 - SPAN_TOL) * span_of(e))
        or (expected_instructions and e.get("instructions")
            and int(e["instructions"]) >= (1.0 - short_tol) * int(expected_instructions))
        for e in execs)
    ref_ms = float(server_round_ms) if server_round_ms else (
        statistics.median(float(e["device_ms"]) for e in execs) if execs else 0.0)
    capacity = instruction_capacity(buffer_env)
    total = capture_instructions if capture_instructions is not None else sum(counts)
    buffer_full = bool(total) and total >= (1.0 - CAPACITY_TOL) * capacity
    # One execution with no reference: its own count is the "complete" count and its own
    # round the median, so no rule above can see a cut. Measured: a max_iterations=1 cut
    # (3.68 M of 8.86 M instructions) passed as accept when the caller gave nothing.
    lone_unproven = len(execs) == 1 and not known_complete and not server_round_ms

    rows = []
    for i, e in enumerate(execs):
        reasons = []
        short = False
        if full_count and e.get("instructions"):
            if int(e["instructions"]) < (1.0 - short_tol) * full_count:
                short = True
                reasons.append(f"{int(e['instructions'])} instructions < {1 - short_tol:g}x "
                               f"the complete round's {full_count}")
        if (not short and not known_complete
                and float(e["device_ms"]) < (1.0 - SHORT_ROUND_TOL) * ref_ms):
            short = True
            reasons.append(f"device round {float(e['device_ms']):.1f} ms < "
                           f"{1 - SHORT_ROUND_TOL:g}x reference round {ref_ms:.1f} ms")
        if buffer_full and i == len(execs) - 1:
            short = True
            reasons.append(f"capture holds {total} instructions, the INSTRUCTION buffer's "
                           f"{capacity}: the buffer ended the trace in this execution")
        span = span_of(e)
        if span and float(e["device_ms"]) < (1.0 - SPAN_TOL) * span:
            short = True
            reasons.append(f"device span {float(e['device_ms']):.1f} ms < {1 - SPAN_TOL:g}x "
                           f"the runtime's {span:.1f} ms for this execution")
        elif span_missing(e):
            reasons.append("no runtime span for this execution (ExecutionInfo start/end "
                           "missing or NaN): completeness unproven; pass the matching "
                           "nc_exec_running duration")
        if system_only and i in (0, len(execs) - 1):
            reasons.append("first or last round of the window (profiler start/stop overhead)")
        if lone_unproven and not short:
            reasons.append("a single execution with nothing to prove it complete: pass "
                           "exec_span_ms, expected_instructions or server_round_ms")
        for key, ms in list(e.get("ops", []))[:first_ops]:
            med = medians.get(key, 0.0)
            if med > 0 and float(ms) >= ratio * med:
                reasons.append(f"{key} {float(ms):.3f} ms >= {ratio:g}x median {med:.3f} ms")
        signature = bool(reasons)
        far = False
        if server_round_ms:
            dev = float(e["device_ms"])
            if dev > (1.0 + round_tol) * float(server_round_ms):
                far = True
                reasons.append(f"device round {dev:.1f} ms > {1 + round_tol:g}x server round "
                               f"{float(server_round_ms):.1f} ms")
        if short:
            verdict = "truncated"
        elif system_only and i in (0, len(execs) - 1):
            verdict = "suspect"
        elif signature and far:
            verdict = "cold"
        else:
            verdict = "suspect" if (signature or far) else "accept"
        rows.append({"index": i, "device_ms": float(e["device_ms"]), "verdict": verdict,
                     "reasons": reasons})
    accepted = [r["index"] for r in rows if r["verdict"] == "accept"]
    return {
        "thresholds": {"ratio": ratio, "round_tol": round_tol, "first_ops": first_ops,
                       "short_tol": short_tol, "min_accepted": min_accepted,
                       "server_round_ms": server_round_ms,
                       "instruction_capacity": capacity, "capture_instructions": total,
                       "expected_instructions": expected_instructions},
        "executions": rows,
        "accepted": accepted,
        "usable_for_timing": len(accepted) >= min_accepted,
    }


if __name__ == "__main__":  # tiny self-demo, no device needed
    import json

    demo = [
        {"device_ms": 180.0, "ops": [("BARRIER", 72.0), ("AllGather/w2", 11.0)]},
        {"device_ms": 67.5, "ops": [("BARRIER", 0.4), ("AllGather/w2", 0.05)]},
        {"device_ms": 66.9, "ops": [("BARRIER", 0.3), ("AllGather/w2", 0.04)]},
    ]
    print(json.dumps(cold_capture_verdict(demo, server_round_ms=75.0), indent=2))
