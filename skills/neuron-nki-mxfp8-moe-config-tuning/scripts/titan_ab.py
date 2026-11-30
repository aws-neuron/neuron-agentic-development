#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Summarise torchtitan A/B runs from their titan.log: step time, MFU, loss and the MoE tuning in use.

torchtitan logs one line per step (``step: N  loss: ...  mfu: ...%``) with a timestamp, but no step
time. The step time here is the mean of the deltas between consecutive ``step:`` timestamps over
steps FIRST..LAST (default 10..20, i.e. 11 intervals); sd is the sd of those intervals. MFU is the
mean of ``mfu:`` over the same steps.

    python titan_ab.py run.log [--baseline b1.log b2.log] [--first 10 --last 20] [--json]

With baselines, it also prints the change vs their mean, and the loss of steps 1-3 relative to the
first baseline.

Steps count from the run's first logged step: a run resumed from a checkpoint that logs steps 2001..2050
reads as steps 1..50, so the defaults measure the same part of every run.
"""

import argparse
import datetime
import json
import re
import statistics
import sys

ANSI = re.compile(r"\x1b\[[0-9;]*m")
STEP = re.compile(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}).*?step:\s*(\d+)\s.*?loss:\s*([-\d.eE+naif]+)")
MFU = re.compile(r"mfu:\s*([\d.]+)%")
# torchtitan-neuron's experts converter and kernel ops (nki_mxfp8_utils._report_tuning)
TUNED_BY = re.compile(r"Converted the NKI MoE experts to (\S+) MXFP8 kernels(?:, tuned by (\S+))?")
USED = re.compile(r"MXFP8 MoE (forward|backward)\.(\w+)_block_configs: blocks run \[([\d, ]*)\] rows; tuned entries used: \[([\d, ]*)\]")
UNUSED = re.compile(r"MXFP8 MoE (forward|backward)\.(\w+)_block_configs: no block runs \[([\d, ]*)\]")


def parse(path, first=10, last=20):
    steps, hits, linears, unused = {}, {}, None, set()
    with open(path, errors="replace") as f:
        for raw in f:
            line = ANSI.sub("", raw)
            m = STEP.search(line)
            if m:
                ts = datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S,%f").timestamp()
                mfu = MFU.search(line)
                steps[int(m.group(2))] = dict(ts=ts, loss=float(m.group(3)), mfu=float(mfu.group(1)) if mfu else None)
            m = TUNED_BY.search(line)
            if m:
                linears = dict(scheme=m.group(1), json=m.group(2))
            for d, ph, _, used in USED.findall(line):
                for size in filter(None, (x.strip() for x in used.split(","))):
                    hits[f"{d}.{ph}@{size}"] = True
            for d, ph, sizes in UNUSED.findall(line):
                for size in filter(None, (x.strip() for x in sizes.split(","))):
                    unused.add(f"{d}.{ph}@{size}")
                    hits.setdefault(f"{d}.{ph}@{size}", False)
    if steps:
        off = min(steps) - 1  # resumed runs: step min(steps) is this run's step 1
        steps = {s - off: v for s, v in steps.items()}
    deltas = [steps[s]["ts"] - steps[s - 1]["ts"] for s in range(first, last + 1) if s in steps and s - 1 in steps]
    mfus = [steps[s]["mfu"] for s in range(first, last + 1) if s in steps and steps[s]["mfu"] is not None]
    return dict(
        log=path,
        step_s=statistics.mean(deltas) if deltas else None,
        sd_s=statistics.stdev(deltas) if len(deltas) > 1 else None,
        intervals=len(deltas),
        mfu=statistics.mean(mfus) if mfus else None,
        loss=[steps[s]["loss"] for s in (1, 2, 3) if s in steps],
        last_step=max(steps) if steps else None,
        hit=sorted(k for k, v in hits.items() if v),
        miss=sorted(k for k, v in hits.items() if not v),
        tuned_linears=linears,
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", help="titan.log of each run to summarise")
    ap.add_argument("--baseline", nargs="*", default=[], help="titan.log of the bracketing baseline runs")
    ap.add_argument("--first", type=int, default=10)
    ap.add_argument("--last", type=int, default=20)
    ap.add_argument("--json", action="store_true", help="print one JSON object per run")
    a = ap.parse_args(argv)
    base = [parse(p, a.first, a.last) for p in a.baseline]
    base_steps = [b["step_s"] for b in base if b["step_s"]]
    base_step = statistics.mean(base_steps) if base_steps else None
    for r in base + [parse(p, a.first, a.last) for p in a.logs]:
        r["baseline"] = r["log"] in a.baseline
        if base_step and r["step_s"]:
            r["vs_baseline"] = r["step_s"] / base_step - 1
        if base and base[0]["loss"] and r["loss"]:
            r["loss_rel"] = [abs(x - y) / abs(y) if y else None for x, y in zip(r["loss"], base[0]["loss"])]
        if a.json:
            print(json.dumps(r))
            continue
        if r["step_s"] is None:
            print(f"{r['log']}: fewer than 2 steps in {a.first}..{a.last} (last step {r['last_step']})")
            continue
        tag = "baseline " if r["baseline"] else ""
        vs = f"  {r['vs_baseline'] * 100:+.1f}% vs baseline mean" if "vs_baseline" in r else ""
        mfu = f"{r['mfu']:.2f}%" if r["mfu"] is not None else "n/a"
        sd = f"{r['sd_s']:.4f}" if r["sd_s"] is not None else "n/a"
        print(f"{tag}{r['log']}: step {r['step_s']:.4f} s (sd {sd}, {r['intervals']} intervals)  "
              f"MFU {mfu}{vs}")
        loss = "/".join(f"{x:.5f}" for x in r["loss"])
        rel = ("  rel to baseline " + "/".join(f"{x:.1e}" for x in r["loss_rel"] if x is not None)) if r.get("loss_rel") else ""
        print(f"    loss[1-3] {loss}{rel}")
        tl = r["tuned_linears"]
        print(f"    MoE experts: {tl['scheme']} MXFP8, tuned by {tl['json'] or 'nothing (defaults)'}" if tl
              else "    MoE experts: no 'Converted the NKI MoE experts' line")
        print(f"    tuned phase entries used: {' '.join(r['hit']) or '-'}; never used: {' '.join(r['miss']) or '-'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
