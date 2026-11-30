#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where a training step's device time goes, from a neuron-explorer parquet export.

    python step_profile.py execs <parquet dir> [--top 12]
    python step_profile.py cc <parquet dir> [--graphs 2]
    python step_profile.py timeline <parquet dir> <execution_index> [...] [--bucket-us 5]

<dir> is the ``--output-file`` of ``neuron-explorer view -d <session> --output-format parquet``
(its single ``*_session_*`` sub-directory is found automatically).

- ``execs``: every NEFF execution of the profiled step, grouped by NEFF: the fwd/bwd graphs and,
  just as important, the small graphs the step runs eagerly between them (e.g. ChunkedLossWrapper's
  per-chunk lm_head all-gather / reduce-scatter under SimpleFSDP).
- ``cc``: collectives (CcOp) per graph execution: operation, group size, dtype, count, time, bytes and
  median bus bandwidth. Expert-parallel all-to-all-v shows up as ALLTOALL_V over the EP group.
- ``timeline``: exclusive attribution of one execution. Instructions (no NOP / semaphore waits) are
  categorized by NKI kernel family (``nki_source_location``) or HLO op kind; the span is cut into
  buckets and each bucket goes to the category with the most busy instruction time in it. ``idle``
  buckets have no compute instruction: the engines wait, usually on a collective (compare ``cc``).
Needs pandas + pyarrow.
"""

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

NKI_FAMILIES = (
    ("moe_mxfp8/fwd", "nki:moe_fwd"),
    ("moe_mxfp8/bwd", "nki:moe_bwd"),
    ("matmul_mxfp8", "nki:mx_linear"),
    # Shared MXFP8 load/quantize helpers: most MoE and linear kernel instructions point here.
    ("mxfp_utils", "nki:mxfp8_helpers (MoE + linears)"),
    ("core/attention", "nki:attention"),
    ("collectives/a2av", "nki:ep_a2a"),
    ("private_nkl/transpose", "compiler:transpose"),
)
IDLE_OPCODES = {"NOP", "SEM_WAIT", "WAIT", "BARRIER", "Event", "EVENT_SEMAPHORE"}


def session_dir(d):
    if os.path.exists(os.path.join(d, "ExecutionInfo.parquet")):
        return d
    subs = [s for s in glob.glob(os.path.join(d, "*session*")) if os.path.isdir(s)]
    if len(subs) != 1:
        raise SystemExit(f"expected one *session* directory in {d}, found {subs}")
    return subs[0]


def executions(d):
    e = pd.read_parquet(os.path.join(d, "ExecutionInfo.parquet"))
    e["ms"] = (e.execution_end_ts - e.execution_start_ts) / 1e6
    return e.sort_values("execution_start_ts")


def union_ms(intervals):
    intervals = sorted(intervals)
    if not intervals:
        return 0.0
    total, (cs, ce) = 0, intervals[0]
    for a, b in intervals[1:]:
        if a > ce:
            total += ce - cs
            cs, ce = a, b
        else:
            ce = max(ce, b)
    return (total + ce - cs) / 1e6


def cmd_execs(args):
    e = executions(session_dir(args.dir))
    wall = (e.execution_end_ts.max() - e.execution_start_ts.min()) / 1e6
    print(f"{len(e)} executions, device sum {e.ms.sum():.1f} ms, wall {wall:.1f} ms")
    g = e.groupby("neff_name").agg(
        n=("ms", "size"), total_ms=("ms", "sum"), mean_ms=("ms", "mean")
    )
    print(
        g.sort_values("total_ms", ascending=False)
        .head(args.top)
        .to_string(float_format="%.2f")
    )


def cmd_cc(args):
    d = session_dir(args.dir)
    e = executions(d)
    c = pd.read_parquet(os.path.join(d, "CcOp.parquet"))
    c["group"] = c.replica_group.map(lambda r: len(str(r).split("],")[0].split(",")))
    starts, ends, idx = (
        e.execution_start_ts.values,
        e.execution_end_ts.values,
        e.execution_index.values,
    )
    pos = np.searchsorted(starts, c.start_ts.values, side="right") - 1
    inside = (pos >= 0) & (c.start_ts.values <= ends[np.clip(pos, 0, None)])
    c["exec"] = np.where(inside, idx[np.clip(pos, 0, None)], -1)
    big = set(e.sort_values("ms", ascending=False).execution_index.head(args.graphs))
    c["where"] = [str(x) if x in big else "other" for x in c["exec"]]
    for where, x in c.groupby("where"):
        span = union_ms(list(zip(x.start_ts, x.end_ts)))
        print(
            f"== execution {where}: {len(x)} CC ops, {x.duration_ns.sum() / 1e6:.1f} ms ({span:.1f} ms union)"
        )
        s = x.groupby(["operation", "group", "dtype"]).agg(
            n=("id", "size"),
            ms=("duration_ns", lambda v: v.sum() / 1e6),
            out_MB=("output_size", lambda v: v.sum() / 1e6),
            busbw_GBps=("bus_bandwidth", lambda v: v.median() / 1e9),
        )
        print(
            s.sort_values("ms", ascending=False).head(12).to_string(float_format="%.2f")
        )


def category(nki_location, hlo_name):
    if isinstance(nki_location, str) and nki_location:
        for key, name in NKI_FAMILIES:
            if key in nki_location:
                return name
        m = re.search(r"/([A-Za-z0-9_]+)\.py", nki_location)
        return "nki:" + (m.group(1) if m else nki_location[-30:])
    m = re.search(r"=\s*([a-z\-_]+)\(", str(hlo_name))
    return "hlo:" + (m.group(1) if m else "unattributed")


def cmd_timeline(args):
    d = session_dir(args.dir)
    cols = [
        "execution_index",
        "start_ts",
        "end_ts",
        "opcode",
        "hlo_name",
        "nki_source_location",
    ]
    parts = []
    files = sorted(glob.glob(os.path.join(d, "Instruction*.parquet")))  # sharded or single-file export
    if not files:
        raise SystemExit(f"no Instruction*.parquet in {d} (export still running?)")
    for f in files:
        x = pd.read_parquet(f, columns=cols)
        parts.append(x[x.execution_index.isin(args.exec)])
    df = pd.concat(parts)
    df = df[~df.opcode.isin(IDLE_OPCODES)]
    df["cat"] = [category(n, h) for n, h in zip(df.nki_source_location, df.hlo_name)]
    bucket = int(args.bucket_us * 1000)
    for ex in args.exec:
        g = df[df.execution_index == ex]
        if g.empty:
            print(f"== execution {ex}: no instructions")
            continue
        t0, t1 = g.start_ts.min(), g.end_ts.max()
        cats = sorted(g.cat.unique())
        acc = np.zeros((len(cats), max(1, -(-(t1 - t0) // bucket))))
        ci = {c: i for i, c in enumerate(cats)}
        for s, e_, c in zip(
            g.start_ts.values - t0, g.end_ts.values - t0, g.cat.map(ci).values
        ):
            if e_ <= s:
                continue
            # [s, e_) covers buckets b0..b1.
            b0, b1 = int(s // bucket), int((e_ - 1) // bucket)
            if b0 == b1:
                acc[c, b0] += e_ - s
                continue
            acc[c, b0] += (b0 + 1) * bucket - s
            acc[c, b1] += e_ - b1 * bucket
            acc[c, b0 + 1 : b1] += bucket
        idle = acc.sum(0) == 0
        win = acc.argmax(0)
        span = (t1 - t0) / 1e6
        print(
            f"== execution {ex}: instruction span {span:.1f} ms, {len(g)} instructions"
        )
        rows = [("idle", idle.sum() * bucket / 1e6)]
        rows += [
            (c, ((win == i) & ~idle).sum() * bucket / 1e6) for i, c in enumerate(cats)
        ]
        for name, ms in sorted(rows, key=lambda r: -r[1])[: args.top]:
            if ms >= 0.1:
                print(f"  {ms:8.1f} ms {100 * ms / span:5.1f}%  {name}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("execs")
    p.add_argument("dir")
    p.add_argument("--top", type=int, default=12)
    p = sub.add_parser("cc")
    p.add_argument("dir")
    p.add_argument(
        "--graphs", type=int, default=2, help="largest executions reported on their own"
    )
    p = sub.add_parser("timeline")
    p.add_argument("dir")
    p.add_argument("exec", type=int, nargs="+")
    p.add_argument("--bucket-us", type=float, default=5.0)
    p.add_argument("--top", type=int, default=25)
    args = ap.parse_args()
    {"execs": cmd_execs, "cc": cmd_cc, "timeline": cmd_timeline}[args.cmd](args)


if __name__ == "__main__":
    main()
