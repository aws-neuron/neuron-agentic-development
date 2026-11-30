#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""In-graph time of the MXFP8 MoE kernels (and the other NKI kernels) from a training device profile.

    python ingraph_moe.py <neuron-explorer parquet dir> [--gap-us 300] [--min-instr 1000] [--json out.json]

<dir> is the `--output-file` of `neuron-explorer view -d <session> --output-format parquet` (its single
`*_session_*` sub-directory is found automatically). For every NEFF execution with at least
`--min-instr` instructions (the training graphs), it prints the execution's span and, per kernel family,
the invocations and their in-graph times. A kernel invocation is a run of instructions of one family's
NKI call sites with gaps under `--gap-us`; the family comes from the instructions' NKI source paths:

    moe_fwd   nkilib/experimental/moe_mxfp8/fwd       moe_bwd   nkilib/experimental/moe_mxfp8/bwd
    matmul    nkilib/experimental/matmul_mxfp8         attention nkilib/core/attention
    other_nki every other NKI call site

Use it to (1) see the MoE share of the step, (2) find the slowest invocation per layer (with expert
parallelism every rank waits for the most loaded one), and (3) compare variants: profile each candidate
JSON and compare the MoE totals.
Needs pandas + pyarrow.
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

FAMILIES = (("moe_fwd", "moe_mxfp8/fwd"), ("moe_bwd", "moe_mxfp8/bwd"), ("matmul", "matmul_mxfp8/"),
            ("attention", "core/attention"))


def session_dir(d):
    subs = glob.glob(os.path.join(d, "*session*"))
    return subs[0] if len(subs) == 1 and os.path.isdir(subs[0]) else d


def load(d):
    cols = ["start_ts", "end_ts", "nki_call_site_id", "nki_source_location", "execution_index"]
    files = sorted(glob.glob(os.path.join(d, "Instruction*.parquet")))
    files = [f for f in files if not os.path.basename(f).startswith(("Bir", "Hlo", "Penguin", "Framework", "Cc"))]
    if not files:
        raise SystemExit(f"no Instruction*.parquet in {d} (export still running?)")
    return pd.concat([pd.read_parquet(f, columns=cols) for f in files])


def segments(df, gap_ns):
    s = df.start_ts.values
    order = np.argsort(s)
    s, e = s[order], df.end_ts.values[order]
    out, cs, ce = [], s[0], e[0]
    for a, b in zip(s[1:], e[1:]):
        if a - ce > gap_ns:
            out.append((cs, ce))
            cs, ce = a, b
        else:
            ce = max(ce, b)
    out.append((cs, ce))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir")
    ap.add_argument("--gap-us", type=float, default=300.0)
    ap.add_argument("--min-instr", type=int, default=1000)
    ap.add_argument("--min-invocation-us", type=float, default=50.0,
                    help="drop invocations shorter than this (early-issued DMA/semaphore fragments)")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    d = session_dir(a.dir)
    df = load(d)
    src = df.nki_source_location.astype(str)
    fam_of = {}
    for name, pat in FAMILIES:
        for cs in df.loc[src.str.contains(pat, regex=False), "nki_call_site_id"].dropna().unique():
            fam_of.setdefault(cs, name)
    df["family"] = df.nki_call_site_id.map(fam_of)
    df.loc[df.family.isna() & df.nki_call_site_id.notna(), "family"] = "other_nki"
    report = {"dir": d, "executions": []}
    total_span = (df.end_ts.max() - df.start_ts.min()) / 1e6
    print(f"session span {total_span:.1f} ms")
    for ex, X in df.groupby("execution_index"):
        if len(X) < a.min_instr:
            continue
        span = (X.end_ts.max() - X.start_ts.min()) / 1e6
        rec = {"execution_index": int(ex), "span_ms": round(span, 3), "instructions": int(len(X)), "families": {}}
        print(f"execution {ex}: span {span:.1f} ms, {len(X)} instructions")
        for name in [f for f, _ in FAMILIES] + ["other_nki"]:
            Y = X[X.family == name]
            if Y.empty:
                continue
            inv = [(b - s) / 1e6 for s, b in segments(Y, a.gap_us * 1e3) if (b - s) / 1e3 >= a.min_invocation_us]
            if not inv:
                continue
            rec["families"][name] = {"invocations": len(inv), "total_ms": round(sum(inv), 3),
                                     "max_ms": round(max(inv), 3), "each_ms": [round(x, 3) for x in inv]}
            print(f"  {name:10s} {len(inv):4d} invocations  total {sum(inv):8.1f} ms ({100 * sum(inv) / span:4.1f}% of span)"
                  f"  max {max(inv):7.2f} ms  median {np.median(inv):7.2f} ms")
        report["executions"].append(rec)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
