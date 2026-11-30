#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""ingraph_times.py: per-site in-graph matmul_mxfp8 kernel times from N-layer device profiles.

Feeds `kct.py ingraph`. Framework-agnostic: it reads a neuron-explorer parquet export of one
profiled training step and the campaign's kct manifest; nothing else. For each variant (a candidate tuned JSON
run in-graph with a device profile of one training step), this finds every matmul_mxfp8 /
matmul_mxfp8_backward invocation, maps it to (linear, phase) by its position in the layer, maps
(linear, phase) to the manifest site that call resolves to, and writes one row per (variant, site):

    variant,site_id,ingraph_us,n,phase,linears,mx_gflop

ingraph_us is the median span (first to last kernel instruction) over all of the site's invocations
(all layers, and every linear that shares the site).

Input per variant, either:
  --profile NAME=DIR     a neuron-explorer parquet export (`view --output-format parquet`) with
                         Instruction.parquet or Instruction_<n>.parquet shards;
  --segments NAME=FWD.csv,BWD.csv   invocation tables already extracted (columns ex,s,span_us,mx_gflop,
                         one row per invocation; FWD split at the fwd gap, BWD at the bwd gap).

How invocations are found (from Trn3 dense-decoder profiles, 2026-10):
  - instructions on pcore 0 whose nki_source_location is under nkilib/experimental/matmul_mxfp8/ OR
    .../mxfp_utils/: in the forward graph most kernel instructions are attributed to the mxfp_utils
    loaders, and hlo_name is empty, so neither the kernel path alone nor hlo_name finds them;
  - per execution (graph) in time order, a new invocation starts after a gap > gap_us. Use 20 us for the
    forward graph (300 merges the adjacent standalone quantize kernel into w2 fwd) and 300 us for the
    fused backward (its dX and dW phases have internal pauses > 20 us);
  - each invocation's span is trimmed to its body: split at gaps > TRIM_GAP_US (20 us), leading and
    trailing sub-clusters with no MATMUL_MX and fewer than TRIM_MIN_INSTR (200) instructions are dropped.
    These are the kernel's early-issued DMA / semaphore instructions, scheduled while the previous op
    still runs. Untrimmed, they made an 8B-class dense decoder's wqkv fwd read 506 us for a 254 us kernel body
    (2026-10-30). A fused backward's quantize prologue is one dense sub-cluster and is kept;
  - invocations without a MATMUL_MX instruction are dropped (standalone quantize kernels);
  - the first execution with invocations is the forward graph, the last the backward graph
    (override with --fwd-ex / --bwd-ex).

Attribution (--layer-order):
  auto (default): no model knowledge needed. `kct.py manifest` records the dump's call order
    (manifest "call_order", one site id per kernel call in trace order). Its periodic blocks are the
    per-layer call sequences of each graph, e.g. [qkv, o, w1/w3, w1/w3, w2] for a dense decoder's
    forward, or forward recompute + backward for full activation checkpointing. Each profiled
    execution is split at gaps > 20 us, and its segments are matched in order against each block
    (any rotation): consecutive segments are merged until their MX GFLOP reaches the next site's
    (a fused backward has internal pauses), and a block matches when every invocation agrees within
    8% (MATMUL_MX flop counts vary a few % with the tiling) of the exact M x K x N or of the padded size (K to 512,
    M to 128: up to ~20% more when a dim is not a multiple of 512). The site's GFLOP comes from its cache keys.
  a preset name (dense-decoder) or a JSON file/string, the legacy positional mode:
    {"fwd": {"gap_us": 20, "order": ["qkv", "o", "w1", "w3", "w2"]},
     "bwd": {"gap_us": 300, "order": ["w2", "w3", "w1", "o", "qkv"]},
     "linears": {"qkv": [2560, 5120], "o": [5120, 2048], ...}}      # per-rank weight [out, in]
    Within a graph, invocation i belongs to order[i % len(order)]; the count must be a multiple of
    the order length, and each position's MX GFLOP must agree across layers (else: wrong gap or
    order). --linears qkv=2560x5120,... sets the per-rank weight shapes. A linear's site is the
    manifest site of the phase's kernel (fwd: matmul_mxfp8, bwd: matmul_mxfp8_backward) whose
    weight [out, in] equals the linear's, read from the dumped operand shapes. Assumes the backward
    graph holds only backward kernels (no full-AC recompute).

Usage:
  ingraph_times.py --manifest manifest.json --profile base=prof/base/parquet \\
      --profile v1=prof/v1/parquet --out T.csv
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import statistics
import sys

PRESETS = {
    # Dense decoder layer with a gated MLP: attention (fused qkv, o) then MLP (w1 gate, w3 up, w2 down).
    # Backward runs the MLP first (w2, w3, w1), then o, then (after attention bwd) qkv.
    "dense-decoder": {
        "fwd": {"gap_us": 20, "order": ["qkv", "o", "w1", "w3", "w2"]},
        "bwd": {"gap_us": 300, "order": ["w2", "w3", "w1", "o", "qkv"]},
    },
}
KERNEL_OF_PHASE = {"fwd": "matmul_mxfp8", "bwd": "matmul_mxfp8_backward"}
SRC_RE = "nkilib/experimental/(?:matmul_mxfp8|mxfp_utils)/"
GFLOP_TOL = 0.08  # tuned tilings report up to ~6% fewer MATMUL_MX flops than the exact or padded M x K x N


# --------------------------------------------------------------------------------------------
def load_spec(arg: str, linears: str | None) -> dict:
    if arg in PRESETS:
        spec = json.loads(json.dumps(PRESETS[arg]))
    elif os.path.exists(arg):
        spec = json.load(open(arg))
    else:
        spec = json.loads(arg)
    spec.setdefault("linears", {})
    for part in (linears or "").split(","):
        if part.strip():
            name, dims = part.split("=")
            spec["linears"][name.strip()] = [int(x) for x in dims.lower().split("x")]
    for g in ("fwd", "bwd"):
        missing = [n for n in spec[g]["order"] if n not in spec["linears"]]
        if missing:
            sys.exit(
                f"--layer-order/--linears: no weight shape for {missing} (give --linears name=OUTxIN,...)"
            )
    return spec


def weight_dims(site: dict) -> tuple[int, int] | None:
    """The linear's per-rank weight [out, in] from a manifest site's dumped operand shapes."""
    ops, kw = site["operands"], site["kwargs"]
    if site["kernel"] == "matmul_mxfp8":
        s0, s1 = ops["rhs"]["shape"]
        if "rhs_scales" in kw or kw.get("rhs_is_swizzled", True):
            return s1 // 4, s0 * 4  # [K/4, N*4] (pre-quantized or host-swizzled)
        if str(kw.get("rhs_orientation") or "").endswith("K_BY_F"):
            return s1, s0  # [K, N]
        return s0, s1  # [N, K]
    if site["kernel"] == "matmul_mxfp8_backward":
        s0, s1 = ops["weights"]["shape"]
        if "weight_scales" in ops or kw.get("weights_is_swizzled"):
            return s0 * 4, s1 // 4  # dgrad encoding [N/4, K*4] of W [N, K]
        if kw.get("weights_is_f_by_k"):
            return s1, s0  # W passed as [K, N]
        return s0, s1
    return None


def site_for(sites: list[dict], phase: str, dims) -> dict:
    kern = KERNEL_OF_PHASE[phase]
    hits = [s for s in sites if s["kernel"] == kern and weight_dims(s) == tuple(dims)]
    if len(hits) != 1:
        raise SystemExit(
            f"{phase} weight {list(dims)}: {len(hits)} manifest sites match "
            f"({[s['id'] for s in hits]}); check --linears"
        )
    return hits[0]


# --------------------------------------------------------------------------------------------
def load_instructions(d: str, extra_cols=()):
    """Kernel instructions on pcore 0 (matmul_mxfp8 / mxfp_utils sources) from a parquet export directory."""
    import pandas as pd

    cols = [
        "execution_index",
        "start_ts",
        "end_ts",
        "opcode",
        "nki_source_location",
        "raw_flops",
        "pcore_idx",
    ]
    files = sorted(glob.glob(os.path.join(d, "Instruction_*.parquet"))) or glob.glob(
        os.path.join(d, "Instruction.parquet")
    )
    if not files:
        raise SystemExit(f"{d}: no Instruction*.parquet")
    parts = []
    for f in files:
        try:
            x = pd.read_parquet(f, columns=cols + list(extra_cols))
        except Exception:  # noqa: BLE001 -- older exports lack the extra columns
            x = pd.read_parquet(f, columns=cols)
        x = x[
            (x.pcore_idx == 0) & x.nki_source_location.astype(str).str.contains(SRC_RE)
        ]
        parts.append(x)
    return (
        pd.concat(parts, ignore_index=True)
        .sort_values(["execution_index", "start_ts"])
        .reset_index(drop=True)
    )


def segments_from_parquet(d: str, gap_us: float):
    """[(ex, start_ns, span_us, mx_gflop)] per invocation, from a parquet export directory."""
    return split_segments(load_instructions(d), gap_us)


def invocations_from_parquet(d: str):
    """[(ex, start_ns, span_us, mx_gflop)] per kernel invocation, split by NKI call site.

    Each NKI custom call has its own nki_call_site_id (a linear's kernel, per position in the
    layer; a looped region of layers shares one). Grouping by (execution, call site) and splitting
    a group where it pauses > CALL_SITE_GAP_US separates every invocation exactly: adjacent
    kernels (w1 and w3 back to back) stay apart, and a fused backward's dX/dW pauses stay inside.
    None when the export has no nki_call_site_id."""
    df = load_instructions(d, extra_cols=("nki_call_site_id",))
    if "nki_call_site_id" not in df.columns or df.nki_call_site_id.isna().all():
        return None
    df = df.copy()
    df["mxf"] = df.raw_flops.fillna(0).where(df.opcode.astype(str) == "MATMUL_MX", 0)
    df = df.sort_values(["execution_index", "nki_call_site_id", "start_ts"])
    key = [df.execution_index, df.nki_call_site_id]
    prev_end = df.groupby(key).end_ts.cummax().groupby(key).shift(1)
    df["inv"] = (
        prev_end.isna() | ((df.start_ts - prev_end) / 1e3 > CALL_SITE_GAP_US)
    ).cumsum()
    g = trimmed_invocations(df)
    return [
        (int(r.ex), int(r.s), (r.e - r.s) / 1e3, round(r.mxf / 1e9, 1))
        for r in g.itertuples()
    ]


def split_segments(df, gap_us: float):
    df = df.copy()
    df["mxf"] = df.raw_flops.fillna(0).where(df.opcode.astype(str) == "MATMUL_MX", 0)
    df = df.sort_values(["execution_index", "start_ts"])
    prev_end = (
        df.groupby("execution_index")
        .end_ts.cummax()
        .groupby(df.execution_index)
        .shift(1)
    )
    df["inv"] = (prev_end.isna() | ((df.start_ts - prev_end) / 1e3 > gap_us)).cumsum()
    g = trimmed_invocations(df)
    return [
        (int(r.ex), int(r.s), (r.e - r.s) / 1e3, round(r.mxf / 1e9, 1))
        for r in g.itertuples()
    ]


TRIM_GAP_US = 20
TRIM_MIN_INSTR = 200


def trimmed_invocations(df):
    """One row per invocation (df.inv) with MX flops: ex, s, e trimmed to the kernel body, mxf.

    Inside an invocation, sub-clusters split at TRIM_GAP_US; leading and trailing sub-clusters with no
    MATMUL_MX and < TRIM_MIN_INSTR instructions (early-issued DMA / sync waiting on the previous op) are
    not part of the span. Interior sub-clusters always count (a fused backward's dX/dW pause)."""
    df = df.sort_values(["inv", "start_ts"])
    prev_end = df.groupby("inv").end_ts.cummax().groupby(df.inv).shift(1)
    df = df.assign(
        sub=(prev_end.isna() | ((df.start_ts - prev_end) / 1e3 > TRIM_GAP_US)).cumsum()
    )
    sub = df.groupby("sub").agg(
        inv=("inv", "first"),
        ex=("execution_index", "first"),
        s=("start_ts", "min"),
        e=("end_ts", "max"),
        n=("start_ts", "size"),
        mxf=("mxf", "sum"),
    )
    sub["keep"] = (sub.mxf > 0) | (sub.n >= TRIM_MIN_INSTR)
    kept = sub[sub.keep]
    g = kept.groupby("inv").agg(ex=("ex", "first"), s=("s", "min"), e=("e", "max"))
    g["mxf"] = sub.groupby("inv").mxf.sum()
    g = g[g.mxf > 0]
    return g.sort_values(["ex", "s"]).reset_index(drop=True)


def segments_from_csv(path: str):
    with open(path, newline="") as f:
        return [
            (
                int(r["ex"]),
                int(float(r["s"])),
                float(r["span_us"]),
                float(r["mx_gflop"]),
            )
            for r in csv.DictReader(f)
        ]


def graph(segs, ex=None, which="first"):
    exs = sorted({s[0] for s in segs})
    if not exs:
        raise SystemExit("no matmul_mxfp8 invocations found")
    pick = ex if ex is not None else (exs[0] if which == "first" else exs[-1])
    return pick, sorted((s for s in segs if s[0] == pick), key=lambda s: s[1])


def attribute(invs, order: list[str], phase: str, label: str):
    """[(linear, span_us, mx_gflop)] for one graph's invocations, by position in the layer."""
    n = len(order)
    if not invs or len(invs) % n:
        raise SystemExit(
            f"{label} {phase}: {len(invs)} invocations is not a multiple of {n} ({order}); "
            f"wrong gap or layer order? MX GFLOP sequence: {[s[3] for s in invs[: 2 * n]]}"
        )
    for p in range(n):
        g = [s[3] for s in invs[p::n]]
        med = statistics.median(g)
        off = [x for x in g if abs(x - med) > GFLOP_TOL * med]
        if off:
            raise SystemExit(
                f"{label} {phase}: position {p} ({order[p]}) MX GFLOP varies across layers "
                f"({sorted(set(g))}); wrong gap or layer order?"
            )
    return [(order[i % n], s[2], s[3]) for i, s in enumerate(invs)]


def site_rows(variant: str, attributed: dict, spec: dict, sites: list[dict]):
    rows = []
    for phase, items in attributed.items():
        by_site = {}
        for lin, span, gf in items:
            s = site_for(sites, phase, spec["linears"][lin])
            r = by_site.setdefault(s["id"], dict(spans=[], linears=[], gflop=gf))
            r["spans"].append(span)
            if lin not in r["linears"]:
                r["linears"].append(lin)
        for sid, r in sorted(by_site.items()):
            rows.append(
                dict(
                    variant=variant,
                    site_id=sid,
                    ingraph_us=round(statistics.median(r["spans"]), 2),
                    n=len(r["spans"]),
                    phase=phase,
                    linears="+".join(r["linears"]),
                    mx_gflop=r["gflop"],
                )
            )
    return rows


# --------------------------------------------------------------------------------------------
# auto attribution: the dump's call order + MX GFLOP matching
AUTO_GAP_US = 20
BWD_GAP_US = 300
CALL_SITE_GAP_US = 1000
AUTO_TOL = 0.08


def site_gflop(site: dict) -> float:
    """MX GFLOP of one call of the site on one core, from its cache keys (M x K x N per phase)."""
    if "mx_gflop" in site:
        return float(site["mx_gflop"])
    total = 0.0
    for key in site["keys"]:
        m, k, n = (int(x) for x in key.split("_", 1)[0].split("x"))
        total += 2 * m * k * n / 1e9
    return total


def _ceil(x: int, q: int) -> int:
    return -(-x // q) * q


def site_gflop_targets(site: dict) -> list[float]:
    """MX GFLOP values the profile can report for one call of the site: the keys' M x K x N, and
    the same with K padded to the 512 K tile (and M to 128), which the kernel computes on. The
    padded value is up to ~20% higher when K is not a multiple of 512 (K=1280: +20%)."""
    if "mx_gflop" in site:
        return [float(site["mx_gflop"])]
    exact = padded_k = padded_mk = 0.0
    for key in site["keys"]:
        m, k, n = (int(x) for x in key.split("_", 1)[0].split("x"))
        exact += 2 * m * k * n / 1e9
        padded_k += 2 * m * _ceil(k, 512) * n / 1e9
        padded_mk += 2 * _ceil(m, 128) * _ceil(k, 512) * n / 1e9
    return sorted({round(v, 6) for v in (exact, padded_k, padded_mk)})


def periodic_blocks(seq: list, max_period: int = 64) -> list[tuple[list, int]]:
    """Greedy periodic compression of a sequence: [(period, repeats)], longest coverage first."""
    out, i, n = [], 0, len(seq)
    while i < n:
        best = None
        for p in range(1, min(max_period, (n - i) // 2) + 1):
            if seq[i : i + p] != seq[i + p : i + 2 * p]:
                continue
            r = 2
            while (
                i + (r + 1) * p <= n
                and seq[i + r * p : i + (r + 1) * p] == seq[i : i + p]
            ):
                r += 1
            if best is None or r * p > best[0] * best[1]:
                best = (p, r)
        if best:
            out.append((seq[i : i + best[0]], best[1]))
            i += best[0] * best[1]
        else:
            out.append((seq[i : i + 1], 1))
            i += 1
    return out


def layer_blocks(manifest: dict) -> list[list[str]]:
    """Distinct per-layer call sequences (site ids) of the kept sites, from the manifest's call order."""
    order = manifest.get("call_order")
    if not order:
        raise SystemExit(
            "manifest has no call_order: re-run `kct.py manifest` (a version that records it), "
            "or give --layer-order <preset|json> with --linears"
        )
    kept = {s["id"] for s in manifest["sites"]}
    seq = [x for x in order if x in kept]
    blocks = []
    for period, reps in periodic_blocks(seq):
        if reps >= 2 and period not in blocks:
            blocks.append(period)
    if not blocks:
        raise SystemExit("call_order has no repeating per-layer block")
    return blocks


MAX_SEGS_PER_INVOCATION = 64


def _targets(t) -> list[float]:
    return list(t) if isinstance(t, (list, tuple)) else [t]


# A layer's main block is matched as a set when it has at most this many sites (the DP is
# exponential in it); larger blocks are matched in the dump's order only.
MAX_UNORDERED_BLOCK = 12


def parse_layers(segs, main: list[str], insert: list[str], gflop: dict):
    """Best parse of one execution as whole layers: [(site, first_seg, last_seg)], or None.

    Each layer is an in-order subsequence of ``insert`` followed by every site of ``main`` once.
    ``main`` is the graph's per-layer block from the dump; ``insert`` holds the other blocks' sites,
    which a graph may re-run without the dump recording them (full AC recomputes the forward
    kernels it needs before each layer's backward; the compiler drops unused ones, e.g. w2's).
    Within a layer the main sites may run in any order: the compiler reorders a backward layer's
    kernels relative to the dump (e.g. qkv dW before qkv dX, MLP dX/dW regrouped). One invocation is
    one or more consecutive segments whose MX GFLOP matches one of its site's targets (``gflop`` maps
    a site to a value or a list of values: unpadded and padded) within AUTO_TOL. Cost, lowest wins:
    (inserted invocations, main sites taken out of the dump's order); the dump's order is preferred
    whenever it fits, so same-GFLOP sites of one layer are assigned in dump order."""
    n, nm, ni = len(segs), len(main), len(insert)
    if n == 0 or nm == 0:
        return None
    gf = [x[3] for x in segs]
    unordered = nm <= MAX_UNORDERED_BLOCK
    full = (1 << nm) - 1

    def spans_to(i, target):  # every j such that segs[i:j] sums to one of the target values
        out = set()
        for t in _targets(target):
            acc = 0.0
            for j in range(i, min(n, i + MAX_SEGS_PER_INVOCATION)):
                acc += gf[j]
                if abs(acc - t) <= AUTO_TOL * t:
                    out.add(j + 1)
                if acc > t * (1 + AUTO_TOL):
                    break
        return sorted(out)

    def lowest_unused(mask):
        k = 0
        while mask >> k & 1:
            k += 1
        return k

    def picks(mask):  # (main index, out-of-order penalty) choices for the next main site
        lo = lowest_unused(mask)
        if not unordered:
            return [(lo, 0)]
        return [(k, int(k != lo)) for k in range(nm) if not mask >> k & 1]

    INF = (float("inf"), float("inf"))

    def add(c, d_ins, d_dis):
        return (c[0] + d_ins, c[1] + d_dis)

    # states: (i, 0, ptr) between layers, next insert index >= ptr; (i, 1, mask) inside a layer,
    # mask = main sites already matched in it
    best, back = {}, {}
    masks = range(full - 1, 0, -1) if nm > 1 else range(0)
    for i in range(n, -1, -1):
        for mask in masks:
            st = (i, 1, mask)
            if i == n:
                best[st] = INF
                continue
            cand, how = INF, None
            for k, pen in picks(mask):
                nmask = mask | 1 << k
                nxt = (0, 0) if nmask == full else (1, nmask)
                for j in spans_to(i, gflop[main[k]]):
                    c = add(best.get((j,) + nxt, INF), 0, pen)
                    if c < cand:
                        cand, how = c, (j, nxt, main[k])
            best[st], back[st] = cand, how
        for ptr in range(ni, -1, -1):
            st = (i, 0, ptr)
            if i == n:
                best[st] = (0, 0) if ptr == 0 else INF
                continue
            cand, how = INF, None
            for k, pen in picks(0):  # start the layer's main block
                nmask = 1 << k
                nxt = (0, 0) if nmask == full else (1, nmask)
                for j in spans_to(i, gflop[main[k]]):
                    c = add(best.get((j,) + nxt, INF), 0, pen)
                    if c < cand:
                        cand, how = c, (j, nxt, main[k])
            for q in range(ptr, ni):
                for j in spans_to(i, gflop[insert[q]]):
                    c = add(best.get((j, 0, q + 1), INF), 1, 0)
                    if c < cand:
                        cand, how = c, (j, (0, q + 1), insert[q])
            best[st], back[st] = cand, how
    if best[(0, 0, 0)][0] == float("inf"):
        return None
    out, st = [], (0, 0, 0)
    while st[0] < n:
        j, nxt, sid = back[st]
        out.append((sid, st[0], j - 1))
        st = (j,) + nxt
    return best[(0, 0, 0)], out


def attribute_auto(segs, wide, blocks, gflop, bwd_sites, label: str):
    """{site: [span_us]} over every execution that matches a call block.

    segs: segments at AUTO_GAP_US (fine enough to keep adjacent forward kernels apart).
    wide: segments at BWD_GAP_US. A fused-backward invocation spans the wide segment around it
    when that segment holds no other invocation, so its dX/dW pauses and output tail count,
    as in the positional mode's 300 us backward split."""
    by_ex, wide_ex = {}, {}
    for s in segs:
        by_ex.setdefault(s[0], []).append(s)
    for s in wide:
        wide_ex.setdefault(s[0], []).append(s)
    spans, matched = {}, []
    for ex, ss in sorted(by_ex.items()):
        ss.sort(key=lambda s: s[1])
        hits = []
        for bi, b in enumerate(blocks):
            others = [x for bj, ob in enumerate(blocks) if bj != bi for x in ob]
            for rot in range(len(b)):
                parsed = parse_layers(ss, b[rot:] + b[:rot], others, gflop)
                if parsed is not None:
                    hits.append((parsed[0], rot, b, parsed[1]))
        if not hits:
            total = round(sum(s[3] for s in ss), 1)
            print(
                f"{label}: execution {ex} ({len(ss)} segments, {total} MX GFLOP) matches no call block; skipped",
                file=sys.stderr,
            )
            continue
        hits.sort(key=lambda h: (h[0], h[1]))
        top = [h for h in hits if h[:2] == hits[0][:2]]
        if len({tuple(x[0] for x in h[3]) for h in top}) > 1:
            raise SystemExit(
                f"{label} execution {ex}: {len(top)} equally good parses with different sites; "
                "give --layer-order explicitly"
            )
        (inserted, _), _, b, inv = hits[0]
        bounds = [(ss[i][1], ss[j][1] + ss[j][2] * 1e3) for _, i, j in inv]
        for n, (sid, _, _) in enumerate(inv):
            s0, e0 = bounds[n]
            if sid in bwd_sites:
                around = [
                    w
                    for w in wide_ex.get(ex, [])
                    if w[1] <= s0 and w[1] + w[2] * 1e3 >= e0
                ]
                if around:
                    ws, we = around[0][1], around[0][1] + around[0][2] * 1e3
                    if not any(
                        m != n and ws < e1 and s1 < we
                        for m, (s1, e1) in enumerate(bounds)
                    ):
                        s0, e0 = ws, we
            spans.setdefault(sid, []).append((e0 - s0) / 1e3)
        matched.append(
            (
                ex,
                len(inv),
                sum(1 for x in inv if x[0] == b[0]) // b.count(b[0]),
                inserted,
            )
        )
    if not matched:
        raise SystemExit(
            f"{label}: no profiled execution matches the dump's per-layer call blocks "
            f"{blocks} (site GFLOP {gflop}); wrong manifest for this profile?"
        )
    return spans, matched


def main(argv=None) -> int:
    global AUTO_TOL, GFLOP_TOL
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--manifest", required=True, help="kct.py manifest.json of the campaign"
    )
    ap.add_argument(
        "--layer-order",
        default="auto",
        help=f"auto (default: from the manifest's call order), a preset ({', '.join(PRESETS)}) or a JSON file/string",
    )
    ap.add_argument(
        "--linears", help="per-rank weight shapes: name=OUTxIN,... (overrides the spec)"
    )
    ap.add_argument("--profile", action="append", default=[], metavar="VARIANT=DIR")
    ap.add_argument(
        "--segments", action="append", default=[], metavar="VARIANT=FWD.csv,BWD.csv"
    )
    ap.add_argument("--fwd-ex", type=int)
    ap.add_argument("--bwd-ex", type=int)
    ap.add_argument("--out", required=True, help="T.csv for kct.py ingraph")
    ap.add_argument(
        "--gflop-tol",
        type=float,
        help=f"relative MX GFLOP tolerance for matching invocations to sites (default {AUTO_TOL})",
    )
    a = ap.parse_args(argv)
    if a.gflop_tol is not None:
        AUTO_TOL = GFLOP_TOL = a.gflop_tol

    manifest = json.load(open(a.manifest))
    sites = manifest["sites"]
    rows = []
    if a.layer_order == "auto":
        return main_auto(a, manifest)
    spec = load_spec(a.layer_order, a.linears)
    inputs = [(v, "parquet", export_dir(p)) for v, p in (x.split("=", 1) for x in a.profile)]
    inputs += [(v, "csv", p) for v, p in (x.split("=", 1) for x in a.segments)]
    if not inputs:
        sys.exit("give --profile VARIANT=DIR or --segments VARIANT=FWD.csv,BWD.csv")
    for variant, kind, path in inputs:
        if kind == "parquet":
            fwd_segs = segments_from_parquet(path, spec["fwd"]["gap_us"])
            bwd_segs = segments_from_parquet(path, spec["bwd"]["gap_us"])
        else:
            f_csv, b_csv = path.split(",")
            fwd_segs, bwd_segs = segments_from_csv(f_csv), segments_from_csv(b_csv)
        fex, finv = graph(fwd_segs, a.fwd_ex, "first")
        bex, binv = graph(bwd_segs, a.bwd_ex, "last")
        if fex == bex:
            sys.exit(
                f"{variant}: only one graph (execution {fex}) has matmul invocations; give --fwd-ex/--bwd-ex"
            )
        att = {
            "fwd": attribute(finv, spec["fwd"]["order"], "fwd", variant),
            "bwd": attribute(binv, spec["bwd"]["order"], "bwd", variant),
        }
        vr = site_rows(variant, att, spec, sites)
        rows += vr
        layers = len(finv) // len(spec["fwd"]["order"])
        print(
            f"{variant}: fwd ex {fex} ({len(finv)} invocations), bwd ex {bex} ({len(binv)}), {layers} layers, "
            f"{len(vr)} sites",
            file=sys.stderr,
        )
    return write_rows(a.out, rows)


def write_rows(out: str, rows: list[dict]) -> int:
    cols = ["variant", "site_id", "ingraph_us", "n", "phase", "linears", "mx_gflop"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(
            f"  {r['variant']:8s} {r['site_id']:5s} {r['phase']:3s} {r['linears']:8s} {r['ingraph_us']:9.1f} us "
            f"(n={r['n']}, {r['mx_gflop']} GF)"
        )
    return 0


def graph_durations(d: str) -> dict:
    """{execution_index: graph wall time in us} from ExecutionInfo*.parquet ({} if absent)."""
    import pandas as pd

    files = sorted(glob.glob(os.path.join(d, "ExecutionInfo*.parquet")))
    if not files:
        return {}
    ei = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return {
        int(r.execution_index): (r.execution_end_ts - r.execution_start_ts) / 1e3
        for r in ei.itertuples()
        if hasattr(r, "execution_index")
    }


RETRY_TOL = 0.1


def export_dir(d: str) -> str:
    """`neuron-explorer view --output-file D` writes the parquet into D/<inst>_pid_<p>_nc_0_session_0/:
    accept D itself when it holds exactly one such sub-directory."""
    if glob.glob(os.path.join(d, "Instruction*.parquet")):
        return d
    subs = [x for x in glob.glob(os.path.join(d, "*")) if glob.glob(os.path.join(x, "Instruction*.parquet"))]
    if len(subs) == 1:
        print(f"{d}: using export sub-directory {os.path.basename(subs[0])}", file=sys.stderr)
        return subs[0]
    return d


def main_auto(a, manifest: dict) -> int:
    global AUTO_TOL, GFLOP_TOL
    sites = {s["id"]: s for s in manifest["sites"]}
    blocks = layer_blocks(manifest)
    gflop = {sid: site_gflop(s) for sid, s in sites.items()}
    targets = {sid: site_gflop_targets(s) for sid, s in sites.items()}
    print(
        "per-layer call blocks: "
        + "; ".join(" ".join(b) for b in blocks)
        + " | site GFLOP: "
        + ", ".join(f"{k}={v:.1f}" for k, v in sorted(gflop.items())),
        file=sys.stderr,
    )
    inputs = [(v, "parquet", export_dir(p)) for v, p in (x.split("=", 1) for x in a.profile)]
    inputs += [(v, "csv", p) for v, p in (x.split("=", 1) for x in a.segments)]
    if not inputs:
        sys.exit(
            "give --profile VARIANT=DIR or --segments VARIANT=SEG20.csv,SEG300.csv"
        )
    bwd_sites = {
        sid for sid, s in sites.items() if s["kernel"] == "matmul_mxfp8_backward"
    }
    rows, totals, ngraphs = [], {}, {}
    for variant, kind, path in inputs:
        if kind == "parquet":
            fine = invocations_from_parquet(path)
            if fine is not None:  # exact invocations by NKI call site
                wide = []
            else:  # older export: split by gaps
                fine = segments_from_parquet(path, AUTO_GAP_US)
                wide = segments_from_parquet(path, BWD_GAP_US)
        else:
            f_csv, w_csv = path.split(",")
            fine, wide = segments_from_csv(f_csv), segments_from_csv(w_csv)
        spans, matched = attribute_auto(fine, wide, blocks, targets, bwd_sites, variant)
        if set(sites) - set(spans) and a.gflop_tol is None and AUTO_TOL < RETRY_TOL:
            # tuned tilings (esp. a phase reverted to default) can report > 8% fewer MATMUL_MX flops
            print(f"{variant}: retrying attribution at --gflop-tol {RETRY_TOL}", file=sys.stderr)
            AUTO_TOL = GFLOP_TOL = RETRY_TOL
            try:
                spans2, matched2 = attribute_auto(fine, wide, blocks, targets, bwd_sites, variant)
            finally:
                AUTO_TOL = GFLOP_TOL = 0.08
            if len(spans2) > len(spans):
                spans, matched = spans2, matched2
        if kind == "parquet":
            # how much of each graph the tuned kernels are: a graph whose time is mostly elsewhere
            # (collectives, attention) turns kernel savings into little or no step saving
            dur = graph_durations(path)
            totals[variant] = sum(dur.get(ex, 0.0) for ex, *_ in matched)
            ngraphs[variant] = sum(1 for ex, *_ in matched if ex in dur)
            for ex, *_ in matched:
                k = sum(x[2] for x in fine if x[0] == ex)
                if ex in dur and dur[ex] > 0:
                    print(
                        f"{variant}: execution {ex} graph {dur[ex] / 1e3:.1f} ms, matmul kernels "
                        f"{k / 1e3:.1f} ms ({100 * k / dur[ex]:.0f}%)",
                        file=sys.stderr,
                    )
        for sid, sp in sorted(spans.items()):
            s = sites[sid]
            rows.append(
                dict(
                    variant=variant,
                    site_id=sid,
                    ingraph_us=round(statistics.median(sp), 2),
                    n=len(sp),
                    phase="fwd" if s["kernel"] == "matmul_mxfp8" else "bwd",
                    linears="",
                    mx_gflop=round(gflop[sid], 1),
                )
            )
        print(
            f"{variant}: "
            + ", ".join(
                f"execution {ex}: {n} invocations = {layers} layers"
                + (
                    f" ({ins} re-run from another block, e.g. full-AC recompute)"
                    if ins
                    else ""
                )
                for ex, n, layers, ins in matched
            )
            + f"; {len(spans)} sites",
            file=sys.stderr,
        )
        missing = sorted(set(sites) - set(spans))
        if missing:
            print(f"{variant}: no in-graph time for {missing}", file=sys.stderr)
    if len(totals) > 1 and all(totals.values()):
        # Whole-graph time per variant: the closest profile-side proxy for step time. The per-site
        # mix from `kct.py ingraph` is a map no variant ran; A/B it against the best whole variant.
        # Only variants whose every graph matched are comparable: a skipped graph would make a
        # variant look much faster than it is.
        full = max(ngraphs.values())
        comparable = {v: t for v, t in totals.items() if ngraphs[v] == full}
        ref = comparable.get("base") or max(comparable.values())
        print(
            "graph time (matched executions): "
            + ", ".join(
                f"{v}={t / 1e3:.1f} ms ({100 * (t / ref - 1):+.1f}%)"
                for v, t in sorted(comparable.items(), key=lambda x: x[1])
            ),
            file=sys.stderr,
        )
        partial = sorted(v for v in totals if ngraphs[v] < full)
        if partial:
            print(
                f"graph time NOT comparable (only some graphs matched; fix the attribution first): "
                + ", ".join(f"{v} ({ngraphs[v]}/{full} graphs)" for v in partial),
                file=sys.stderr,
            )
    return write_rows(a.out, rows)


if __name__ == "__main__":
    sys.exit(main())
