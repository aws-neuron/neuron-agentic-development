#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replay routing for routed MoE sites, as a ``kct.py manifest --site-kwargs`` file.

  moe_routing.py counts --routing routing.jsonl --dump dump.jsonl --out routing.json [--step N]
      the captured per-expert token counts (moe_capture's KCT_MOE_ROUTING_DUMP) of one step,
      per forward call: prints each layer's live blocks and keeps the median layer's counts
  moe_routing.py force-balance --out routing.json
      torchtitan's debug.moe_force_load_balance round-robin assignment

Block size and static blocks stay NTT's: they depend on the call's shape only.
"""

import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plugins import moe_mxfp8 as P  # noqa: E402


def live_blocks(counts, B):
    return sum(max(1, -(-c // B)) for c in counts)


def per_call_counts(rows, tokens, top_k):
    """{layer: counts per forward call} from one step's rows; a step's buffer delta counts every
    forward of the layer (activation-checkpoint recomputes included), a whole multiple of T*k."""
    out = {}
    for r in rows:
        total, per = sum(r["counts"]), tokens * top_k
        if total == 0 or total % per:
            raise SystemExit(f"{r['layer']}: step {r['step']} counts sum {total}, not a multiple of T*k = {per} "
                             "(gradient accumulation or a partial dump?)")
        n = total // per
        if any(c % n for c in r["counts"]):
            raise SystemExit(f"{r['layer']}: counts over {n} forwards are not identical copies")
        out[r["layer"]] = [c // n for c in r["counts"]]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("counts")
    p.add_argument("--routing", required=True, help="KCT_MOE_ROUTING_DUMP file")
    p.add_argument("--dump", required=True, help="KCT_MOE_DUMP file of the same run (the routed call's T, top_k, B)")
    p.add_argument("--step", type=int, help="training step to use (default: the last)")
    p.add_argument("--out", required=True)
    p = sub.add_parser("force-balance")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "force-balance":
        spec = {"routing": {"mode": "force_balance"}}
    else:
        call = next(r for r in map(json.loads, open(a.dump)) if r.get("kernel") == "mxfp8_moe_fwd" and r["kwargs"]["routed"])
        d = P._dims(call)
        if d["top_k"] is None:
            raise SystemExit("could not derive top_k from the dump's block tables (no k satisfies "
                             "ceil(T*k/B)+E == N); check that --dump is the same run as --routing")
        rows = [json.loads(x) for x in open(a.routing) if x.strip()]
        step = a.step if a.step is not None else max(r["step"] for r in rows)
        layers = per_call_counts([r for r in rows if r["step"] == step], d["T"], min(d["top_k"], d["E"]))
        live = {n: live_blocks(c, d["B"]) for n, c in layers.items()}
        for n, c in layers.items():
            print(f"{n:40s} live {live[n]:4d}/{d['N']}  max expert {max(c):6d}  min {min(c):6d}")
        med = statistics.median_low(live.values())
        name = next(n for n in layers if live[n] == med)
        print(f"step {step}: live blocks min {min(live.values())} median {med} max {max(live.values())} of {d['N']} "
              f"(static {d['nst']}, perfect balance {d['T'] * min(d['top_k'], d['E']) // d['B']}); keeping {name}")
        spec = {"routing": {"mode": "counts", "counts": layers[name], "layer": name, "step": step,
                            "live_blocks": med, "source": os.path.abspath(a.routing)}}
    with open(a.out, "w") as f:
        json.dump(spec, f, indent=1)
        f.write("\n")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
