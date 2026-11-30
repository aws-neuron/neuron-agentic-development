#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Convert between torchtitan-neuron's MXFP8 MoE tuning JSON and kct's {key: entry} files.

  moe_json.py to-kct  --manifest manifest.json --ntt tuning.json --out seeds.json
      every manifest site's keys filled from the NTT file (for `plan --stage seeds --seed-json`,
      or `plan --stage finals --include-json` to re-measure another JSON on the exact call)
  moe_json.py to-ntt  --kct tuned.json --out tuning.json
      (emit/variants/swaps already write <name>.ntt.json next to each file)
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plugins import moe_mxfp8 as P  # noqa: E402


def to_kct(manifest, ntt):
    out = {}
    for s in manifest["sites"]:
        if s.get("screen_only") or s.get("plugin") not in (None, "moe_mxfp8"):
            continue
        for key in s["keys"]:
            d, phase, rows = P.parse_key(key)
            sec = ntt.get(P.SECTION[d], {})
            if phase == "wide":
                e = {k: v for k, v in sec.items() if not k.endswith("_block_configs")}
            else:
                e = sec.get(f"{phase}_block_configs", {}).get(str(rows))
            if e:
                out[key] = e
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("to-kct")
    p.add_argument("--manifest", required=True)
    p.add_argument("--ntt", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("to-ntt")
    p.add_argument("--kct", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "to-kct":
        out = to_kct(json.load(open(a.manifest)), json.load(open(a.ntt)))
    else:
        out = P.framework_json(json.load(open(a.kct)))
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
        f.write("\n")
    print(f"{len(out)} entries -> {a.out}")


if __name__ == "__main__":
    main()
