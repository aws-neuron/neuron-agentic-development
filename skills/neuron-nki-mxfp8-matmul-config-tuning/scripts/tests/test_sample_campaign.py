#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The shipped sample (samples/dense-decoder-4b-wrapx) runs Step 6 end to end with the values its
README states: variants, in-graph selection, step-time A/B and swaps. No device, no nkilib."""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
SAMPLE = os.path.join(os.path.dirname(SCRIPTS), "samples", "dense-decoder-4b-wrapx")


def run(args, cwd):
    cp = subprocess.run([sys.executable, *args], cwd=cwd, capture_output=True, text=True, timeout=300)
    if cp.returncode != 0:
        raise AssertionError(f"{args} failed:\n{cp.stdout}\n{cp.stderr}")
    return cp.stdout + cp.stderr


class TestSampleCampaign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="kct_sample_")
        cls.w = os.path.join(cls.tmp, "work")
        shutil.copytree(SAMPLE, cls.w)
        kct = os.path.join(SCRIPTS, "kct.py")
        m, r = "manifest.json.gz", "results.jsonl.gz"
        cls.rank = run([kct, "rank", "--manifest", m, "--results", r], cls.w)
        cls.variants = run([kct, "variants", "--manifest", m, "--results", r, "--top", "3", "--phase-default",
                            "--out-dir", "variants"], cls.w)
        cls.ingraph = run([kct, "ingraph", "--manifest", m, "--variants", "variants/variants.json",
                           "--times", "ingraph/T.csv", "--out", "tuned_ingraph.json"], cls.w)
        ab = lambda n: f"ab/{n}/titan_log.txt"  # noqa: E731
        cls.titan = run([os.path.join(SCRIPTS, "titan_ab.py"), ab("E"), ab("G"), ab("v3"), ab("v3_r2"), ab("v3_r3"),
                         ab("v3_swap_s02"), ab("v3_swap_s02_r2"), ab("v3_swap_s11"), "--baseline",
                         ab("baseline_1"), ab("baseline_2")], cls.w)
        cls.swaps = run([kct, "swaps", "--manifest", m, "--base", "variants/v3.json", "--other", "tuned_ingraph.json",
                         "--out-dir", "swaps_v3"], cls.w)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_variants(self):
        names = set(json.load(open(os.path.join(self.w, "variants", "variants.json")))["variants"])
        self.assertEqual(names, {"base", "v1", "v2", "v3", "v1-p0def", "v1-p1def"})

    def test_ingraph_selection(self):
        self.assertIn("predicted saving: 44.8 ms per training step", self.ingraph)
        shipped = set(re.findall(r"^\s+(s\d\d)\s.*SHIP$", self.ingraph, re.M))
        kept = set(re.findall(r"^\s+(s\d\d)\s.*keep default", self.ingraph, re.M))
        self.assertEqual(shipped, {"s00", "s03", "s05", "s07", "s09"})
        self.assertEqual(kept, {"s01", "s02", "s11"})
        self.assertEqual(len(json.load(open(os.path.join(self.w, "tuned_ingraph.json")))), 8)

    def test_step_time_ab(self):
        step = dict(re.findall(r"^(?:baseline )?ab/(\S+)/titan_log\.txt: step ([\d.]+) s", self.titan, re.M))
        self.assertEqual(step["E"], "0.8121")
        self.assertEqual(step["G"], "0.7845")
        self.assertEqual(step["v3_swap_s02"], "0.7765")
        self.assertEqual(step["v3_swap_s02_r2"], "0.7763")
        v3 = sum(float(step[k]) for k in ("v3", "v3_r2", "v3_r3")) / 3
        sw = sum(float(step[k]) for k in ("v3_swap_s02", "v3_swap_s02_r2")) / 2
        # The shipped pick: swap s02 from the whole variant v3 is the fastest step.
        self.assertLess(sw, v3)
        self.assertLess(sw, float(step["v3_swap_s11"]))
        self.assertLess(v3, float(step["G"]))
        self.assertIn("-6.8% vs baseline mean", self.titan)

    def test_swaps_from_v3(self):
        self.assertIn("6 differing component(s)", self.swaps)
        self.assertTrue(os.path.exists(os.path.join(self.w, "swaps_v3", "swap_s02.json")))


if __name__ == "__main__":
    unittest.main()
