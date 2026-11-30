# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests of the kernel-agnostic engine (no nkilib, torch or device needed).

Run: python3 -m unittest discover -s scripts/tests   (or: pytest scripts/tests)
"""

import collections
import json
import os
import sys
import tempfile
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import kct  # noqa: E402
import kct_worker  # noqa: E402

# A stand-in plugin: keys come straight from the site, no nkilib.
fake = types.ModuleType("plugins.fake")
fake.KERNELS = ("fake_fwd", "fake_bwd")
fake.site_phases = lambda site: list(site["keys"])
fake.baseline_entry = lambda key: None
fake.candidates = lambda site, stage, ranked, args: [
    dict(ranked.get("context") or {k: None for k in site["keys"]}, **{key: {"v": i}})
    for key in site["keys"] if key in ranked.get("owned", site["keys"]) for i in range(2)]
fake.weight_dims = lambda site: tuple(site["wd"])
sys.modules["plugins.fake"] = fake


def E(v):
    return {"v": v}


def site(sid, keys, count=1, kernel="fake_fwd"):
    return {"id": sid, "kernel": kernel, "plugin": "fake", "keys": keys, "count": count, "operands": {}, "kwargs": {}}


def res(sid, entries, lat, stage="finals", status="ok", job=None, rep=0):
    return {"job_id": job or f"{stage}:{sid}:{kct.short(kct.psig(entries))}:r{rep}", "site_id": sid, "stage": stage,
            "entries": entries, "latency_us": lat if status == "ok" else None, "status": status, "rep": rep}


class TestManifest(unittest.TestCase):
    def test_dedupe_counts_and_fullsig(self):
        a = {"kernel": "k", "operands": {"x": {"shape": [8, 8], "dtype": "bf16"}}, "kwargs": {"p": 1}, "keys": ["K1"],
             "hits": [False]}
        b = dict(a, kwargs={"p": 2})  # same key, different kwargs: a distinct site
        sites = kct.build_sites([a, a, b, a])
        self.assertEqual([s["count"] for s in sites], [3, 1])
        self.assertEqual([s["keys"] for s in sites], [["K1"], ["K1"]])
        self.assertNotEqual(sites[0]["fullsig"], sites[1]["fullsig"])
        self.assertEqual([s["id"] for s in sites], ["s00", "s01"])

    def test_executed_keys_parsing(self):
        with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as f:
            f.write("MXFP8_AUTOTUNE shape=8192x5120x2560 key=4096x5120x2560_dgt_fast_dgt_fast hit=True\n")
            f.write(json.dumps({"keys": ["A", "B"]}) + "\nnoise\n")
        try:
            self.assertEqual(kct._executed_keys([f.name]), {"4096x5120x2560_dgt_fast_dgt_fast", "A", "B"})
        finally:
            os.remove(f.name)


class TestCallsPerStep(unittest.TestCase):
    def test_traced_three_times_counts_once_per_layer(self):
        # forward block traced 3x per layer count, backward once; w1/w3 share a site (2 calls/layer)
        order = ["q", "o", "w13", "w13", "w2"] * 6 + ["b2", "b13", "b13", "bo", "bq"] * 2
        c = kct.calls_per_step(order)
        self.assertEqual(c, {"q": 2, "o": 2, "w13": 4, "w2": 2, "b2": 2, "b13": 4, "bo": 2, "bq": 2})

    def test_full_ac_recompute_counts_twice(self):
        # the backward block starts with the forward block's sites, so the greedy split can move a block
        # boundary by one layer: the estimate is within one layer
        order = ["x", "y"] * 32 + ["x", "y", "by", "bx"] * 32
        c = kct.calls_per_step(order)
        self.assertEqual(sorted(c), ["bx", "by", "x", "y"])
        for sid, want in {"x": 64, "y": 64, "by": 32, "bx": 32}.items():
            self.assertLessEqual(abs(c[sid] - want), 2, (sid, c))

    def test_rotated_duplicate_block_not_double_counted(self):
        order = ["a", "b", "c"] * 3 + ["z"] + ["b", "c", "a"] * 3
        self.assertEqual(kct.calls_per_step(order), {"a": 3, "b": 3, "c": 3})

    def test_no_repeats_falls_back_to_count(self):
        self.assertEqual(kct.calls_per_step(["a", "b", "c"]), {})
        self.assertEqual(kct.weight({"count": 5}), 5)
        self.assertEqual(kct.weight({"count": 5, "calls": 2}), 2)


class TestAggregate(unittest.TestCase):
    def test_median_and_status(self):
        e = {"K": E(1)}
        rows = [res("s0", e, 10.0, rep=0), res("s0", e, 30.0, rep=1), res("s0", e, 20.0, rep=2),
                res("s0", {"K": E(2)}, None, status="compile_fail")]
        a = kct.aggregate(rows)["s0"]
        self.assertEqual(a[kct.psig(e)].med, 20.0)
        self.assertEqual(a[kct.psig(e)].best, 10.0)
        self.assertFalse(a[kct.psig({"K": E(2)})].passed)
        self.assertEqual(a[kct.psig({"K": E(2)})].status["compile_fail"], 1)

    def test_ranked_single_phase_only(self):
        s = site("s1", ["DX", "DW"], kernel="fake_bwd")
        rows = [res("s1", {"DX": None, "DW": None}, 100, stage="baseline"),
                res("s1", {"DX": E(1), "DW": None}, 90, stage="stock"),
                res("s1", {"DX": None, "DW": E(5)}, 95, stage="stock"),
                res("s1", {"DX": E(1), "DW": E(5)}, 80, stage="fused"),  # pair: not a per-key ranking
                res("s1", {"DX": E(9), "DW": None}, None, stage="stock", status="infra_fail")]
        r = kct.ranked_for(s, fake, kct.aggregate(rows)["s1"])
        self.assertEqual([x["entry"] for x in r["by_key"]["DX"]], [E(1), None])
        self.assertEqual([x["entry"] for x in r["by_key"]["DW"]], [E(5), None])
        self.assertNotIn(kct.esig(E(9)), r["tried"]["DX"])  # infra_fail is not "tried"
        self.assertIn(kct.esig(E(1)), r["tried"]["DX"])


class TestPlan(unittest.TestCase):
    def _plan(self, man, results, stage, **kw):
        d = tempfile.mkdtemp()
        mp, rp, op = (os.path.join(d, n) for n in ("m.json", "r.jsonl", "j.jsonl"))
        json.dump(man, open(mp, "w"))
        kct.write_jsonl(rp, results)
        argv = ["plan", "--manifest", mp, "--stage", stage, "--results", rp, "--out", op]
        for k, v in kw.items():
            argv += [f"--{k.replace('_', '-')}"] + ([str(v)] if v != "" else [])
        kct.main(argv)
        return kct.read_jsonl(op)

    def test_finals_rep_major_with_baseline(self):
        man = {"sites": [site("s0", ["K"])]}
        rows = [res("s0", {"K": None}, 100, stage="baseline")] + [
            res("s0", {"K": E(i)}, 100 - i, stage="stock") for i in range(1, 7)]
        jobs = self._plan(man, rows, "finals", reps=3)
        self.assertEqual(len(jobs), 15)  # (top 4 + baseline) x 3 reps
        self.assertEqual([j["rep"] for j in jobs], [0] * 5 + [1] * 5 + [2] * 5)
        self.assertEqual(jobs[0]["phase_entries"], {"K": None})
        self.assertEqual([j["phase_entries"]["K"] for j in jobs[1:5]], [E(6), E(5), E(4), E(3)])
        self.assertEqual(len({j["job_id"] for j in jobs}), 15)

    def test_fused_pairs_set_both_keys(self):
        man = {"sites": [site("s1", ["DX", "DW"], kernel="fake_bwd")]}
        rows = [res("s1", {"DX": None, "DW": None}, 100, stage="baseline")]
        rows += [res("s1", {"DX": E(i), "DW": None}, 90 + i, stage="stock") for i in range(6)]
        rows += [res("s1", {"DX": None, "DW": E(i)}, 90 + i, stage="stock") for i in range(6)]
        jobs = self._plan(man, rows, "fused", top=2)
        pes = [j["phase_entries"] for j in jobs]
        # (default + top 2) x (default + top 2), minus combos already measured (3 single-phase + baseline... )
        self.assertIn({"DX": E(0), "DW": E(0)}, pes)
        self.assertIn({"DX": E(1), "DW": E(0)}, pes)
        self.assertNotIn({"DX": None, "DW": None}, pes)  # baseline already measured
        self.assertTrue(all(set(p) == {"DX", "DW"} for p in pes))
        self.assertEqual(len(pes), 4)

    def test_stock_skips_measured(self):
        man = {"sites": [site("s0", ["K"])]}
        rows = [res("s0", {"K": {"v": 0}}, 50, stage="stock")]
        jobs = self._plan(man, rows, "stock")
        self.assertEqual([j["phase_entries"] for j in jobs], [{"K": {"v": 1}}])

    def test_finals_shared_key_crosses(self):
        # K is the forward key of s0 and the dX key of s1: finals must measure each site
        # with the other's pick for K so emit can choose one entry from data.
        man = {"sites": [site("s0", ["K"]), site("s1", ["K", "W"], kernel="fake_bwd")]}
        rows = [res("s0", {"K": None}, 100, stage="baseline"), res("s0", {"K": E(1)}, 90, stage="stock"),
                res("s1", {"K": None, "W": None}, 200, stage="baseline"),
                res("s1", {"K": E(2), "W": None}, 180, stage="stock")]
        jobs = self._plan(man, rows, "finals", reps=1, top=1)
        by = {}
        for j in jobs:
            by.setdefault(j["site_id"], []).append(j["phase_entries"])
        self.assertIn({"K": E(2)}, by["s0"])
        self.assertIn({"K": E(1), "W": None}, by["s1"])


class TestTraceOnly(unittest.TestCase):
    def test_count_and_unsharded_weight(self):
        sites = [dict(site(f"s{i}", [f"K{i}"], count=c), wd=w) for i, (c, w) in enumerate(
            [(192, (2560, 5120)), (192, (6400, 5120)), (384, (5120, 6400)), (64, (5120, 2048)),
             (1, (25600, 5120)), (1, (5120, 8192))])]
        flags = kct.trace_only_flags(sites, {s["id"]: fake for s in sites})
        self.assertEqual(sorted(flags), ["s4", "s5"])
        self.assertIn("4x [6400, 5120] of s1", flags["s4"])
        self.assertIn("4x [5120, 2048] of s3", flags["s5"])

    def test_eager_dump_all_count_one_is_kept(self):
        sites = [dict(site(f"s{i}", [f"K{i}"], count=1), wd=(512 * (i + 1), 512)) for i in range(4)]
        self.assertEqual(kct.trace_only_flags(sites, {s["id"]: fake for s in sites}), {})


class TestPlanSeeding(unittest.TestCase):
    _plan = TestPlan._plan

    def test_neighbors_of_fused_site_hold_other_phase_at_best_pair(self):
        man = {"sites": [site("s1", ["DX", "DW"], kernel="fake_bwd")]}
        rows = [res("s1", {"DX": None, "DW": None}, 100, stage="baseline"),
                res("s1", {"DX": E(7), "DW": None}, 95, stage="stock"),
                res("s1", {"DX": E(7), "DW": E(8)}, 90, stage="fused")]
        jobs = self._plan(man, rows, "neighbors")
        for j in jobs:
            pe = j["phase_entries"]
            self.assertEqual(len(j["varies"]), 1)
            other = "DW" if j["varies"] == ["DX"] else "DX"
            self.assertEqual(pe[other], {"DX": E(7), "DW": E(8)}[other])
        jobs = self._plan(man, rows, "neighbors", seed_context="default")
        self.assertTrue(all(None in j["phase_entries"].values() for j in jobs))

    def test_shared_key_screened_once(self):
        # K is the forward key of s0 and the dX key of s1: stock screens it in s0 only.
        man = {"sites": [site("s0", ["K"]), site("s1", ["K", "W"], kernel="fake_bwd")]}
        jobs = self._plan(man, [], "stock")
        by = collections.defaultdict(list)
        for j in jobs:
            by[j["site_id"]].append(j["varies"])
        self.assertEqual(by["s0"], [["K"], ["K"]])
        self.assertEqual(by["s1"], [["W"], ["W"]])
        jobs = self._plan(man, [], "stock", screen_shared_everywhere="")
        self.assertEqual(sum(1 for j in jobs if j["site_id"] == "s1"), 4)

    def test_fused_takes_shared_key_ranking_from_owner(self):
        man = {"sites": [site("s0", ["K"]), site("s1", ["K", "W"], kernel="fake_bwd")]}
        rows = [res("s0", {"K": None}, 100, stage="baseline"), res("s0", {"K": E(1)}, 90, stage="stock"),
                res("s1", {"K": None, "W": None}, 200, stage="baseline"),
                res("s1", {"K": None, "W": E(2)}, 190, stage="stock")]
        pes = [j["phase_entries"] for j in self._plan(man, rows, "fused", top=1)]
        self.assertIn({"K": E(1), "W": E(2)}, pes)

    def test_stop_rule_skips_keys_that_stopped_gaining(self):
        man = {"sites": [site("s1", ["DX", "DW"], kernel="fake_bwd")]}

        def r(entries, lat, stage, tag, t, varies):
            return dict(res("s1", entries, lat, stage=stage, job=f"{tag}:s1:{kct.short(kct.psig(entries))}:r0"),
                        ts_start=f"2026-10-23T00:{t:02d}:00Z", ts=f"2026-10-23T00:{t:02d}:30Z", varies=varies)
        rows = [r({"DX": None, "DW": None}, 100.0, "baseline", "baseline", 0, []),
                r({"DX": E(1), "DW": None}, 99.7, "neighbors", "neighbors", 5, ["DX"]),   # +0.3%: stop DX
                r({"DX": None, "DW": E(2)}, 95.0, "neighbors", "neighbors", 5, ["DW"])]   # +5%: keep DW
        jobs = self._plan(man, rows, "neighbors", seed_context="default")
        self.assertTrue(jobs)
        self.assertTrue(all(j["varies"] == ["DW"] for j in jobs))
        jobs = self._plan(man, rows, "neighbors", seed_context="default", stop_gain=0)
        self.assertTrue(any(j["varies"] == ["DX"] for j in jobs))


class TestSeeds(unittest.TestCase):
    _plan = TestPlan._plan

    def _seed(self, name, table):
        p = os.path.join(tempfile.mkdtemp(), name)
        json.dump(table, open(p, "w"))
        return p

    def test_seed_maps_and_sources(self):
        man = {"sites": [site("s0", ["K"]), site("s1", ["DX", "DW"], kernel="fake_bwd")]}
        a = self._seed("a.json", {"K": E(1), "DX": E(2), "DW": E(3), "OTHER": E(9)})
        b = self._seed("b.json", {"K": E(1), "DW": E(4)})
        jobs = self._plan(man, [], "seeds", seed_json=f"{a},{b}")
        by = collections.defaultdict(dict)
        for j in jobs:
            self.assertEqual(j["stage"], "seeds")
            by[j["site_id"]][kct.psig(j["phase_entries"])] = j
        s0 = list(by["s0"].values())
        self.assertEqual(len(s0), 1)  # same entry in both files: one job, both sources
        self.assertEqual(s0[0]["seed_src"], "a.json,b.json")
        s1 = {kct.psig(j["phase_entries"]): j["seed_src"] for j in by["s1"].values()}
        self.assertEqual(s1, {kct.psig({"DX": E(2), "DW": E(3)}): "a.json",   # full pair from a
                              kct.psig({"DX": E(2), "DW": None}): "a.json",   # each phase alone
                              kct.psig({"DX": None, "DW": E(3)}): "a.json",
                              kct.psig({"DX": None, "DW": E(4)}): "b.json"})  # b has only DW

    def test_seed_illegal_entries_skipped(self):
        fake.entry_legal = lambda site, key, e: (e.get("v") != 13, "bad v")
        try:
            man = {"sites": [site("s1", ["DX", "DW"], kernel="fake_bwd")]}
            a = self._seed("a.json", {"DX": E(13), "DW": E(3)})
            pes = [j["phase_entries"] for j in self._plan(man, [], "seeds", seed_json=a)]
            self.assertEqual(pes, [{"DX": None, "DW": E(3)}])
        finally:
            del fake.entry_legal

    def test_seed_results_feed_later_stages_and_rank(self):
        import contextlib
        import io

        man = {"sites": [site("s1", ["DX", "DW"], kernel="fake_bwd")]}
        rows = [res("s1", {"DX": None, "DW": None}, 100, stage="baseline"),
                res("s1", {"DX": E(2), "DW": None}, 97, stage="stock"),
                dict(res("s1", {"DX": E(5), "DW": E(6)}, 80, stage="seeds"), seed_src="prev.json")]
        # neighbors expand around the seed winner (its pair is the best map)
        jobs = self._plan(man, rows, "neighbors")
        self.assertTrue(jobs)
        for j in jobs:
            other = "DW" if j["varies"] == ["DX"] else "DX"
            self.assertEqual(j["phase_entries"][other], {"DX": E(5), "DW": E(6)}[other])
        # finals include it
        fin = [j["phase_entries"] for j in self._plan(man, rows, "finals", top=1, reps=1)]
        self.assertIn({"DX": E(5), "DW": E(6)}, fin)
        # rank names the seed file
        d = tempfile.mkdtemp()
        mp, rp = os.path.join(d, "m.json"), os.path.join(d, "r.jsonl")
        json.dump(man, open(mp, "w"))
        kct.write_jsonl(rp, rows)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            kct.main(["rank", "--manifest", mp, "--results", rp])
        self.assertIn("from seeds: prev.json", out.getvalue())

    def test_seeds_needs_files(self):
        with self.assertRaises(SystemExit):
            self._plan({"sites": [site("s0", ["K"])]}, [], "seeds")


class TestInGraphSelection(unittest.TestCase):
    """variants -> (in-graph profile times) -> ingraph, with synthetic times."""

    @staticmethod
    def reps(sid, entries, lats, stage="finals", tag=None):
        return [dict(res(sid, entries, x, stage=stage, rep=i,
                         job=f"{tag or stage}:{sid}:{kct.short(kct.psig(entries))}:r{i}"), tag=tag or stage)
                for i, x in enumerate(lats)]

    def setUp(self):
        self.d = tempfile.mkdtemp()
        # s0: fwd key K (count 2), also the dX key of fused site s1 (count 1, dW key W); s2 independent.
        self.man = {"sites": [site("s0", ["K"], count=2), site("s1", ["K", "W"], count=1, kernel="fake_bwd"),
                              site("s2", ["A"], count=1)]}
        rows = self.reps("s0", {"K": None}, [100] * 3) + self.reps("s0", {"K": E(1)}, [90] * 3)
        rows += self.reps("s0", {"K": E(2)}, [91] * 3)
        rows += self.reps("s1", {"K": None, "W": None}, [300] * 3)
        rows += self.reps("s1", {"K": E(1), "W": E(5)}, [250] * 3)
        rows += self.reps("s1", {"K": E(1), "W": E(6)}, [255] * 3)
        rows += self.reps("s1", {"K": E(2), "W": E(5)}, [252] * 3)
        rows += self.reps("s2", {"A": None}, [50] * 3) + self.reps("s2", {"A": E(9)}, [45] * 3)
        self.mp, self.rp = os.path.join(self.d, "m.json"), os.path.join(self.d, "r.jsonl")
        json.dump(self.man, open(self.mp, "w"))
        kct.write_jsonl(self.rp, rows)
        self.vd = os.path.join(self.d, "V")
        kct.main(["variants", "--manifest", self.mp, "--results", self.rp, "--top", "3", "--out-dir", self.vd])
        self.index = json.load(open(os.path.join(self.vd, "variants.json")))

    def test_variants_rank_and_fallback(self):
        v = self.index["variants"]
        self.assertEqual(sorted(v), ["base", "v1", "v2", "v3"])
        self.assertEqual(json.load(open(os.path.join(self.vd, "base.json"))), {})
        self.assertEqual(v["v1"]["sites"]["s0"]["entries"], {"K": E(1)})
        self.assertEqual(v["v2"]["sites"]["s0"]["entries"], {"K": E(2)})
        self.assertEqual(v["v3"]["sites"]["s0"]["picked"], {"K": None})    # 3rd best of s0 = its baseline
        self.assertEqual(v["v1"]["sites"]["s1"]["entries"], {"K": E(1), "W": E(5)})
        # s2 has 2 finalists: v3 falls back to its best map
        self.assertEqual(v["v3"]["sites"]["s2"]["entries"], {"A": E(9)})
        self.assertEqual(v["v3"]["sites"]["s2"]["rank"], 1)
        self.assertEqual(json.load(open(os.path.join(self.vd, "v1.json"))), {"K": E(1), "W": E(5), "A": E(9)})

    def test_variant_shared_key_conflict_records_what_runs(self):
        v3 = self.index["variants"]["v3"]["sites"]
        # v3: s0 picks its baseline (K default) but s1's 3rd map sets K=E1, so s0 really runs K=E1
        self.assertEqual(v3["s0"]["picked"], {"K": None})
        self.assertEqual(v3["s0"]["entries"], {"K": E(1)})
        self.assertTrue(v3["s0"]["conflicts"])
        self.assertEqual(v3["s1"]["entries"], {"K": E(1), "W": E(6)})
        self.assertFalse(v3["s1"]["conflicts"])

    def _ingraph(self, rows, *extra):
        tp = os.path.join(self.d, "T.csv")
        with open(tp, "w") as f:
            f.write("variant,site_id,ingraph_us\n" + "".join(f"{v},{s},{t}\n" for v, s, t in rows))
        out = os.path.join(self.d, "tuned_ingraph.json")
        kct.main(["ingraph", "--manifest", self.mp, "--variants", os.path.join(self.vd, "variants.json"),
                  "--times", tp, "--out", out, *extra])
        return json.load(open(out)), json.load(open(os.path.join(self.d, "tuned_ingraph.provenance.json")))

    def test_ingraph_picks_lowest_in_graph_and_keeps_default_when_baseline_wins(self):
        rows = [("base", "s0", 100), ("v1", "s0", 95), ("v2", "s0", 99), ("v3", "s0", 100),
                ("base", "s1", 300), ("v1", "s1", 310), ("v2", "s1", 320), ("v3", "s1", 330),
                ("base", "s2", 50), ("v1", "s2", 40), ("v2", "s2", 50), ("v3", "s2", 41)]
        # s0+s1 share K: K=E1 costs s1 +10 in-graph; options: v1 (K=E1,W=E5): 2*95+310=500,
        # s0 v1 + s1 base is inconsistent (K differs), base/base = 500 -> the tie keeps default? no gain.
        tuned, prov = self._ingraph(rows)
        self.assertEqual(tuned, {"A": E(9)})
        self.assertEqual(prov["sites"]["s2"]["winner"], "v1")
        self.assertEqual(prov["sites"]["s1"]["winner"], "base")
        self.assertEqual(prov["sites"]["s2"]["ingraph_us"]["v1"], 40)
        self.assertEqual(prov["sites"]["s0"]["winner_standalone_us"], 100)  # baseline kept: its finals median

    def test_ingraph_ships_variant_that_wins_in_graph_not_standalone(self):
        # standalone v1 (K=E1) is best for s0, but in-graph v2 (K=E2) wins and is consistent with s1's v2 map
        rows = [("base", "s0", 100), ("v1", "s0", 97), ("v2", "s0", 90), ("base", "s1", 300), ("v1", "s1", 299),
                ("v2", "s1", 270), ("base", "s2", 50)]
        tuned, prov = self._ingraph(rows, "--allow-missing")
        self.assertEqual(tuned["K"], E(2))
        self.assertEqual(prov["sites"]["s0"]["winner"], "v2")
        self.assertEqual(prov["sites"]["s0"]["winner_standalone_us"], 91)
        self.assertNotIn("A", tuned)  # s2: only a baseline time -> default
        self.assertEqual(prov["keys"]["K"]["variant"], "v2")

    def test_ingraph_fails_when_the_baseline_variant_has_no_rows(self):
        with self.assertRaises(SystemExit):  # base's profile matched nothing: would ship {} as G
            self._ingraph([("v1", "s0", 95), ("v1", "s2", 10)])

    def test_ingraph_site_without_baseline_time_is_skipped(self):
        tuned, prov = self._ingraph([("v1", "s2", 10)], "--allow-missing")
        with self.assertRaises(SystemExit):  # by default a profiled variant missing a site it changes fails
            self._ingraph([("v1", "s2", 10), ("base", "s2", 12)])
        self.assertEqual(tuned, {})
        self.assertIn("s2", prov["skipped_sites"])

    def test_phase_default_variants(self):
        vd = os.path.join(self.d, "V2")
        kct.main(["variants", "--manifest", self.mp, "--results", self.rp, "--top", "1", "--out-dir", vd,
                  "--phase-default"])
        v = json.load(open(os.path.join(vd, "variants.json")))["variants"]
        self.assertEqual(sorted(v), ["base", "v1", "v1-p0def", "v1-p1def"])
        # s1 is the only fused site; v1 = (K=E1, W=E5). p1def: W at default; p0def: K at default, but K is
        # shared with the heavier s0 (K=E1), so s1 still runs K=E1 and the conflict is recorded.
        self.assertEqual(v["v1-p1def"]["sites"]["s1"]["entries"], {"K": E(1), "W": None})
        self.assertEqual(v["v1-p1def"]["sites"]["s1"]["phase_default"], "W")
        self.assertEqual(v["v1-p1def"]["sites"]["s0"]["entries"], {"K": E(1)})   # other sites stay at v1
        self.assertEqual(json.load(open(os.path.join(vd, "v1-p1def.json"))), {"K": E(1), "A": E(9)})
        self.assertEqual(v["v1-p0def"]["sites"]["s1"]["picked"], {"K": None, "W": E(5)})
        self.assertTrue(v["v1-p0def"]["sites"]["s1"]["conflicts"])
        vd3 = os.path.join(self.d, "V3")
        kct.main(["variants", "--manifest", self.mp, "--results", self.rp, "--top", "1", "--out-dir", vd3,
                  "--phase-default", "per-site"])
        names = sorted(json.load(open(os.path.join(vd3, "variants.json")))["variants"])
        self.assertEqual(names, ["base", "v1", "v1-s1-p0def", "v1-s1-p1def"])

    def test_extra_variant_recorded(self):
        extra = os.path.join(self.d, "mine.json")
        json.dump({"K": E(2), "W": E(5), "UNRELATED": E(0)}, open(extra, "w"))
        vd = os.path.join(self.d, "V4")
        kct.main(["variants", "--manifest", self.mp, "--results", self.rp, "--top", "1", "--out-dir", vd,
                  "--extra-variant", f"mine={extra}"])
        v = json.load(open(os.path.join(vd, "variants.json")))["variants"]["mine"]
        self.assertEqual(v["sites"]["s1"]["entries"], {"K": E(2), "W": E(5)})
        self.assertEqual(v["sites"]["s1"]["standalone_med_us"], 252)   # measured in finals
        self.assertEqual(v["sites"]["s2"]["entries"], {"A": None})
        self.assertTrue(v["sites"]["s0"]["source"].endswith("mine.json"))
        self.assertEqual(json.load(open(os.path.join(vd, "mine.json"))), {"K": E(2), "W": E(5)})

    def test_ingraph_scores_repeated_maps_by_median(self):
        # s2: base and v2 both run the default map (50 and 30); v1 and v3 run A=E9 (40, 41).
        # min would score default 30 (keep default); median scores default 40 vs E9 40.5 -> also default,
        # so make the E9 readings 38 / 39: median 38.5 < 40 -> ship E9.
        rows = [("base", "s2", 50), ("v1", "s2", 38), ("v2", "s2", 30), ("v3", "s2", 39),
                ("base", "s0", 100), ("base", "s1", 300)]
        tuned, prov = self._ingraph(rows, "--min-gain", "0.01", "--allow-missing", "--ignore-noise")
        self.assertEqual(tuned, {"A": E(9)})
        self.assertEqual(prov["sites"]["s2"]["baseline_ingraph_us"], 40)
        self.assertEqual(prov["sites"]["s2"]["winner_ingraph_us"], 38.5)
        self.assertEqual(prov["sites"]["s2"]["ingraph_us"], {"base": 50, "v1": 38, "v2": 30, "v3": 39})

    def test_ingraph_keeps_default_when_gain_is_inside_profile_noise(self):
        # The default map read 50 and 30 us in two variants (50% spread): a 3.75% gain is not evidence.
        rows = [("base", "s2", 50), ("v1", "s2", 38), ("v2", "s2", 30), ("v3", "s2", 39),
                ("base", "s0", 100), ("base", "s1", 300)]
        tuned, prov = self._ingraph(rows, "--min-gain", "0.01", "--allow-missing")
        self.assertEqual(tuned, {})
        self.assertAlmostEqual(prov["sites"]["s2"]["noise"], 0.5)
        # A clear win survives: E9 at 20 us is 50% faster than the default median of 40.
        rows = [("base", "s2", 50), ("v1", "s2", 20), ("v2", "s2", 30), ("v3", "s2", 20),
                ("base", "s0", 100), ("base", "s1", 300)]
        tuned, _ = self._ingraph(rows, "--min-gain", "0.01", "--allow-missing")
        self.assertEqual(tuned, {"A": E(9)})

    def test_ingraph_unmeasured_noise_uses_the_floor(self):
        # Each map ran in one variant only (no fused sites tie variants together): the noise is unmeasured,
        # so a 2% in-graph gain is held to the 3% floor instead of 0% (seen on a two-GEMM 1x32 run).
        rows = [("base", "s2", 50), ("v1", "s2", 49), ("base", "s0", 100), ("base", "s1", 300)]
        tuned, prov = self._ingraph(rows, "--min-gain", "0.01", "--allow-missing")
        self.assertEqual(tuned, {})
        comp = next(c for c in prov["components"] if c["sites"] == ["s2"])
        self.assertEqual((comp["noise"], comp["noise_measured"]), (0.03, False))
        tuned, _ = self._ingraph(rows, "--min-gain", "0.01", "--allow-missing", "--noise-floor", "0")
        self.assertEqual(tuned, {"A": E(9)})
        rows[1] = ("v1", "s2", 40)  # a clear win still ships under the floor
        tuned, _ = self._ingraph(rows, "--min-gain", "0.01", "--allow-missing")
        self.assertEqual(tuned, {"A": E(9)})

    def test_stages_match_tags(self):
        rows = self.reps("s2", {"A": None}, [50] * 3, tag="finals2") + self.reps("s2", {"A": E(3)}, [40] * 3, tag="finals2")
        rows += self.reps("s2", {"A": None}, [50] * 3) + self.reps("s2", {"A": E(4)}, [30] * 3)
        a = kct.aggregate(rows, ["finals2"])["s2"]
        self.assertEqual(sorted(a), sorted([kct.psig({"A": None}), kct.psig({"A": E(3)})]))
        self.assertEqual(len(kct.aggregate(rows, ["finals"])["s2"]), 3)  # stage name: both rounds


class TestEmit(unittest.TestCase):
    def _emit(self, man, rows, *extra):
        d = tempfile.mkdtemp()
        mp, rp, op = (os.path.join(d, n) for n in ("m.json", "r.jsonl", "tuned.json"))
        json.dump(man, open(mp, "w"))
        kct.write_jsonl(rp, rows)
        kct.main(["emit", "--manifest", mp, "--results", rp, "--out", op, *extra])
        return json.load(open(op)), json.load(open(os.path.join(d, "tuned.provenance.json")))

    @staticmethod
    def reps(sid, entries, lats, stage="finals"):
        return [res(sid, entries, x, stage=stage, rep=i) for i, x in enumerate(lats)]

    def test_median_winner_and_min_gain(self):
        man = {"sites": [site("s0", ["A"]), site("s1", ["B"])]}
        rows = self.reps("s0", {"A": None}, [100, 100, 100])
        rows += self.reps("s0", {"A": E(1)}, [50, 120, 121])  # lucky single sample, bad median
        rows += self.reps("s0", {"A": E(2)}, [95, 96, 94])    # 5% better by median
        rows += self.reps("s1", {"B": None}, [100, 100, 100])
        rows += self.reps("s1", {"B": E(3)}, [99.5, 99.6, 99.4])  # 0.5%: below --min-gain
        rows += self.reps("s1", {"B": E(4)}, [10], stage="stock")  # not a finals result
        tuned, prov = self._emit(man, rows, "--min-gain", "0.01")
        self.assertEqual(tuned, {"A": E(2)})
        self.assertEqual(prov["keys"]["A"]["sites"]["s0"]["winner_med_us"], 95)
        self.assertEqual(prov["keys"]["A"]["sites"]["s0"]["baseline_med_us"], 100)
        self.assertIn("neuronx_cc", prov["global"])

    def test_shared_key_call_count_weighting(self):
        # K: forward key of s0 (count 2) and dX key of s1 (count 1, with dW key W).
        man = {"sites": [site("s0", ["K"], count=2), site("s1", ["K", "W"], count=1, kernel="fake_bwd")]}
        rows = self.reps("s0", {"K": None}, [100] * 3) + self.reps("s0", {"K": E(1)}, [80] * 3)
        rows += self.reps("s0", {"K": E(2)}, [99] * 3)
        rows += self.reps("s1", {"K": None, "W": None}, [300] * 3)
        rows += self.reps("s1", {"K": E(2), "W": E(9)}, [200] * 3)  # best fused pair uses K=E(2)
        rows += self.reps("s1", {"K": E(1), "W": E(9)}, [260] * 3)
        rows += self.reps("s1", {"K": E(1), "W": None}, [290] * 3)
        tuned, prov = self._emit(man, rows)
        # options: K=E1: 2*80 + 260 = 420; K=E2: 2*99 + 200 = 398 -> E2 with W=E9
        self.assertEqual(tuned, {"K": E(2), "W": E(9)})
        self.assertEqual(len(prov["components"]), 1)
        self.assertAlmostEqual(prov["components"][0]["winner_weighted_us"], 398)

    def test_site_without_finals_baseline_is_skipped(self):
        man = {"sites": [site("s0", ["A"])]}
        rows = self.reps("s0", {"A": E(1)}, [10, 10, 10])
        tuned, prov = self._emit(man, rows)
        self.assertEqual(tuned, {})
        self.assertIn("s0", prov["skipped_sites"])

    def test_output_one_entry_per_line_sorted(self):
        man = {"sites": [site("s0", ["B"]), site("s1", ["A"])]}
        rows = self.reps("s0", {"B": None}, [100] * 3) + self.reps("s0", {"B": E(1)}, [50] * 3)
        rows += self.reps("s1", {"A": None}, [100] * 3) + self.reps("s1", {"A": E(2)}, [50] * 3)
        d = tempfile.mkdtemp()
        mp, rp, op = (os.path.join(d, n) for n in ("m.json", "r.jsonl", "t.json"))
        json.dump(man, open(mp, "w"))
        kct.write_jsonl(rp, rows)
        kct.main(["emit", "--manifest", mp, "--results", rp, "--out", op])
        lines = open(op).read().splitlines()
        self.assertEqual(lines[0], "{")
        self.assertTrue(lines[1].startswith('  "A"') and lines[2].startswith('  "B"'))


class TestInGraphWeights(unittest.TestCase):
    def test_profile_counts_capture_full_ac_recompute(self):
        sites = [{"id": "f", "count": 96, "calls": 32}, {"id": "b", "count": 32, "calls": 32}]
        # 16 profiled layers; f also re-runs in the backward graph (full AC): 32 invocations
        self.assertEqual(kct.ingraph_weights(sites, {"f": 32, "b": 16}), {"f": 64, "b": 32})
        self.assertEqual(kct.ingraph_weights(sites, {}), {"f": 32, "b": 32})
        self.assertEqual(kct.ingraph_weights(sites, {"f": 32}), {"f": 32, "b": 32})  # incomplete -> calls

    def test_pooled_counts_fall_back_to_calls(self):
        # A hand-written T.csv gave two same-GFLOP sites the pooled n (64 each): 4x / 2x calls/step is not a
        # per-site count, and weighting by it double-counted the predicted saving (316 ms vs ~190 realised).
        sites = [{"id": "a", "calls": 40}, {"id": "b", "calls": 80}, {"id": "c", "calls": 40}]
        self.assertEqual(kct.ingraph_weights(sites, {"a": 64, "b": 64, "c": 16}), {"a": 40, "b": 80, "c": 40})


class TestMerge(unittest.TestCase):
    def test_disjoint_and_agreeing_keys_merge_conflict_fails(self):
        d = tempfile.mkdtemp()
        a, b, c, out = (os.path.join(d, n) for n in ("a.json", "b.json", "c.json", "m.json"))
        json.dump({"k1": {"X": 1}, "k2": {"X": 2}}, open(a, "w"))
        json.dump({"k2": {"X": 2}, "k3": {"X": 3}}, open(b, "w"))
        json.dump({"k3": {"X": 4}}, open(c, "w"))
        kct.main(["merge", "--tuned", a, b, "--out", out])
        self.assertEqual(json.load(open(out)), {"k1": {"X": 1}, "k2": {"X": 2}, "k3": {"X": 3}})
        with self.assertRaises(SystemExit):
            kct.main(["merge", "--tuned", a, b, c, "--out", out])


class TestRunHelpers(unittest.TestCase):
    def test_parse_cores(self):
        self.assertEqual(kct.parse_cores("0-3", 16), [0, 1, 2, 3])
        self.assertEqual(kct.parse_cores("0-63:4", 16), list(range(0, 64, 4)))
        self.assertEqual(kct.parse_cores("0,4,8", 2), [0, 4])
        self.assertEqual(kct.auto_cores(16, 4, 16), list(range(0, 64, 4)))
        self.assertEqual(sorted(kct.auto_cores(16, 4, 32)), list(range(0, 64, 2)))
        self.assertEqual(kct.auto_cores(16, 4, 32)[:2], [0, 4])
        self.assertEqual(kct.auto_cores(0, 0, 3), [0, 1, 2])

    def test_summary_from_view(self):
        out = 'INFO something\n{"neff_x": {"total_time": 0.000123, "dma_active_time_percent": 0.5}}'
        self.assertAlmostEqual(kct.summary_from_view(out)["total_time"], 0.000123)
        self.assertAlmostEqual(kct.summary_from_view('{"total_time": 1}')["total_time"], 1)

    def test_classify(self):
        self.assertEqual(kct_worker.classify("NCC_IBIR243 something"), "compile_fail")
        self.assertEqual(kct_worker.classify("nrt_execute status=NRT_EXEC_HW_ERR"), "run_fail")
        self.assertEqual(kct_worker.classify("Logical Neuron Core(s) not available"), "infra_fail")

    # The pilot's 17 "run_fail"s: a kernel_assert raised while torch-neuronx lowers the NKI call.
    PILOT_INKI = ("RuntimeError: [NkiDispatch] Python lower_func failed for cache_key=nki_call:76:(('quant_scheme', "
                  "'wrapX'), ('weight_grad_config', MatmulMxfp8KernelConfig(M=5120, K=8192, N=6400, tile_m=128)))_[2]_"
                  "((torch.Size([8192, 5120]), torch.bfloat16),):b2249fc7b310b6af745cd26e9df119022b7db23156d4f4fa20737"
                  "17af476818c: AssertionError[WITH __notes__]: [INTERNAL_ERROR] [NCC_INKI016] Kernel validation "
                  "exception: Currently tile_f must be divisible by 128. - Please check the validation message\n"
                  "Note: Neuron errors are reported asynchronously.")

    def test_kernel_validation_is_compile_fail(self):
        self.assertEqual(kct_worker.classify(self.PILOT_INKI, after_run=True), "compile_fail")
        self.assertEqual(kct_worker.classify("lower_func failed: something"), "compile_fail")

    def test_err_code_and_msg(self):
        self.assertEqual(kct_worker.err_code(self.PILOT_INKI), "NCC_INKI016")
        msg = kct_worker.err_msg(self.PILOT_INKI)
        self.assertIn("tile_f must be divisible by 128", msg)
        self.assertNotIn("torch.Size", msg)
        log = "Traceback ...\nRuntimeError: compile failed\n[NCC_IBIR229] Failed to allocate state buffer (SBUF)"
        self.assertEqual(kct_worker.err_code(log), "NCC_IBIR229")
        self.assertEqual(kct_worker.err_code("Traceback\nValueError: bad"), "ValueError")

    def test_rank_groups_failures_by_code(self):
        import contextlib
        import io

        man = {"sites": [site("s1", ["4096x1_dx", "2560x1_dw"], kernel="fake_bwd")]}
        rows = [res("s1", {"4096x1_dx": None, "2560x1_dw": None}, 100, stage="baseline")]
        for i in range(5):  # same cause, different repr tails (the old err field)
            rows.append(dict(res("s1", {"4096x1_dx": None, "2560x1_dw": E(i)}, None, stage="stock",
                                 status="compile_fail"), err=f"...TILES_IN_BLOCK_N={i}, ... tail {i}",
                             err_code="NCC_IBIR229", err_msg="[NCC_IBIR229] SBUF overflow"))
        d = tempfile.mkdtemp()
        mp, rp = os.path.join(d, "m.json"), os.path.join(d, "r.jsonl")
        json.dump(man, open(mp, "w"))
        kct.write_jsonl(rp, rows)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            kct.main(["rank", "--manifest", mp, "--results", rp])
        lines = [ln for ln in out.getvalue().splitlines() if "NCC_IBIR229" in ln and "compile_fail" in ln]
        self.assertEqual(len(lines), 1)
        self.assertIn("   5 compile_fail", lines[0])
        self.assertTrue(lines[0].rstrip().endswith(" dw"))  # the varied phase's key token

    def test_workdir_defaults_next_to_results(self):
        d = tempfile.mkdtemp()
        a = types.SimpleNamespace(workdir=None, cache_dir=None, results=os.path.join(d, "camp", "r.jsonl"))
        os.makedirs(os.path.join(d, "camp"))
        R = kct.Runner(a, {"sites": []})
        self.assertEqual(R.workdir, os.path.join(d, "camp", "work"))
        self.assertEqual(R.cache, os.path.join(d, "camp", "work", "cache"))

    def test_worker_env_forces_trace_cache_off(self):
        os.environ["NKI_ENABLE_TRACE_CACHE"] = "1"
        os.environ["MXFP8_NKI_TUNED_CONFIGS_DUMP"] = "/tmp/x"
        try:
            env = kct.worker_env(5, "/tmp/out")
            self.assertEqual(env["NKI_ENABLE_TRACE_CACHE"], "0")
            self.assertEqual(env["NEURON_RT_VISIBLE_CORES"], "5")
            self.assertNotIn("MXFP8_NKI_TUNED_CONFIGS_DUMP", env)
        finally:
            del os.environ["NKI_ENABLE_TRACE_CACHE"], os.environ["MXFP8_NKI_TUNED_CONFIGS_DUMP"]

    def test_stage_throughput(self):
        rows = [dict(res("s0", {"K": None}, 1, stage="stock", job=f"stock:s0:{i}:r0"), ts_start="2026-10-23T00:00:00Z",
                     ts="2026-10-23T00:02:00Z") for i in range(10)]
        t = kct.stage_throughput(rows)["stock"]
        self.assertEqual(t["jobs"], 10)
        self.assertAlmostEqual(t["items_per_min"], 5.0)

    def test_throughput_per_tag_counts_busy_time_only(self):
        def row(tag, i, t0, t1):
            return dict(res("s0", {"K": E(i)}, 1, stage="neighbors", job=f"{tag}:s0:{i}:r0"),
                        ts_start=f"2026-10-23T00:{t0}:00Z", ts=f"2026-10-23T00:{t1}:00Z")
        # neighbors: 00-02 and 30-32 (another stage ran in between); neighbors2 separate
        rows = [row("neighbors", 0, "00", "02"), row("neighbors", 1, "30", "32"), row("neighbors2", 2, "40", "41")]
        t = kct.stage_throughput(rows)
        self.assertEqual(list(t), ["neighbors", "neighbors2"])
        self.assertAlmostEqual(t["neighbors"]["minutes"], 4.0)
        self.assertAlmostEqual(t["neighbors2"]["minutes"], 1.0)


class TestTraceOnlyMinorityLayer(unittest.TestCase):
    def test_low_count_alone_is_not_auto_dropped(self):
        # 3 dense layers in a 58-layer model: low count, but no un-sharded twin -> kept with a warning.
        sites = [{"id": f"m{i}", "count": 96} for i in range(6)] + [{"id": "d0", "count": 9}]
        flags = kct.trace_only_flags(sites, {})
        self.assertIn("d0", flags)
        self.assertNotIn("un-sharded weight", flags["d0"])


class TestTriedHist(unittest.TestCase):
    def test_counts_distinct_configs_per_knob(self):
        rows = [{"site_id": "s0", "entries": {"K": {"tile_n": 512, "M": 4}}},
                {"site_id": "s0", "entries": {"K": {"tile_n": 512, "M": 4}}},   # same config twice
                {"site_id": "s0", "entries": {"K": {"tile_n": 608, "M": 4}}},
                {"site_id": "s1", "entries": {"K": {"tile_n": 304, "M": 8}}},   # other site
                {"site_id": "s0", "entries": {"K": None}}]
        self.assertEqual(kct._tried_hist(rows, "s0", "K"), 2)
        self.assertEqual(dict(kct._tried_hist.last), {"tile_n": {512: 1, 608: 1}})  # M never varied


class TestReviewFixes(unittest.TestCase):
    """Review findings: OverlayMiss is terminal, corrupt jsonl lines warn."""

    def test_overlay_miss_is_terminal(self):
        st = kct_worker.exception_status("OverlayMiss", "OverlayMiss: resolver hits 0 != requested 2", "", "run")
        self.assertEqual(st, "run_fail")
        self.assertNotEqual(st, "infra_fail")
        self.assertEqual(kct_worker.exception_status("ValueError", "ValueError: x", "", "build"), "infra_fail")

    def test_read_jsonl_tolerates_only_a_torn_last_line(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "r.jsonl")
            with open(p, "w") as f:
                f.write('{"a": 1}\n{"b": 2}\n{"c": ')  # torn last line: silent
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(kct.read_jsonl(p), [{"a": 1}, {"b": 2}])
            self.assertEqual(err.getvalue(), "")
            with open(p, "w") as f:
                f.write('{"a": 1}\nnot json\n{"c": 3}\n')  # corrupt middle line: warns
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(kct.read_jsonl(p), [{"a": 1}, {"c": 3}])
            self.assertIn("skipped 1 unparseable line", err.getvalue())
            self.assertIn("line 2", err.getvalue())

    def test_capture_reports_dropped_executions(self):
        """A view failure on one of the reps is reported, not hidden behind the reps that parsed."""
        from unittest import mock

        def fake_run(cmd, **kw):
            cwd = kw.get("cwd")
            if cmd[1] == "capture":
                prefix = cmd[cmd.index("-s") + 1][: -len(".ntff")]
                for ex in (2, 4, 6, 8):  # 1 warm-up + 3 reps
                    open(f"{prefix}_exec_{ex}.ntff", "w").close()
                return types.SimpleNamespace(returncode=0, stdout="", stderr="")
            nt = cmd[cmd.index("-s") + 1]
            if nt.endswith("_exec_6.ntff"):
                return types.SimpleNamespace(returncode=1, stdout="", stderr="view crashed")
            return types.SimpleNamespace(returncode=0, stdout='{"total_time": 0.0004}', stderr="")

        with tempfile.TemporaryDirectory() as d, mock.patch.object(kct.subprocess, "run", side_effect=fake_run):
            caps, warm, err = kct.capture("k.neff", 0, 3, d, timeout=10)
        self.assertEqual(len(caps), 2)
        self.assertEqual(len(warm), 1)
        self.assertIsNotNone(err)
        self.assertIn("2/3 warm executions read", err)


class TestChooseFallback(unittest.TestCase):
    def test_no_consistent_combo_keeps_defaults(self):
        # Two sites share key K; their kept maps disagree on it and neither keeps the other's choice.
        s0, s1 = {"id": "s0"}, {"id": "s1"}
        b0 = dict(entries={"K": {"t": 0}}, med=10.0)
        b1 = dict(entries={"K": {"t": 0}}, med=10.0)
        opts = {"s0": {"a": dict(entries={"K": {"t": 1}}, med=5.0)},
                "s1": {"b": dict(entries={"K": {"t": 2}}, med=5.0)}}
        pick, obj, base_obj = kct.choose([s0, s1], opts, {"s0": b0, "s1": b1}, {"s0": 1, "s1": 1})
        self.assertEqual(obj, base_obj)
        self.assertEqual([p["med"] for p in pick], [10.0, 10.0])


if __name__ == "__main__":
    unittest.main()
