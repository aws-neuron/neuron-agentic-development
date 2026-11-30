# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests of the matmul_mxfp8 plugin with fake operands (needs nki + nkilib importable, no torch/device).

nkilib comes from the environment, or from $KCT_NKILIB_SRC (a directory containing the
``nkilib`` package, e.g. <nki-library checkout>/src/nkilib_src). Skipped if unavailable.
"""

import gzip
import json
import os
import sys
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
if os.environ.get("KCT_NKILIB_SRC"):
    sys.path.insert(0, os.environ["KCT_NKILIB_SRC"])

try:
    from nkilib.experimental.matmul_mxfp8 import matmul_mxfp8_tuning as T  # noqa: F401

    HAVE_NKILIB = hasattr(T, "resolve_matmul_mxfp8_backward_configs")
except Exception:  # noqa: BLE001
    HAVE_NKILIB = False

import kct  # noqa: E402

DUMP = os.path.join(HERE, "data", "offline_dump_example.jsonl")
# Captured on a trn3 instance from the torchao NKI ops, so kwargs are complete.
REAL_DUMP = os.path.join(HERE, "data", "real_dump_dense64l_tp4_oproj.jsonl")
# Same op calls under MXFP8_NKI_FAST_DMA_TRANSPOSE=0 (host swizzle), MXFP8_NKI_1X32=1, and 1X32 + no-DMA.
MODES_DUMP = os.path.join(HERE, "data", "real_dump_dense64l_tp4_oproj_modes.jsonl")
# The pilot's 32B-class dense decoder (64 layers, hidden 5120) TP4 uBS2 sites (both recipes, with the 4 trace-only full-dim sites):
# [{"record": dump record, "count": n}]. Expanding the counts reproduces the pilot dump.
PILOT_SITES = os.path.join(HERE, "data", "pilot_dense64l_tp4_sites.json.gz")


def pilot_sites():
    recs = []
    for x in json.load(gzip.open(PILOT_SITES, "rt")):
        recs += [x["record"]] * x["count"]
    return kct.build_sites(recs)


def E(tn, bm, bn, bk, lm, ln, spill=True, tm=128, tk=512):
    return dict(tile_m=tm, tile_k=tk, tile_n=tn, TILES_IN_BLOCK_M=bm, TILES_IN_BLOCK_N=bn, TILES_IN_BLOCK_K=bk,
                TILES_IN_LOAD_M=lm, TILES_IN_LOAD_N=ln, spill_reload=spill)


# (key, entry, compiled+ran on trn3 in the pilot?) taken from the pilot's results.
PILOT_LEGALITY = [
    # NCC_IBIR229 SBUF overflow, stock dW tilings at K=8192
    ("5120x8192x3200_pe_1x32_kbyf_pe_1x32_kbyf", E(512, 8, 6, 8, 8, 2), False),
    ("2560x8192x2560_pe_wrapx_kbyf_pe_wrapx_kbyf", E(512, 8, 5, 8, 4, 5), False),
    ("2560x8192x2560_pe_wrapx_kbyf_pe_wrapx_kbyf", E(512, 10, 5, 8, 10, 5), False),
    ("3200x8192x5120_pe_1x32_kbyf_pe_1x32_kbyf", E(512, 12, 10, 2, 12, 10), False),
    # NCC_INKI016 "tile_f must be divisible by 128" in the wrapX PE loader
    ("4096x5120x6400_dgt_fast_pe_wrapx_kbyf", E(160, 16, 6, 2, 16, 6), False),
    ("3200x8192x5120_pe_wrapx_kbyf_pe_wrapx_kbyf", E(320, 16, 3, 2, 16, 3), False),
    # passed: same tile_n with a 128-aligned load tile, and the largest SBUF users that passed
    ("2560x8192x2560_pe_wrapx_kbyf_pe_wrapx_kbyf", E(160, 8, 16, 2, 8, 16), True),
    ("5120x8192x3200_pe_wrapx_kbyf_pe_wrapx_kbyf", E(320, 8, 6, 2, 8, 6), True),
    ("5120x8192x3200_pe_1x32_kbyf_pe_1x32_kbyf", E(512, 16, 3, 8, 8, 3), True),
    ("3200x8192x5120_pe_1x32_kbyf_pe_1x32_kbyf", E(512, 12, 4, 8, 12, 4), True),
    ("5120x8192x3200_pe_1x32_kbyf_pe_1x32_kbyf", E(320, 8, 6, 2, 8, 6), True),  # the shipped pick
]


def sites():
    return kct.build_sites(kct.read_jsonl(DUMP))


@unittest.skipUnless(HAVE_NKILIB, "nkilib with matmul_mxfp8_tuning not importable (set KCT_NKILIB_SRC)")
class TestMatmulMxfp8Plugin(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from plugins import matmul_mxfp8 as P

        cls.P = P
        cls.sites = sites()

    def test_plugin_lookup(self):
        import plugins

        self.assertIs(plugins.for_kernel("matmul_mxfp8"), self.P)
        self.assertIs(plugins.for_kernel("matmul_mxfp8_backward"), self.P)

    def test_keys_recomputed_from_dump_kwargs(self):
        # The plugin derives every key from operands + kwargs through nkilib; it must match the resolver's.
        self.assertEqual(len(self.sites), 16)
        for s in self.sites:
            self.assertEqual(self.P.validate_site(s), [], s["keys"])
            self.assertEqual([f["key"] for f in self.P.phase_facts(s)], s["keys"])
            self.assertEqual(len(self.P.site_phases(s)), 1 if s["kernel"] == "matmul_mxfp8" else 2)

    def test_real_dump_sites(self):
        real = kct.build_sites(kct.read_jsonl(REAL_DUMP))
        self.assertEqual([s["kernel"] for s in real], ["matmul_mxfp8", "matmul_mxfp8_backward"] * 2)
        for s in real:
            self.assertEqual(self.P.validate_site(s), [], s["keys"])
            self.assertEqual(self.P.filled_defaults(s), [])  # a real dump carries every torchao kwarg
        # same calls as the offline example's o_proj sites, so the same keys
        offline_keys = {tuple(s["keys"]) for s in self.sites}
        self.assertTrue(all(tuple(s["keys"]) in offline_keys for s in real))

    def test_real_dump_other_modes(self):
        real = kct.build_sites(kct.read_jsonl(MODES_DUMP))
        self.assertEqual(len(real), 6)
        hows = set()
        for s in real:
            self.assertEqual(self.P.validate_site(s), [], s["keys"])
            hows |= {how for how, _ in self.P.operand_plan(s)["tensors"].values()}
        self.assertIn("swz", hows)  # wrapX default path: host-swizzled bf16 operands
        self.assertTrue(any(k.endswith("_nodma") for s in real for k in s["keys"]))

    def test_legality_regression_set(self):
        """Every config that ran on trn3 in the 2026-10 campaigns is legal; every known compile failure is not."""
        reg = json.load(gzip.open(os.path.join(HERE, "data", "legality_regression.json.gz"), "rt"))
        fields = reg["fields"]
        by_key = {}
        for st in pilot_sites():
            for k in st["keys"]:
                by_key.setdefault(k, st)

        def entry(t):
            return {f: v for f, v in zip(fields, t) if v is not None}

        bad = [(k, t, self.P.entry_legal(by_key[k], k, entry(t))[1]) for k, ts in reg["passing"].items() for t in ts
               if not self.P.entry_legal(by_key[k], k, entry(t))[0]]
        self.assertEqual(bad, [], f"{len(bad)} passing configs rejected, e.g. {bad[:3]}")
        acc = [(k, t) for k, ts in reg["failing"].items() for t in ts if self.P.entry_legal(by_key[k], k, entry(t))[0]]
        self.assertEqual(acc, [], f"{len(acc)} known failures accepted")
        self.assertGreater(sum(map(len, reg["passing"].values())), 4000)
        # the armC winner that the old BLOCK_M * tile_m <= 2048 rule rejected (ran, ~1467 us)
        k = "3200x8192x5120_pe_wrapx_kbyf_pe_wrapx_kbyf"
        self.assertTrue(self.P.entry_legal(by_key[k], k, E(512, 26, 2, 2, 26, 2, True))[0])

    def test_pilot_legality_regressions(self):
        by_key = {}
        for st in pilot_sites():
            for k in st["keys"]:
                by_key.setdefault(k, st)
        for key, e, compiled in PILOT_LEGALITY:
            ok, why = self.P.legal(self.P._facts_for(by_key[key], key), e)
            self.assertEqual(ok, compiled, (key, e, why))

    def test_pilot_stock_and_neighbors_avoid_known_failures(self):
        args = types.SimpleNamespace(top=3, per_key_cap=None)
        for st in pilot_sites():
            if st["count"] == 1:
                continue
            for stage in ("stock", "neighbors"):
                for pe in self.P.candidates(st, stage, {}, args):
                    for k, e in pe.items():
                        if e is None:
                            continue
                        f = self.P._facts_for(st, k)
                        if f["scheme"] == "wrapX" and f["rhs"]["mode"] == "pe":
                            self.assertEqual(e["tile_n"] * e["TILES_IN_LOAD_N"] % 128, 0, (k, e))
                        if f["lhs"]["kbyf"] and f["rhs"]["kbyf"]:  # the dW envelope
                            self.assertLessEqual(e["TILES_IN_BLOCK_M"] * 128 * e["TILES_IN_BLOCK_N"] * e["tile_n"] * 4 / 128,
                                                 self.P.SBUF_ACC_MAX)

    def test_exact_divisor_tile_n_kept_where_legal(self):
        st = next(x for x in pilot_sites() if x["keys"][-1].startswith("5120x8192x3200_pe_wrapx"))
        key = st["keys"][1]
        f = self.P._facts_for(st, key)
        seed = self.P.normalize(self.P.default_entry(st, key))
        legal_tn = {e["tile_n"] for fam, e in self.P.neighbor_moves(f, seed) if fam == "tile_n" and self.P.legal(f, e)[0]}
        self.assertTrue({160, 320, 640} & legal_tn, legal_tn)  # via a 128-aligned load tile

    def test_kernel_validation_runs_on_host(self):
        st = self.sites[0]
        f = self.P._facts_for(st, st["keys"][0])
        self.assertEqual(self.P.kernel_validation(f, self.P.normalize(self.P.default_entry(st, st["keys"][0]))), "")

    def test_pilot_trace_only_sites_auto_dropped(self):
        import plugins

        sites = pilot_sites()
        flags = kct.trace_only_flags(sites, {s["id"]: plugins.for_kernel(s["kernel"]) for s in sites})
        self.assertEqual(sorted(s["keys"][0] for s in sites if s["id"] in flags),
                         sorted(s["keys"][0] for s in sites if s["count"] == 1))
        self.assertEqual(len(flags), 4)

    def test_cache_keyed_and_verified_by_fullsig(self):
        st = self.sites[0]
        d, ip, rp, mp = self.P._cache_paths(st, "/c")
        self.assertEqual(d, os.path.join("/c", st["fullsig"]))
        shapes = {n: [int(x) for x in v["shape"]] for n, v in self.P.expected_specs(st).items()}
        self.assertTrue(self.P.cache_matches(st, {"fullsig": st["fullsig"], "shapes": shapes}))
        self.assertFalse(self.P.cache_matches(st, {"fullsig": "other", "shapes": shapes}))
        self.assertFalse(self.P.cache_matches(st, {"fullsig": st["fullsig"], "shapes": {}}))

    def test_candidates_respect_context_and_ownership(self):
        st = self.sites[1]  # fused bwd
        dx, dw = st["keys"]
        ctx = {dx: self.P.normalize(self.P.default_entry(st, dx)), dw: None}
        args = types.SimpleNamespace(top=3, per_key_cap=6)
        pes = self.P.candidates(st, "neighbors", {"context": ctx, "owned": {dw}}, args)
        self.assertTrue(pes)
        self.assertTrue(all(pe[dx] == ctx[dx] and pe[dw] is not None for pe in pes))

    def test_entry_legal_hook_for_seeds(self):
        st = self.sites[1]
        dx, dw = st["keys"]
        good = self.P.normalize(self.P.default_entry(st, dw))
        self.assertTrue(self.P.entry_legal(st, dw, good)[0])
        self.assertFalse(self.P.entry_legal(st, dw, dict(good, TILES_IN_LOAD_K=2))[0])
        self.assertFalse(self.P.entry_legal(st, "not_a_key", good)[0])
        self.assertFalse(self.P.entry_legal(st, dw, dict(good, tile_n=160, TILES_IN_BLOCK_N=6,
                                                          TILES_IN_LOAD_N=6))[0])  # wrapX PE load tile

    def test_seeds_from_pilot_tuned_json(self):
        """The pilot's tuned.json re-seeds the same sites: every key becomes a legal seed job."""
        import tempfile

        tuned = os.path.join(HERE, "data", "pilot_tuned.json")
        sites = [s for s in pilot_sites() if s["count"] > 1]
        d = tempfile.mkdtemp()
        mp, op = os.path.join(d, "m.json"), os.path.join(d, "j.jsonl")
        json.dump({"sites": [dict(s, plugin="matmul_mxfp8") for s in sites]}, open(mp, "w"))
        kct.main(["plan", "--manifest", mp, "--stage", "seeds", "--seed-json", tuned, "--out", op])
        jobs = kct.read_jsonl(op)
        table = json.load(open(tuned))
        covered = {k for j in jobs for k, e in j["phase_entries"].items() if e is not None}
        self.assertEqual(covered, set(table) & {k for s in sites for k in s["keys"]})
        self.assertTrue(all(j["seed_src"] == "pilot_tuned.json" for j in jobs))

    # The pilot's top-3 neighbour seeds (best map context) for keys where the documented priors
    # were never reached under the 36 cap: (tile_n, BM, BN, BK, LM, LN, spill).
    PILOT_SEEDS = {
        "3200x8192x5120_pe_1x32_kbyf_pe_1x32_kbyf": [(512, 16, 2, 2, 8, 2, True), (512, 16, 4, 2, 8, 2, True),
                                                     (512, 16, 4, 2, 4, 2, True)],
        "4096x5120x6400_dgt_fast_dgt_fast": [(320, 16, 3, 2, 16, 3, True), (512, 16, 2, 2, 16, 2, True),
                                             (512, 16, 4, 2, 8, 2, True)],
        "4096x5120x6400_dgt_fast_pe_wrapx_kbyf": [(512, 16, 3, 2, 16, 1, True), (512, 16, 2, 2, 16, 2, True),
                                                  (512, 16, 3, 2, 16, 3, True)],
        "4096x5120x6400_pe_1x32_prequant": [(512, 8, 5, 2, 8, 5, True), (512, 16, 3, 2, 16, 3, True),
                                            (512, 16, 4, 2, 8, 2, True)],
    }

    def _first36(self, key):
        st = next(x for x in pilot_sites() if key in x["keys"] and x["count"] > 1)
        f = self.P._facts_for(st, key)
        seeds = [E(tn, bm, bn, bk, lm, ln, sp) for tn, bm, bn, bk, lm, ln, sp in self.PILOT_SEEDS[key]]
        return f, self.P.neighbor_candidates(f, seeds, set(), 36)

    def test_neighbors_reach_balanced_block_m_under_cap(self):
        f, got = self._first36("3200x8192x5120_pe_1x32_kbyf_pe_1x32_kbyf")
        self.assertEqual(f["eM"], 3200)  # 25 M tiles: ceil(25/2) = 13
        self.assertLessEqual(len(got), 36)
        self.assertTrue(any(e["TILES_IN_BLOCK_M"] == 13 and e["TILES_IN_LOAD_M"] == 13 for e in got))

    def test_neighbors_reach_exact_divisor_tile_n_under_cap(self):
        for key in ("4096x5120x6400_dgt_fast_dgt_fast", "4096x5120x6400_dgt_fast_pe_wrapx_kbyf",
                    "4096x5120x6400_pe_1x32_prequant"):
            f, got = self._first36(key)
            self.assertEqual(f["eN"], 6400)
            self.assertTrue(any(e["tile_n"] == 640 for e in got), key)

    def test_neighbor_families_not_starved(self):
        f, got = self._first36("3200x8192x5120_pe_1x32_kbyf_pe_1x32_kbyf")
        seed = E(512, 16, 2, 2, 8, 2, True)
        fams = set()
        for e in got:
            diff = {k for k in e if e[k] != seed.get(k)}
            fams |= diff
        for fld in ("TILES_IN_BLOCK_M", "tile_n", "TILES_IN_BLOCK_N", "TILES_IN_BLOCK_K", "TILES_IN_LOAD_M",
                    "spill_reload"):
            self.assertIn(fld, fams)

    def test_neighbor_moves_prior_order(self):
        st = next(x for x in pilot_sites() if "3200x8192x5120_pe_1x32_kbyf_pe_1x32_kbyf" in x["keys"])
        f = self.P._facts_for(st, "3200x8192x5120_pe_1x32_kbyf_pe_1x32_kbyf")
        moves = self.P.neighbor_moves(f, E(512, 8, 2, 2, 8, 2, True))
        bms = [e["TILES_IN_BLOCK_M"] for fam, e in moves if fam == "bm"]
        self.assertEqual(bms[:3], [5, 25, 13])  # balanced, least padding, nearest; 25 is later rejected as illegal
        tns = [e["tile_n"] for fam, e in moves if fam == "tile_n"]
        self.assertEqual(tns[0], 640)           # nearest exact divisor of eN = 5120 to 512
        fams = [fam for fam, _ in moves]
        self.assertEqual(fams, sorted(fams, key=self.P.FAMILY_ORDER.index))

    def test_facts_from_descriptors_not_names(self):
        f = {fa["key"]: fa for s in self.sites for fa in self.P.describe(s)}
        a = f["4096x5120x2560_dgt_fast_dgt_fast"]
        self.assertEqual((a["M"], a["K"], a["N"], a["eM"], a["eN"]), (8192, 5120, 2560, 4096, 2560))
        self.assertEqual((a["lhs"]["mode"], a["rhs"]["mode"]), ("dgt_fast", "dgt_fast"))
        b = f["2560x8192x2560_pe_1x32_kbyf_pe_1x32_kbyf"]
        self.assertTrue(b["lhs"]["kbyf"] and b["rhs"]["kbyf"] and b["scheme"] == "1x32")
        c = f["4096x5120x2560_pe_1x32_prequant"]
        self.assertTrue(c["rhs"]["prequant"] and not c["lhs"]["prequant"])

    def test_wrong_kwargs_flagged(self):
        s = dict(self.sites[0], kwargs=dict(self.sites[0]["kwargs"], fast_dma_transpose=False))
        self.assertTrue(any("recomputed keys" in p for p in self.P.validate_site(s)))

    def test_operand_plan_reproduces_dumped_shapes(self):
        def physical(how, src):
            F, K = src
            return {"fk": [F, K], "t": [K, F], "swz": [K // 4, F * 4], "q_data": [K // 4, F * 4],
                    "q_scales": [K // 32, F], "qk_data": [F // 4, K * 4], "qk_scales": [F // 32, K]}[how]

        for s in self.sites:
            plan = self.P.operand_plan(s)
            exp = self.P.expected_specs(s)
            self.assertEqual(set(plan["tensors"]), set(exp), s["keys"])
            for name, (how, src) in plan["tensors"].items():
                self.assertEqual(physical(how, plan["sources"][src]), exp[name]["shape"], (s["keys"], name))

    def test_unsupported_layout_flagged(self):
        s = json.loads(json.dumps(self.sites[2]))  # prequant forward
        s["kwargs"]["quant_scheme"] = "wrapX"
        with self.assertRaises(NotImplementedError):
            self.P.operand_plan(s)

    def _all_candidates(self, s, stage, ranked=None):
        args = types.SimpleNamespace(top=3, per_key_cap=None)
        return self.P.candidates(s, stage, ranked or {}, args)

    def test_candidates_legal(self):
        for s in self.sites:
            for stage in ("stock", "neighbors", "ratios"):
                for pe in self._all_candidates(s, stage):
                    self.assertEqual(set(pe), set(s["keys"]))
                    nonnull = [k for k, e in pe.items() if e is not None]
                    self.assertEqual(len(nonnull), 1)
                    k = nonnull[0]
                    e = pe[k]
                    f = self.P._facts_for(s, k)
                    ok, why = self.P.legal(f, e)
                    self.assertTrue(ok, (k, e, why))
                    self.assertNotIn("TILES_IN_LOAD_K", e)
                    for n in self.P.REQUIRED:
                        self.assertIn(n, e)
                    self.assertEqual(e["TILES_IN_BLOCK_M"] % e["TILES_IN_LOAD_M"], 0)
                    self.assertEqual(e["TILES_IN_BLOCK_N"] % e["TILES_IN_LOAD_N"], 0)
                    for dim, tile, b in ((f["eM"], e["tile_m"], e["TILES_IN_BLOCK_M"]),
                                         (f["eN"], e["tile_n"], e["TILES_IN_BLOCK_N"]),
                                         (f["K"], e["tile_k"], e["TILES_IN_BLOCK_K"])):
                        self.assertTrue(dim < tile or b * tile <= 2 * dim)  # kernel: 2 * dim >= BLOCK
                    if "dgt_fast" in (f["lhs"]["mode"], f["rhs"]["mode"]):
                        self.assertGreaterEqual(e["tile_k"], 512)

    def test_stock_both_spill_modes_no_ratios(self):
        s = self.sites[0]
        c = [pe[s["keys"][0]] for pe in self._all_candidates(s, "stock")]
        self.assertTrue(20 * 2 <= len(c) <= 24 * 2)
        self.assertEqual(sum(e["spill_reload"] for e in c), len(c) // 2)
        self.assertFalse(any("psum_copy_in_ratio" in e or "strided_copy_swizzle_1x32_ratio" in e for e in c))

    def test_neighbors_exact_division_tile_n_and_balanced_blocks(self):
        s = next(x for x in self.sites if x["keys"][-1].startswith("3200x8192x5120_pe_1x32_kbyf"))
        key = s["keys"][1]
        f = self.P._facts_for(s, key)
        self.assertEqual((f["eM"], f["eN"]), (3200, 5120))
        seed = self.P.normalize(self.P.default_entry(s, key))
        moves = self.P.neighbor_moves(f, seed)
        tns = {e["tile_n"] for fam, e in moves if fam == "tile_n"}
        self.assertTrue({320, 640, 1024}.issubset(tns))
        self.assertTrue(all(5120 % t == 0 for t in tns))
        bms = {e["TILES_IN_BLOCK_M"] for fam, e in moves if fam == "bm"}
        self.assertIn(13, bms)  # ceil(25 / 2) for eM = 3200 -> 25 tiles
        for fam, e in moves:
            if fam in ("bm", "bn", "tile_n"):
                self.assertEqual((e["TILES_IN_LOAD_M"], e["TILES_IN_LOAD_N"]),
                                 (e["TILES_IN_BLOCK_M"], e["TILES_IN_BLOCK_N"]))

    def test_neighbors_seed_from_ranked_and_skip_tried(self):
        s = self.sites[0]
        key = s["keys"][0]
        seed = self.P.normalize(self.P.default_entry(s, key))
        first = self._all_candidates(s, "neighbors")
        tried = {self.P.entry_sig(pe[key]) for pe in first}
        ranked = {"by_key": {key: [{"entry": None, "latency_us": 1.0}]}, "tried": {key: tried}}
        again = self._all_candidates(s, "neighbors", ranked)
        self.assertFalse({self.P.entry_sig(pe[key]) for pe in again} & tried)
        self.assertNotIn(self.P.entry_sig(seed), {self.P.entry_sig(pe[key]) for pe in first})

    def test_ratios_only_where_they_apply(self):
        for s in self.sites:
            for pe in self._all_candidates(s, "ratios"):
                (k, e), = [(k, e) for k, e in pe.items() if e is not None]
                f = self.P._facts_for(s, k)
                if "psum_copy_in_ratio" in e:
                    if (f["lhs"]["mode"], f["rhs"]["mode"]) == ("dgt_fast", "dgt_fast"):
                        self.assertGreaterEqual(e["TILES_IN_BLOCK_K"], 2)
                        self.assertEqual(e["psum_copy_in_ratio"], 0.25)
                    else:
                        # 1x32: only where the running sum spans more than one K block.
                        self.assertEqual(f["scheme"], "1x32")
                        self.assertGreater(-(-f["K"] // e["tile_k"]), e["TILES_IN_BLOCK_K"])
                        self.assertIn(e["psum_copy_in_ratio"], (0.5, 1.0))
                if "strided_copy_swizzle_1x32_ratio" in e:
                    self.assertEqual(f["scheme"], "1x32")
                    self.assertTrue(f["lhs"]["kbyf"] or f["rhs"]["kbyf"])
                    self.assertIn(e["strided_copy_swizzle_1x32_ratio"], self.P.STRIDED_RATIOS)

    def test_strided_ratio_moves_cover_fractions(self):
        """A K-by-F 1x32 key gets every fraction in STRIDED_RATIOS, an F-by-K-only key none."""
        f = {"scheme": "1x32", "K": 1024, "lhs": {"mode": "pe", "kbyf": True, "bf16": True},
             "rhs": {"mode": "pe", "kbyf": True, "bf16": True}}
        e = {"TILES_IN_BLOCK_K": 2, "tile_k": 512}
        got = sorted(m[1]["strided_copy_swizzle_1x32_ratio"] for m in self.P.ratio_moves(f, e) if m[0] == "strided")
        self.assertEqual(got, sorted(self.P.STRIDED_RATIOS))
        fk = dict(f, lhs=dict(f["lhs"], kbyf=False), rhs={"mode": "prequant", "kbyf": False, "bf16": False})
        self.assertEqual([m for m in self.P.ratio_moves(fk, e) if m[0] == "strided"], [])

    def test_candidates_hit_resolver_overlay(self):
        """Every candidate is applied through the resolver exactly as torchao applies a tuned JSON."""
        from nkilib.experimental.matmul_mxfp8 import matmul_mxfp8_tuning as T

        from plugins.matmul_mxfp8 import FakeOperand, _positional, call_kwargs, _tensor_kwargs_from_operands

        for s in self.sites:
            for pe in self._all_candidates(s, "stock")[:3] + self._all_candidates(s, "ratios")[:2]:
                overlay = {k: e for k, e in pe.items() if e is not None}
                pos = _positional(s, FakeOperand)
                kw = call_kwargs(s, FakeOperand)
                if s["kernel"] == "matmul_mxfp8":
                    t = T.resolve_matmul_mxfp8_configs(*pos, overlays=[overlay], **kw)
                    e = overlay[s["keys"][0]]
                    self.assertEqual(t["TILES_IN_BLOCK_M"], e["TILES_IN_BLOCK_M"])
                    self.assertEqual(t["rhs_matmul_tile_shape_logical"], (e["tile_k"], e["tile_n"]))
                    self.assertEqual(t["spill_reload"], e["spill_reload"])
                else:
                    kw.update(_tensor_kwargs_from_operands(s, FakeOperand))
                    c = T.resolve_matmul_mxfp8_backward_configs(*pos, overlays=[overlay], **kw)
                    hits = [c["input_grad_config"] is not None, c["weight_grad_config"] is not None]
                    self.assertEqual(hits, [k in overlay for k in s["keys"]])

    def test_default_entry_matches_builtin_cache(self):
        for s in self.sites:
            for k in s["keys"]:
                b = self.P.baseline_entry(k)
                if b and "TILES_IN_LOAD_K" not in b:
                    d = self.P.default_entry(s, k)
                    for n in ("TILES_IN_BLOCK_M", "TILES_IN_BLOCK_N", "TILES_IN_BLOCK_K", "TILES_IN_LOAD_M",
                              "TILES_IN_LOAD_N"):
                        self.assertEqual(d[n], b[n], (k, n))

    def test_manifest_end_to_end(self):
        import tempfile

        d = tempfile.mkdtemp()
        out = os.path.join(d, "m.json")
        kct.main(["manifest", "--dump", DUMP, DUMP, "--out", out, "--drop", "pe_1x32"])
        man = json.load(open(out))
        self.assertEqual(len(man["sites"]), 8)
        self.assertTrue(all(s["count"] == 2 for s in man["sites"]))
        self.assertTrue(all("pe_1x32" not in "".join(s["keys"]) for s in man["sites"]))
        kct.main(["manifest", "--dump", DUMP, "--out", out, "--drop-unsharded", "2560x5120"])
        man = json.load(open(out))
        self.assertEqual(len(man["dropped"]), 4)  # fwd + bwd, wrapX + 1x32 of the 2560x5120 linear
        # call_order: one kept site id per dumped call, in dump order; dropped sites are left out
        kept = {s["id"] for s in man["sites"]}
        self.assertEqual(len(man["call_order"]), sum(s["count"] for s in man["sites"]))
        self.assertTrue(set(man["call_order"]) == kept)
        recs = [r for r in kct.read_jsonl(DUMP) if "kernel" in r]
        sig_id = {s["fullsig"]: s["id"] for s in man["sites"]}
        self.assertEqual(man["call_order"], [sig_id[kct.record_sig(r)[1]] for r in recs if kct.record_sig(r)[1] in sig_id])


    def test_swaps_one_file_per_differing_component(self):
        import tempfile

        d = tempfile.mkdtemp()
        mp = os.path.join(d, "m.json")
        kct.main(["manifest", "--dump", DUMP, "--out", mp])
        man = json.load(open(mp))
        k0 = man["sites"][0]["keys"][0]
        bw = next(s for s in man["sites"] if s["kernel"] == "matmul_mxfp8_backward")
        e = {"TILES_IN_BLOCK_M": 2}
        a = {k0: e, bw["keys"][1]: e}
        b = {k0: e}  # differs only on the backward site's dW key
        pa, pb = os.path.join(d, "a.json"), os.path.join(d, "b.json")
        json.dump(a, open(pa, "w"))
        json.dump(b, open(pb, "w"))
        out = os.path.join(d, "sw")
        kct.main(["swaps", "--manifest", mp, "--base", pa, "--other", pb, "--out-dir", out])
        files = sorted(os.listdir(out))
        self.assertIn("swap_all.json", files)
        self.assertEqual(len(files), 2, files)
        self.assertEqual(json.load(open(os.path.join(out, "swap_all.json"))), b)


if __name__ == "__main__":
    unittest.main()
