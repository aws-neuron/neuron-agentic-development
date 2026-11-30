# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests of the moe_mxfp8 plugin and the engine paths it uses (proxy screening, many-phase
fused stage, framework JSON). The default-config tests need nki + nkilib importable (or
$KCT_NKILIB_SRC); the block-table test needs torch. No device.
"""

import json
import os
import sys
import tempfile
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
if os.environ.get("KCT_NKILIB_SRC"):
    sys.path.insert(0, os.environ["KCT_NKILIB_SRC"])

import kct  # noqa: E402
from plugins import moe_mxfp8 as P  # noqa: E402

try:
    from nkilib.experimental.moe_mxfp8.bwd import config as _bc  # noqa: F401

    HAVE_NKILIB = True
except Exception:  # noqa: BLE001
    HAVE_NKILIB = False
try:
    import torch  # noqa: F401

    HAVE_TORCH = True
except Exception:  # noqa: BLE001
    HAVE_TORCH = False

# Captured on trn3 from a 128-expert routed MoE (top-8, hidden 2048, expert FFN 768), TP4 x FSDP16
# SimpleFSDP MXFP8 by moe_capture/sitecustomize.py: one forward and one backward record.
REAL_DUMP = os.path.join(HERE, "data", "real_dump_moe128e_routed_tp4.jsonl")


def _site(kernel="mxfp8_moe_bwd", T=16384, E=128, D=2048, F=192, B=512, top_k=8, routed=True, scheme="1x32"):
    N = -(-T * top_k // B) + E
    ops = {"x_TD": {"shape": [T, D], "dtype": "bfloat16"}, "affinities_TE": {"shape": [T, E], "dtype": "bfloat16"},
           "gate_up_EFGD": {"shape": [E, F, 2, D], "dtype": "bfloat16"},
           "down_EDF": {"shape": [E, D, F], "dtype": "bfloat16"},
           "token_position_to_id": {"shape": [N * B], "dtype": "int32"},
           "block_to_expert": {"shape": [N, 1], "dtype": "int32"}}
    if kernel == "mxfp8_moe_bwd":
        ops["grad_output_TD"] = {"shape": [T, D], "dtype": "bfloat16"}
        ops["gate_up_proj_act_checkpoint_T"] = {"shape": [N, 2, B, F], "dtype": "bfloat16"}
    s = {"kernel": kernel, "operands": ops, "kwargs": {"block_size": B, "quant_scheme": scheme, "routed": routed}}
    s["keys"] = P.keys_for(s)
    s["fullsig"] = kct.record_sig(s)[1]
    s["id"] = "s01" if kernel == "mxfp8_moe_bwd" else "s00"
    return s


class TestKeys(unittest.TestCase):
    def test_keys_and_top_k_from_tables(self):
        s = _site()
        self.assertEqual(P._dims(s)["top_k"], 8)
        tag = "routed-1x32-T16384-D2048-F192-E128-N384-B512"
        self.assertEqual(s["keys"], [f"moe:{tag}:bwd:phase{i}@512" for i in range(1, 5)] + [f"moe:{tag}:bwd:wide"])
        self.assertEqual(P.keys_for(_site("mxfp8_moe_fwd")), [f"moe:{tag}:fwd:gate_up@512", f"moe:{tag}:fwd:down@512"])
        self.assertEqual(P.parse_key(s["keys"][2]), ("bwd", "phase3", 512))
        self.assertEqual(P.parse_key(s["keys"][4]), ("bwd", "wide", None))
        self.assertEqual(P.validate_site(s), [])

    def test_real_dump_keys_match(self):
        if not os.path.exists(REAL_DUMP):
            self.skipTest("no recorded dump")
        for r in kct.read_jsonl(REAL_DUMP):
            self.assertEqual(r["keys"], P.keys_for(r))
            self.assertEqual(P.validate_site(dict(r, fullsig="x")), [])

    def test_framework_json_matches_ntt_schema(self):
        s = _site()
        k = s["keys"]
        tuned = {k[0]: {"tile_n": 96, "TILES_IN_BLOCK_M": 4, "TILES_IN_BLOCK_N": 1, "TILES_IN_BLOCK_K": 2,
                        "TILES_IN_LOAD_M": 4, "TILES_IN_LOAD_N": 1},
                 k[4]: {"phase4_transpose_mode": "dma"}, k[3]: None}
        self.assertEqual(P.framework_json(tuned), {"backward": {
            "phase1_block_configs": {"512": tuned[k[0]]}, "phase4_transpose_mode": "dma"}})
        self.assertIsNone(P.tuning_text({k[0]: None}))

    def test_write_tuned_writes_ntt_file(self):
        s = _site()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "tuned.json")
            kct.write_tuned(path, {s["keys"][4]: {"phase4_transpose_mode": "dma"}})
            self.assertEqual(json.load(open(os.path.join(d, "tuned.ntt.json"))),
                             {"backward": {"phase4_transpose_mode": "dma"}})

    def test_proxy_keeps_rows_per_expert_and_keys(self):
        s = _site()
        p = P.proxy_site(s, 8)
        d = P._dims(dict(p, fullsig="x"))
        self.assertEqual((d["T"], d["E"], d["N"], d["top_k"]), (2048, 16, 48, 8))
        self.assertEqual(d["T"] * d["top_k"] / d["E"], 16384 * 8 / 128)
        self.assertEqual(p["operands"]["gate_up_proj_act_checkpoint_T"]["shape"][0], 48)
        self.assertIsNone(P.proxy_site(_site(E=32), 8))  # too few experts left


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class TestBlockTables(unittest.TestCase):
    def test_cpu_tables(self):
        import torch
        T, E, k, B = 1024, 4, 2, 256
        g = torch.Generator().manual_seed(0)
        m = P._routing(torch, T, E, k, g)
        tpi, b2e = P._block_tables_cpu(torch, m, k, B)
        N = -(-T * k // B) + E
        self.assertEqual(tuple(tpi.shape), (N * B,))
        self.assertEqual(tuple(b2e.shape), (N, 1))
        for e in range(E):  # every routed (token, expert) lands in one of e's blocks, in token order
            blocks = (b2e[:, 0] == e).nonzero().flatten()
            got = torch.cat([tpi[b * B:(b + 1) * B] for b in blocks])
            got = got[got >= 0]
            self.assertTrue(torch.equal(got, (m[:, e] != 0).nonzero().flatten().to(got.dtype)))
        self.assertEqual(int((tpi >= 0).sum()), T * k)


@unittest.skipUnless(HAVE_NKILIB, "needs nki + nkilib")
class TestCandidates(unittest.TestCase):
    def setUp(self):
        self.s = _site()
        self.k = self.s["keys"]

    def test_defaults_are_one_tile_per_block(self):
        e = P.default_entry(self.s, self.k[0])
        self.assertEqual((e["TILES_IN_BLOCK_M"], e["TILES_IN_BLOCK_N"], e["TILES_IN_BLOCK_K"]), (1, 1, 1))
        self.assertEqual(P.phase_default(self.s, self.k[0])["K"], 2048)

    def test_stock_legal_distinct_and_capped(self):
        for k in self.k[:4]:
            st = P.stock_entries(self.s, k, 16)
            self.assertLessEqual(len(st), 16)
            self.assertEqual(len({P.entry_sig(e) for e in st}), len(st))
            for e in st:
                self.assertTrue(P.legal(self.s, k, e)[0], (k, e))
        # phase 1's grid spans every legal M block (current nkilib splits phase 1's block rows, so
        # B=512 has 2 M tiles here) and K block 2 (a known k2 winner)
        grid = P.stock_entries(self.s, self.k[0], 1000)
        self.assertTrue(any(e["TILES_IN_BLOCK_M"] == 2 and e["TILES_IN_BLOCK_K"] == 2 and e["TILES_IN_BLOCK_N"] == 1
                            for e in grid))

    def test_wide_stock_covers_both_transpose_modes(self):
        st = P.stock_entries(self.s, self.k[4])
        self.assertIn({"phase4_transpose_mode": "dma"}, st)
        self.assertIn({"phase3_transpose_mode": "dma", "phase4_transpose_mode": "dma"}, st)

    def test_legality(self):
        k = self.k[0]
        base = P.default_entry(self.s, k)
        self.assertFalse(P.legal(self.s, k, dict(base, tile_m=64))[0])
        self.assertFalse(P.legal(self.s, k, dict(base, TILES_IN_BLOCK_M=3, TILES_IN_LOAD_M=2))[0])
        self.assertFalse(P.legal(self.s, k, dict(base, TILES_IN_LOAD_K=1))[0])  # backward
        self.assertFalse(P.legal(self.s, self.k[4], {"fast_dma_transpose": False})[0])  # routed

    def test_neighbors_and_ratios(self):
        k = self.k[1]
        fam = P.neighbor_moves(self.s, k, None)
        self.assertTrue(fam["bm"] and fam["bn"])
        for xs in fam.values():
            for e in xs:
                self.assertTrue(P.legal(self.s, k, e)[0])
        rs = P.ratio_moves(self.s, k, None)
        self.assertTrue(any("strided_copy_swizzle_1x32_ratio" in e for e in rs))
        fwd = _site("mxfp8_moe_fwd")
        self.assertTrue(any("TILES_IN_LOAD_K" in e for e in P.ratio_moves(fwd, fwd["keys"][0], None)))

    def test_plugin_candidates_vary_one_key(self):
        ranked = kct.ranked_for(self.s, P, {})
        a = types.SimpleNamespace(per_key_cap=None, top=None)
        for stage in ("stock", "neighbors", "ratios"):
            for t in P.candidates(self.s, stage, ranked, a):
                self.assertEqual(sum(v is not None for v in t.values()), 1, stage)


class TestEngineProxyAndFused(unittest.TestCase):
    def _man(self, d):
        s = _site()
        s["count"], s["calls"] = 48, 48
        man = {"sites": [s], "call_order": [s["id"]] * 48}
        p = P.proxy_site(s, 8)
        p.update(id=s["id"] + "p", proxy_of=s["id"], screen_only=True, keys=list(s["keys"]), count=48, calls=48)
        p["fullsig"] = kct.record_sig(p)[1]
        s["proxy"] = p["id"]
        man["sites"].append(p)
        path = os.path.join(d, "m.json")
        json.dump(man, open(path, "w"))
        return path, s, p

    def _plan(self, d, man, stage, results, **kw):
        out = os.path.join(d, f"jobs_{stage}.jsonl")
        a = types.SimpleNamespace(manifest=man, stage=stage, results=results, top=kw.get("top"), per_key_cap=None,
                                  reps=None, sites=None, tag=None, cross_cap=4, base_overlay=None, stop_gain=0.01,
                                  seed_context="best", screen_shared_everywhere=False, seed_json=None, include_json=None,
                                  exact=kw.get("exact", False), fused_keys=3, out=out)
        kct.cmd_plan(a)
        return kct.read_jsonl(out)

    def _res(self, sid, entries, lat, stage="stock", job=None):
        return {"job_id": job or f"{stage}:{sid}:{kct.short(kct.psig(entries))}:r0", "site_id": sid, "stage": stage,
                "entries": entries, "latency_us": lat, "status": "ok", "rep": 0}

    def test_screening_on_proxy_finals_on_exact(self):
        with tempfile.TemporaryDirectory() as d:
            man, s, p = self._man(d)
            res = os.path.join(d, "r.jsonl")
            open(res, "w").close()
            base = self._plan(d, man, "baseline", res)
            self.assertEqual({j["site_id"] for j in base}, {p["id"]})
            k = s["keys"]
            dflt = {x: None for x in k}
            rows = [self._res(p["id"], dflt, 100.0, "baseline"),
                    self._res(p["id"], dict(dflt, **{k[4]: {"phase4_transpose_mode": "dma"}}), 90.0),
                    self._res(p["id"], dict(dflt, **{k[2]: {"TILES_IN_BLOCK_M": 8}}), 95.0)]
            kct.write_jsonl(res, rows)
            fin = self._plan(d, man, "finals", res, top=2)
            self.assertEqual({j["site_id"] for j in fin}, {s["id"]})
            maps = {kct.psig(j["phase_entries"]) for j in fin}
            self.assertIn(kct.psig(dflt), maps)  # exact baseline
            self.assertIn(kct.psig(rows[1]["entries"]), maps)  # proxy's best
            self.assertEqual(len(maps), 3)
            ex = self._plan(d, man, "stock", res, exact=True) if HAVE_NKILIB else [{"site_id": s["id"]}]
            self.assertEqual({j["site_id"] for j in ex}, {s["id"]})

    def test_fused_many_keys_combines_top_gainers(self):
        with tempfile.TemporaryDirectory() as d:
            man, s, p = self._man(d)
            k = s["keys"]
            dflt = {x: None for x in k}
            e = lambda i: {"TILES_IN_BLOCK_M": i}  # noqa: E731
            rows = [self._res(p["id"], dflt, 100.0, "baseline")]
            for j, (key, lat) in enumerate(((k[0], 96.0), (k[1], 97.0), (k[2], 98.0), (k[3], 99.5))):
                rows += [self._res(p["id"], dict(dflt, **{key: e(2)}), lat),
                         self._res(p["id"], dict(dflt, **{key: e(4)}), lat + 1)]
            res = os.path.join(d, "r.jsonl")
            kct.write_jsonl(res, rows)
            jobs = self._plan(d, man, "fused", res)
            varied = set()
            for jb in jobs:
                varied |= {x for x, v in jb["phase_entries"].items() if v is not None}
            # context = best map (k0 at m2); top-3 gainers k1, k2, k3 vary (k0 has no better other) -> 27 combos
            # minus duplicates, plus the greedy all-winners map
            self.assertTrue({k[1], k[2], k[3]} <= varied)
            greedy = dict(dflt, **{k[0]: e(2), k[1]: e(2), k[2]: e(2), k[3]: e(2)})
            self.assertIn(kct.psig(greedy), {kct.psig(j["phase_entries"]) for j in jobs})
            self.assertLessEqual(len(jobs), 28)

    def test_emit_ignores_proxy_sites(self):
        with tempfile.TemporaryDirectory() as d:
            man, s, p = self._man(d)
            k = s["keys"]
            dflt = {x: None for x in k}
            win = dict(dflt, **{k[4]: {"phase4_transpose_mode": "dma"}})
            rows = []
            for r in range(3):
                rows.append(self._res(s["id"], dflt, 100.0 + r, "finals", job=f"finals:{s['id']}:a:r{r}"))
                rows.append(self._res(s["id"], win, 90.0 + r, "finals", job=f"finals:{s['id']}:b:r{r}"))
            res = os.path.join(d, "r.jsonl")
            kct.write_jsonl(res, rows)
            out = os.path.join(d, "tuned.json")
            a = types.SimpleNamespace(manifest=man, results=res, out=out, min_gain=0.01, min_n=3, stages="finals", base_overlay=None,
                                      image_tag=None)
            kct.cmd_emit(a)
            self.assertEqual(json.load(open(out)), {k[4]: {"phase4_transpose_mode": "dma"}})
            self.assertEqual(json.load(open(os.path.join(d, "tuned.ntt.json"))),
                             {"backward": {"phase4_transpose_mode": "dma"}})


DENSE_TAG = "dense-1x32-T65536-D4096-F1536-E1-N16-B4096"


def _fake_default(dims, key):
    return {"M": 0, "K": 0, "N": 0, "tile_m": 128, "tile_k": 512, "tile_n": 512, "TILES_IN_BLOCK_M": 1,
            "TILES_IN_BLOCK_N": 1, "TILES_IN_BLOCK_K": 1, "TILES_IN_LOAD_M": 1, "TILES_IN_LOAD_N": 1,
            "spill_reload": True, "enable_scale_packing": True, "TILES_IN_LOAD_K": None}


class TestTailLock(unittest.TestCase):
    def setUp(self):
        self._saved = (P._phase_default, P._tail_rows)
        P._phase_default, P._tail_rows = _fake_default, lambda B: [B // 4, B // 2]

    def tearDown(self):
        P._phase_default, P._tail_rows = self._saved

    def test_tails_take_the_whole_block_layout_and_keep_m(self):
        k = f"moe:{DENSE_TAG}:bwd:phase1@"
        e = {k + "4096": dict(_fake_default(None, None), TILES_IN_BLOCK_N=2, TILES_IN_BLOCK_M=8, TILES_IN_LOAD_M=8),
             k + "1024": {"TILES_IN_BLOCK_M": 2, "TILES_IN_LOAD_M": 2, "tile_n": 256}}
        out = P.lock_tails(e)
        self.assertEqual(out[k + "1024"]["TILES_IN_BLOCK_N"], 2)
        self.assertEqual(out[k + "1024"]["tile_n"], 512)
        self.assertEqual((out[k + "1024"]["TILES_IN_BLOCK_M"], out[k + "1024"]["TILES_IN_LOAD_M"]), (2, 2))
        self.assertEqual(out[k + "2048"]["TILES_IN_BLOCK_N"], 2)  # an unset tail gets a full locked entry
        self.assertEqual(out[k + "2048"]["TILES_IN_BLOCK_M"], 1)
        self.assertEqual(out[k + "4096"], e[k + "4096"])
        self.assertEqual(P.lock_tails(out), out)  # idempotent

    def test_default_whole_block_resets_a_tail_layout_change(self):
        k = f"moe:{DENSE_TAG}:bwd:phase2@"
        out = P.lock_tails({k + "1024": {"TILES_IN_BLOCK_K": 4, "TILES_IN_BLOCK_M": 4}})
        self.assertEqual(out[k + "1024"]["TILES_IN_BLOCK_K"], 1)
        self.assertEqual(out[k + "1024"]["TILES_IN_BLOCK_M"], 4)

    def test_no_lock_when_layouts_match_or_not_dense_1x32(self):
        same = {f"moe:{DENSE_TAG}:bwd:phase1@4096": {"TILES_IN_BLOCK_M": 8, "TILES_IN_LOAD_M": 8}}
        self.assertEqual(P.lock_tails(same), same)
        for tag in ("dense-wrapX-T65536-D4096-F1536-E1-N16-B4096", "routed-1x32-T16384-D2048-F192-E128-N384-B512"):
            e = {f"moe:{tag}:bwd:phase1@{tag.rsplit('B', 1)[1]}": {"TILES_IN_BLOCK_N": 2}}
            self.assertEqual(P.lock_tails(e), e)
        p3 = {f"moe:{DENSE_TAG}:bwd:phase3@4096": {"TILES_IN_BLOCK_N": 2}}
        self.assertEqual(P.lock_tails(p3), p3)

    def test_framework_json_ships_the_locked_tails(self):
        k = f"moe:{DENSE_TAG}:bwd:phase1@"
        ntt = P.framework_json({k + "4096": dict(_fake_default(None, None), TILES_IN_BLOCK_K=2)})
        cfgs = ntt["backward"]["phase1_block_configs"]
        self.assertEqual(sorted(cfgs), ["1024", "2048", "4096"])
        self.assertTrue(all(c["TILES_IN_BLOCK_K"] == 2 for c in cfgs.values()))


def _prequant_site(kernel="mxfp8_moe_fwd", T=8192, E=128, D=2048, F=384, B=256, top_k=8):
    N = -(-T * top_k // B) + E
    ops = {"x_TD": {"shape": [T, D], "dtype": "bfloat16"}, "affinities_TE": {"shape": [T, E], "dtype": "bfloat16"},
           "token_position_to_id": {"shape": [N * B], "dtype": "int32"},
           "block_to_expert": {"shape": [N, 1], "dtype": "int32"},
           "num_valid_tokens": {"shape": [1], "dtype": "int32"}}
    if kernel == "mxfp8_moe_fwd":  # quantize_experts, forward orientation
        enc = {"gate_up_data": [E, 2 * D // 4, F * 4], "gate_up_scales": [E, 2 * D // 32, F],
               "down_data": [E, F // 4, D * 4], "down_scales": [E, F // 32, D]}
    else:  # backward orientation
        enc = {"gate_up_data": [E, 2 * F // 4, D * 4], "gate_up_scales": [E, 2 * F // 32, D],
               "down_data": [E, D // 4, F * 4], "down_scales": [E, D // 32, F]}
        ops["grad_output_TD"] = {"shape": [T, D], "dtype": "bfloat16"}
        ops["gate_up_proj_act_checkpoint_T"] = {"shape": [N, 2, B, F], "dtype": "bfloat16"}
    ops.update({n: {"shape": sh, "dtype": "uint8"} for n, sh in enc.items()})
    s = {"kernel": kernel, "operands": ops,
         "kwargs": {"block_size": B, "quant_scheme": "1x32", "routed": True, "prequantized": True,
                    "num_static_block": 319}}
    s["keys"] = P.keys_for(s)
    s["fullsig"] = kct.record_sig(s)[1]
    return s


class TestPrequantized(unittest.TestCase):
    def test_dims_keys_and_validation(self):
        for kernel in ("mxfp8_moe_fwd", "mxfp8_moe_bwd"):
            s = _prequant_site(kernel)
            d = P._dims(s)
            self.assertEqual((d["E"], d["F"], d["D"], d["top_k"], d["N"]), (128, 384, 2048, 8, 384))
            self.assertTrue(P.shape_tag(s).endswith("-B256-pq"))
            self.assertEqual(P._tag_dims(P.shape_tag(s))["F"], 384)
            self.assertEqual(P.validate_site(s), [])

    def test_proxy_scales_the_encodings(self):
        p = P.proxy_site(_prequant_site("mxfp8_moe_bwd"), 8)
        self.assertEqual(p["operands"]["down_data"]["shape"][0], 16)
        self.assertEqual(p["operands"]["gate_up_scales"]["shape"][0], 16)
        self.assertEqual(P._dims(p)["F"], 384)
        self.assertEqual(p["kwargs"]["num_static_block"], 40)


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class TestRouting(unittest.TestCase):
    def test_force_balance_is_exact(self):
        import torch
        m = P._routing(torch, 8192, 128, 8, torch.Generator().manual_seed(0), routing={"mode": "force_balance"})
        per = (m != 0).sum(0)
        self.assertTrue(bool((per == 512).all()))
        self.assertTrue(bool(((m != 0).sum(1) == 8).all()))
        self.assertEqual(P._live_rows(torch, m, 256), 256 * 256)

    def test_counts_are_exact_and_distinct(self):
        import torch
        g = torch.Generator().manual_seed(1)
        counts = torch.distributions.Multinomial(8192 * 8, torch.rand(128, generator=g) ** 3).sample().long()
        counts = counts.clamp(max=8192)
        counts[0] += 8192 * 8 - int(counts.sum())
        counts = [int(c) for c in counts]
        m = P._routing(torch, 8192, 128, 8, g, routing={"mode": "counts", "counts": counts})
        self.assertEqual([int(c) for c in (m != 0).sum(0)], counts)
        self.assertTrue(bool(((m != 0).sum(1) == 8).all()))
        self.assertTrue(torch.allclose(m.float().sum(1), torch.ones(8192), atol=1e-2))

    def test_proxy_counts_sum_and_bounds(self):
        counts = [512 + (i % 7) * 40 - 120 for i in range(128)]
        counts[0] += 8192 * 8 - sum(counts)
        out = P.proxy_counts(counts, 8, 1024 * 8, 1024)
        self.assertEqual((len(out), sum(out)), (16, 8192))
        self.assertTrue(all(0 <= c <= 1024 for c in out))


class TestRoutingTools(unittest.TestCase):
    def test_per_call_counts_divides_recompute(self):
        import moe_routing as R
        rows = [{"step": 3, "layer": "0.layers.0.moe", "counts": [4] * 4}]  # 2 per call, AC recompute doubles it
        self.assertEqual(R.per_call_counts(rows, tokens=4, top_k=2), {"0.layers.0.moe": [2] * 4})
        with self.assertRaises(SystemExit):
            R.per_call_counts([{"step": 3, "layer": "x", "counts": [3, 4]}], tokens=4, top_k=2)
        self.assertEqual(R.live_blocks([0, 256, 257, 512], 256), 1 + 1 + 2 + 2)

    @unittest.skipUnless(HAVE_TORCH, "needs torch")
    def test_capture_hook_dumps_step_counts(self):
        import importlib.util
        import torch
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "routing.jsonl")
            spec = importlib.util.spec_from_file_location(
                "kct_capture_test", os.path.join(os.path.dirname(HERE), "moe_capture", "sitecustomize.py"))
            cap = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cap)  # no KCT_* env: installs no import hook

            class Moe(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.register_buffer("tokens_per_expert_E", torch.zeros(4))

            mod = types.ModuleType("fake_trainer")

            class Trainer:
                def __init__(self):
                    self.model_parts, self.step = [torch.nn.Sequential(Moe())], 1

                def forward_backward_step(self, *, n):
                    self.model_parts[0][0].tokens_per_expert_E.add_(torch.tensor([n, 0.0, 1.0, 2.0]))
                    return n

            Trainer.__module__ = mod.__name__
            mod.Trainer = Trainer
            os.environ["KCT_MOE_ROUTING_DUMP"] = path
            try:
                cap._patch_trainer(mod)
            finally:
                del os.environ["KCT_MOE_ROUTING_DUMP"]
            t = Trainer()
            self.assertEqual(t.forward_backward_step(n=3.0), 3.0)
            t.step = 2
            t.forward_backward_step(n=5.0)
            rows = [json.loads(x) for x in open(path)]
        self.assertEqual([(r["step"], r["layer"], r["counts"]) for r in rows],
                         [(1, "0.0", [3, 0, 1, 2]), (2, "0.0", [5, 0, 1, 2])])


# MoE-32E-biased-swish TP2 (E=32, D=2880, F=1440/rank, top_k=4): Swish with the clamps NTT's biased-Swish experts pass (limit 7, the up
# window shifted by the +1 baked into the up bias) and gate/up + down biases, as moe_capture records them.
BIASED_SWISH_CLAMPS = {"activation": "swish", "gate_clamp_upper": 7.0, "up_clamp_lower": -6.0, "up_clamp_upper": 8.0}


def _biased_swish_site(kernel="mxfp8_moe_fwd", T=8192, E=32, D=2880, F=1440, B=512, top_k=4):
    s = _site(kernel, T=T, E=E, D=D, F=F, B=B, top_k=top_k)
    s["kwargs"].update(BIASED_SWISH_CLAMPS)
    s["operands"]["down_bias_ED"] = {"shape": [E, D], "dtype": "bfloat16"}
    if kernel == "mxfp8_moe_fwd":
        s["operands"]["gate_up_bias_EGF"] = {"shape": [E, 2, F], "dtype": "bfloat16"}
    else:
        s["operands"]["grad_gate_up_bias_out_EGF"] = {"shape": [E, 2, F], "dtype": "bfloat16"}
        s["operands"]["grad_down_bias_out_ED"] = {"shape": [E, D], "dtype": "bfloat16"}
    s["keys"] = P.keys_for(s)
    s["fullsig"] = kct.record_sig(s)[1]
    return s


def _torchtitan_swiglu(torch, x, alpha=1.702, limit=7.0):
    """torchtitan's clamped-Swish expert activation ``swiglu`` (interleaved gate/up, up + 1), copied verbatim."""
    x_glu, x_linear = x[..., ::2], x[..., 1::2]
    x_glu = x_glu.clamp(min=None, max=limit)
    x_linear = x_linear.clamp(min=-limit, max=limit)
    out_glu = x_glu * torch.sigmoid(alpha * x_glu)
    return torch.addcmul(out_glu, out_glu, x_linear)


class TestSwiGLUSites(unittest.TestCase):
    def test_biased_swish_sites_validate_and_keep_their_keys(self):
        for kernel in ("mxfp8_moe_fwd", "mxfp8_moe_bwd"):
            s = _biased_swish_site(kernel)
            self.assertEqual(P.validate_site(s), [])
            self.assertEqual(s["keys"], P.keys_for(_site(kernel, T=8192, E=32, D=2880, F=1440, B=512, top_k=4)))
            self.assertEqual(P._dims(s)["top_k"], 4)
            self.assertTrue(P._swiglu(s)["bias"])
            self.assertIn("act=swish bias clamps=7.0/-6.0/8.0", P.describe(s)[0])
        self.assertEqual(P._names(_biased_swish_site("mxfp8_moe_bwd"))[-2:], ["db_gate_up", "db_down"])
        self.assertEqual(P._names(_site()), ["dx", "daff", "dw_gate_up", "dw_down"])
        bad = _biased_swish_site()
        bad["kwargs"]["activation"] = "gelu"
        self.assertTrue(P.validate_site(bad))

    def test_proxy_of_32_experts_needs_scale_4(self):
        s = _biased_swish_site("mxfp8_moe_bwd")
        self.assertIsNone(P.proxy_site(s, 8))  # 4 experts left: below PROXY_MIN_EXPERTS
        d = P._dims(P.proxy_site(s, 4))
        self.assertEqual((d["T"], d["E"], d["N"], d["top_k"]), (2048, 8, 24, 4))

    def test_kernel_args_follow_the_kernel_signature(self):
        class Caller:
            kernel_arg_names = ["x", "w", "block_size", "num_valid_tokens", "gate_and_up_proj_bias", "down_proj_bias"]
        a = types.SimpleNamespace(shape=(1,), dtype="x")
        # NTT passes the biases by keyword ahead of num_valid_tokens
        got = P._signature_order(Caller(), ("X", "W"), {"block_size": 512, "gate_and_up_proj_bias": "GUB",
                                                         "down_proj_bias": "DNB", "num_valid_tokens": a})
        self.assertEqual(got, ["X", "W", 512, a, "GUB", "DNB"])
        self.assertEqual(P._signature_order(object(), (1,), {"k": 2}), [1, 2])


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class TestSwiGLUReference(unittest.TestCase):
    def _operands(self, T=64, E=2, D=32, F=16, k=1):
        import torch
        g = torch.Generator().manual_seed(3)
        x = torch.randn(T, D, generator=g)
        gu = torch.randn(E, F, 2, D, generator=g) / D ** 0.5
        down = torch.randn(E, D, F, generator=g) / F ** 0.5
        gub = torch.randn(E, 2, F, generator=g) * 4  # past the clamps on many elements
        dnb = torch.randn(E, D, generator=g)
        m = P._routing(torch, T, E, k, g).float()
        grad_out = torch.randn(T, D, generator=g)
        return x, m, gu, down, grad_out, gub, dnb

    def test_forward_matches_torchtitan_biased_swish(self):
        import torch
        x, m, gu, down, grad_out, gub, dnb = self._operands()
        out = P._golden(torch, x, m, gu, down, grad_out, gub, dnb, **BIASED_SWISH_CLAMPS)[0]
        want = torch.zeros_like(out)
        for e in range(m.shape[1]):
            # torchtitan's interleaved gate/up; NTT bakes the +1 into the up bias and shifts the up window by 1
            pre = torch.stack([x @ gu[e, :, 0].T + gub[e, 0], x @ gu[e, :, 1].T + gub[e, 1] - 1], -1).flatten(-2)
            want += ((_torchtitan_swiglu(torch, pre) @ down[e].T + dnb[e]) * m[:, e:e + 1])
        self.assertTrue(torch.allclose(out, want, atol=1e-4, rtol=1e-4))
        clamped = (x @ gu[0, :, 0].T + gub[0, 0] > 7).float().mean()
        self.assertGreater(float(clamped), 0.02)  # the clamps are exercised

    def test_bias_gradients_are_analytic_and_masked_by_the_clamps(self):
        import torch
        x, m, gu, down, grad_out, gub, dnb = self._operands()
        r = P._golden(torch, x, m, gu, down, grad_out, gub, dnb, **BIASED_SWISH_CLAMPS)
        self.assertEqual(len(r), 7)
        db_gu, db_dn = r[5], r[6]
        for e in range(m.shape[1]):
            rows = m[:, e] != 0
            w = grad_out[rows] * m[rows, e:e + 1]  # the router score scales the down output, bias included
            self.assertTrue(torch.allclose(db_dn[e], w.sum(0), atol=1e-4))
            gate = x[rows] @ gu[e, :, 0].T + gub[e, 0]
            up = x[rows] @ gu[e, :, 1].T + gub[e, 1]
            gc, uc = gate.clamp(max=7.0), up.clamp(-6.0, 8.0)
            s = torch.sigmoid(1.702 * gc)
            dh = w @ down[e]
            d_gate = dh * uc * (s + 1.702 * gc * s * (1 - s)) * (gate <= 7.0)
            d_up = dh * gc * s * ((up >= -6.0) & (up <= 8.0))
            self.assertTrue(torch.allclose(db_gu[e, 0], d_gate.sum(0), atol=1e-3, rtol=1e-4))
            self.assertTrue(torch.allclose(db_gu[e, 1], d_up.sum(0), atol=1e-3, rtol=1e-4))

    def test_silu_reference_unchanged(self):
        import torch
        x, m, gu, down, grad_out, _, _ = self._operands()
        r = P._golden(torch, x, m, gu, down, grad_out)
        self.assertEqual(len(r), 5)
        want = sum((torch.nn.functional.silu(x @ gu[e, :, 0].T) * (x @ gu[e, :, 1].T)) @ down[e].T * m[:, e:e + 1]
                   for e in range(m.shape[1]))
        self.assertTrue(torch.allclose(r[0], want, atol=1e-5))

    def test_bias_draws_leave_the_other_operands_alone(self):
        import torch
        plain, biased = _site(T=1024, E=8, D=64, F=32, B=256, top_k=4), _biased_swish_site(T=1024, E=8, D=64, F=32, B=256)
        a = P._inputs(torch, plain, torch.Generator().manual_seed(0))
        b = P._inputs(torch, biased, torch.Generator().manual_seed(0))
        self.assertNotIn("gub", a)
        self.assertEqual((tuple(b["gub"].shape), tuple(b["dnb"].shape)), ((8, 2, 32), (8, 64)))
        for n in a:
            self.assertTrue(torch.equal(a[n], b[n]), n)

    def test_comparable_carries_the_bias_gradients(self):
        import torch
        s = _biased_swish_site("mxfp8_moe_bwd", T=1024, E=8, D=64, F=32, B=256)
        t = P._inputs(torch, s, torch.Generator().manual_seed(0))
        out = [torch.zeros(1024, 64), torch.zeros(1024 * 8, 1), torch.zeros(8, 64, 2, 32), torch.zeros(8, 32, 64),
               torch.ones(8, 2, 32), torch.ones(8, 64)]
        got = P._comparable(s, out, t)
        self.assertEqual(sorted(got), sorted(P._names(s)))
        ref = P._comparable_ref(s, [o.clone() for o in out[:1]] + [out[1], out[2].permute(0, 3, 2, 1),
                                                                     out[3].transpose(1, 2), out[4], out[5]], t)
        self.assertTrue(torch.equal(ref["db_down"], got["db_down"]))

    def test_backward_layouts_follow_the_capture(self):
        import torch
        s = _biased_swish_site("mxfp8_moe_bwd", T=1024, E=8, D=64, F=32, B=256)
        s["kwargs"].update(gate_up_natural=True, down_natural=True)
        ctx = types.SimpleNamespace(site=s, dev=P._inputs(torch, s, torch.Generator().manual_seed(0)))
        P._add_bwd_layouts(ctx)
        t = ctx.dev
        self.assertTrue(torch.equal(t["gu_bwd"], t["gu"]) and torch.equal(t["down_bwd"], t["down"]))
        self.assertTrue(t["gu_bwd"].permute(0, 3, 2, 1).is_contiguous())  # what NTT's backward tests
        self.assertTrue(t["down_bwd"].transpose(1, 2).is_contiguous())
        ctx2 = types.SimpleNamespace(site=_biased_swish_site("mxfp8_moe_bwd", T=1024, E=8, D=64, F=32, B=256),
                                     dev={"gu": t["gu"], "down": t["down"]})
        P._add_bwd_layouts(ctx2)
        self.assertNotIn("gu_bwd", ctx2.dev)


class TestChoose(unittest.TestCase):
    def test_shared_key_combo_past_the_top_cut_and_baseline_always_kept(self):
        # Site a's 13 fastest maps all set the shared key k differently from anything site b measured;
        # only a's 14th map (and the baseline) is consistent with b. The pick must still be found.
        base_a, base_b = dict(entries={"k": None, "a": None}, med=100.0), dict(entries={"k": None}, med=100.0)
        a = {str(i): dict(entries={"k": {"x": i}, "a": None}, med=10.0 + i) for i in range(13)}
        a["hit"], a["base"] = dict(entries={"k": {"x": 99}, "a": None}, med=50.0), base_a
        b = {"hit": dict(entries={"k": {"x": 99}}, med=40.0), "base": base_b}
        comp = [{"id": "a"}, {"id": "b"}]
        pick, obj, base_obj = kct.choose(comp, {"a": a, "b": b}, {"a": base_a, "b": base_b}, {"a": 1, "b": 1},
                                         max_per_site=12)
        self.assertEqual((obj, base_obj), (200.0, 200.0))  # top-12 cut: only the baseline combo remains
        pick, obj, _ = kct.choose(comp, {"a": a, "b": b}, {"a": base_a, "b": base_b}, {"a": 1, "b": 1})
        self.assertEqual(obj, 90.0)


class TestProxyCountsAndChooseCap(unittest.TestCase):
    def test_proxy_counts_length_is_e_div_scale(self):
        counts = list(range(1, 129))  # 128 experts
        for scale in (6, 8):
            out = P.proxy_counts(counts, scale, total=sum(counts) // scale, T=10_000)
            self.assertEqual(len(out), 128 // scale)
            self.assertEqual(sum(out), sum(counts) // scale)

    def test_choose_caps_exhaustive_search(self):
        import kct
        comp = [{"id": f"s{i}"} for i in range(5)]
        base = {s["id"]: dict(entries={}, med=100.0) for s in comp}
        opts = {s["id"]: {j: dict(entries={}, med=50.0 + j) for j in range(40)} for s in comp}
        pick, obj, base_obj = kct.choose(comp, opts, base, {s["id"]: 1 for s in comp})
        self.assertEqual(obj, 5 * 50.0)  # the best maps survive the cap
        self.assertLess(obj, base_obj)


class TestIngraphWeights(unittest.TestCase):
    SITES = [{"id": "s0", "calls": 96}, {"id": "s1", "calls": 48}]

    def test_consistent_counts_follow_the_profile_silently(self):
        import contextlib
        import io

        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            w = kct.ingraph_weights(self.SITES, {"s0": 96, "s1": 48})
        self.assertEqual(w, {"s0": 96.0, "s1": 48.0})
        self.assertEqual(err.getvalue(), "")

    def test_pooled_counts_warn_but_keep_the_weights(self):
        import contextlib
        import io

        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            w = kct.ingraph_weights(self.SITES, {"s0": 96, "s1": 4})  # s1 profiled far fewer calls
        self.assertIn("WARNING", err.getvalue())
        self.assertEqual(w["s0"], 96 * 12.0)  # unchanged formula: n * max(calls / n)


if __name__ == "__main__":
    unittest.main()
