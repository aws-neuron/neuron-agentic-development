# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for ingraph_times.py: synthetic parquet export, plus the saved 32B-class dense decoder profile segments if present."""
import csv
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import ingraph_times as IT  # noqa: E402

try:
    import pandas  # noqa: F401
except ImportError:  # the synthetic-parquet tests need pandas + pyarrow
    pandas = None

# Optional real-data check: a tuning run dir with prof/k3/*_seg.csv and kct/<recipe>/manifest.json.
FRESH = os.environ.get("MXFP8_INGRAPH_TEST_RUN_DIR", "")
LIN = "qkv=2560x5120,o=5120x2048,w1=6400x5120,w3=6400x5120,w2=5120x6400"


def fwd_site(sid, n, k):
    return {
        "id": sid,
        "kernel": "matmul_mxfp8",
        "count": 1,
        "keys": [sid],
        "operands": {"lhs": {"shape": [8192, k]}, "rhs": {"shape": [n, k]}},
        "kwargs": {
            "lhs_is_swizzled": False,
            "rhs_is_swizzled": False,
            "fast_dma_transpose": True,
        },
    }


def bwd_site(sid, n, k, prequant=False):
    ops = {
        "output_grad": {"shape": [8192, n]},
        "input_activation": {"shape": [8192, k]},
        "weights": {"shape": [n // 4, k * 4] if prequant else [n, k]},
    }
    if prequant:
        ops["weight_scales"] = {"shape": [n // 32, k]}
    return {
        "id": sid,
        "kernel": "matmul_mxfp8_backward",
        "count": 1,
        "keys": [sid + "dx", sid + "dw"],
        "operands": ops,
        "kwargs": {"weights_is_swizzled": prequant},
    }


class TestWeightDims(unittest.TestCase):
    def test_layouts(self):
        self.assertEqual(IT.weight_dims(fwd_site("a", 2560, 5120)), (2560, 5120))
        pq = {
            "id": "p",
            "kernel": "matmul_mxfp8",
            "operands": {
                "lhs": {"shape": [8192, 5120]},
                "rhs": {"shape": [1280, 10240]},
            },
            "kwargs": {"rhs_scales": {"shape": [160, 2560]}, "lhs_is_swizzled": False},
        }
        self.assertEqual(IT.weight_dims(pq), (2560, 5120))
        self.assertEqual(IT.weight_dims(bwd_site("b", 2560, 5120)), (2560, 5120))
        self.assertEqual(
            IT.weight_dims(bwd_site("c", 2560, 5120, prequant=True)), (2560, 5120)
        )


@unittest.skipIf(pandas is None, "needs pandas + pyarrow")
class TestSyntheticParquet(unittest.TestCase):
    """2 layers; fwd order [a, b], bwd order [b, a]; fwd instructions attributed to mxfp_utils with
    empty hlo_name; a standalone quantize kernel (no MATMUL_MX) between fwd kernels; the bwd kernel
    has a 100 us internal pause (must not split at the bwd gap, must split at 20)."""

    def setUp(self):
        import pandas as pd

        rows = []

        def kernel(ex, t0, dur_us, gflop, src, pause_at=None):
            # 4 instructions spread over dur_us; the MATMUL_MX ones carry the flops
            ts = [t0 + int(dur_us * 1e3 * i / 4) for i in range(4)]
            for i, t in enumerate(ts):
                start = t + (100_000 if pause_at is not None and i >= pause_at else 0)
                rows.append(
                    dict(
                        execution_index=ex,
                        start_ts=start,
                        end_ts=start + int(dur_us * 1e3 / 4),
                        opcode="MATMUL_MX" if i % 2 == 0 else "DMA",
                        raw_flops=gflop * 1e9 / 2 if i % 2 == 0 else 0,
                        nki_source_location=src,
                        pcore_idx=0,
                        hlo_name="",
                    )
                )
            rows.append(
                dict(
                    execution_index=ex,
                    start_ts=t0,
                    end_ts=t0 + 1000,
                    opcode="X",
                    raw_flops=0,
                    nki_source_location=src,
                    pcore_idx=1,
                    hlo_name="",
                )
            )  # other core: ignored

        U = "/x/nkilib/experimental/mxfp_utils/mxfp8_utils/_load_apis.py:10"
        M = "/x/nkilib/experimental/matmul_mxfp8/matmul_mxfp8_generic_kernel.py:5"
        Q = "/x/nkilib/experimental/mxfp_utils/mxfp8_utils/_quantize.py:1"
        t = 0
        for layer in range(2):
            kernel(3, t, 400, 100.0, U)
            t += 1_000_000  # a fwd 400 us
            rows.append(
                dict(
                    execution_index=3,
                    start_ts=t - 500_000 + 450_000,
                    end_ts=t - 500_000 + 470_000,
                    opcode="QUANT",
                    raw_flops=0,
                    nki_source_location=Q,
                    pcore_idx=0,
                    hlo_name="",
                )
            )
            kernel(3, t, 300, 50.0, M)
            t += 1_000_000  # b fwd 300 us
        for layer in range(2):
            kernel(9, t, 900, 200.0, M, pause_at=2)
            t += 2_000_000  # b bwd (with pause)
            kernel(9, t, 1200, 400.0, M, pause_at=2)
            t += 2_000_000  # a bwd
        self.d = tempfile.mkdtemp()
        pd.DataFrame(rows).to_parquet(os.path.join(self.d, "Instruction_0.parquet"))
        self.man = os.path.join(self.d, "m.json")
        json.dump(
            {
                "sites": [
                    fwd_site("fa", 1000, 500),
                    fwd_site("fb", 2000, 500),
                    bwd_site("ba", 1000, 500),
                    bwd_site("bb", 2000, 500),
                ]
            },
            open(self.man, "w"),
        )
        self.spec = json.dumps(
            {
                "fwd": {"gap_us": 20, "order": ["a", "b"]},
                "bwd": {"gap_us": 300, "order": ["b", "a"]},
                "linears": {"a": [1000, 500], "b": [2000, 500]},
            }
        )

    def run_it(self, spec):
        out = os.path.join(self.d, "T.csv")
        IT.main(
            [
                "--manifest",
                self.man,
                "--layer-order",
                spec,
                "--profile",
                f"v1={self.d}",
                "--out",
                out,
            ]
        )
        return {r["site_id"]: r for r in csv.DictReader(open(out))}

    def test_sites_and_spans(self):
        rows = self.run_it(self.spec)
        self.assertEqual(sorted(rows), ["ba", "bb", "fa", "fb"])
        self.assertAlmostEqual(float(rows["fa"]["ingraph_us"]), 400, delta=1)
        self.assertAlmostEqual(float(rows["fb"]["ingraph_us"]), 300, delta=1)
        self.assertAlmostEqual(
            float(rows["bb"]["ingraph_us"]), 1000, delta=1
        )  # 900 + 100 us pause kept whole
        self.assertEqual(rows["fa"]["n"], "2")
        self.assertEqual(rows["ba"]["phase"], "bwd")

    def test_auto_from_call_order(self):
        """No layer order or shapes: the manifest's call order + per-site GFLOP attribute the same spans."""
        man = json.load(open(self.man))
        for site, gf in zip(man["sites"], (100.0, 50.0, 400.0, 200.0)):
            site["mx_gflop"] = gf
        man["call_order"] = ["fa", "fb"] * 2 + ["bb", "ba"] * 2
        json.dump(man, open(self.man, "w"))
        out = os.path.join(self.d, "T_auto.csv")
        IT.main(["--manifest", self.man, "--profile", f"v1={self.d}", "--out", out])
        rows = {r["site_id"]: r for r in csv.DictReader(open(out))}
        self.assertEqual(sorted(rows), ["ba", "bb", "fa", "fb"])
        self.assertAlmostEqual(float(rows["fa"]["ingraph_us"]), 400, delta=1)
        self.assertAlmostEqual(
            float(rows["bb"]["ingraph_us"]), 1000, delta=1
        )  # pause kept
        self.assertAlmostEqual(float(rows["ba"]["ingraph_us"]), 1300, delta=1)
        self.assertEqual(rows["fb"]["n"], "2")

    def test_wrong_bwd_gap_is_caught(self):
        bad = json.loads(self.spec)
        bad["bwd"][
            "gap_us"
        ] = 20  # splits each bwd kernel at its pause -> 8 invocations, positions inconsistent
        with self.assertRaises(SystemExit):
            self.run_it(json.dumps(bad))


@unittest.skipIf(pandas is None, "needs pandas + pyarrow")
class TestCallSiteInvocations(unittest.TestCase):
    """Exports with nki_call_site_id: adjacent kernels (no gap) stay apart, a fused backward's
    internal pause stays inside one invocation, and the same call site in the next layer splits."""

    def test_split_by_call_site(self):
        import pandas as pd

        rows = []

        def ins(ex, t_us, dur_us, site, gf=0.0):
            rows.append(
                dict(
                    execution_index=ex,
                    start_ts=int(t_us * 1e3),
                    end_ts=int((t_us + dur_us) * 1e3),
                    opcode="MATMUL_MX" if gf else "DMA",
                    raw_flops=gf * 1e9,
                    nki_source_location="/x/nkilib/experimental/matmul_mxfp8/k.py:1",
                    pcore_idx=0,
                    nki_call_site_id=site,
                )
            )

        for layer in range(2):
            t = layer * 10_000
            ins(1, t, 100, 7, 10.0)  # w1
            ins(1, t + 100, 100, 8, 10.0)  # w3, back to back with w1
            ins(1, t + 3000, 200, 9, 20.0)  # fused bwd dX phase
            ins(1, t + 3400, 200, 9, 20.0)  # ... dW phase after a 200 us pause
        d = tempfile.mkdtemp()
        pd.DataFrame(rows).to_parquet(os.path.join(d, "Instruction_0.parquet"))
        inv = IT.invocations_from_parquet(d)
        self.assertEqual([x[3] for x in inv], [10.0, 10.0, 40.0] * 2)
        self.assertAlmostEqual(inv[2][2], 600, delta=0.1)  # dX start .. dW end


@unittest.skipIf(pandas is None, "needs pandas + pyarrow")
class TestTrimToKernelBody(unittest.TestCase):
    """Early-issued DMA / sync instructions of a kernel sit before its body while the previous op runs
    (8B-class dense decoder, interleaved RoPE, TP4 wqkv fwd, 2026-10-30: lone instructions at 0 and 177 us, body 271.7-526.3 us).
    The span is the body; a dense non-MX prologue (fused backward quantize) still counts."""

    def write(self, rows):
        import pandas as pd

        d = tempfile.mkdtemp()
        pd.DataFrame(rows).to_parquet(os.path.join(d, "Instruction_0.parquet"))
        return d

    def rows(self, t0_us, spec, site=7):
        out = []
        for t, dur, n, mx_gf in spec:  # n instructions of dur us, back to back from t
            for i in range(n):
                s = t0_us + t + i * dur
                out.append(
                    dict(
                        execution_index=1,
                        start_ts=int(s * 1e3),
                        end_ts=int((s + dur) * 1e3),
                        opcode="MATMUL_MX" if mx_gf else "DMA",
                        raw_flops=(mx_gf / n) * 1e9 if mx_gf else 0.0,
                        nki_source_location="/x/nkilib/experimental/mxfp_utils/mxfp8_utils.py:1",
                        pcore_idx=0,
                        nki_call_site_id=site,
                    )
                )
        return out

    # lone early instructions at 0 and 177 us, body 271.7..526.3 us (254.6 us), a lone straggler after it
    WQKV = [(0.0, 1.0, 3, 0), (177.2, 1.0, 2, 0), (271.7, 0.5, 509, 52.5), (600.0, 1.0, 2, 0)]

    def test_call_site_path_trims_lone_leading_and_trailing_instructions(self):
        d = self.write(self.rows(0, self.WQKV) + self.rows(10_000, self.WQKV))
        inv = IT.invocations_from_parquet(d)
        self.assertEqual(len(inv), 2)
        for x in inv:
            self.assertAlmostEqual(x[2], 254.5, delta=0.6)
            self.assertAlmostEqual(x[3], 52.5, delta=0.1)

    def test_gap_path_trims_too(self):
        d = self.write(self.rows(0, self.WQKV))
        for gap in (IT.BWD_GAP_US, 1000):
            (x,) = IT.segments_from_parquet(d, gap)
            self.assertAlmostEqual(x[2], 254.5, delta=0.6)

    def test_dense_prologue_and_interior_pause_are_kept(self):
        # fused backward: 300-instruction quantize prologue (no MX), dX, 150 us pause, dW
        spec = [(0.0, 1.0, 300, 0), (300.0, 1.0, 400, 20.0), (850.0, 1.0, 400, 20.0)]
        d = self.write(self.rows(0, [(-200.0, 1.0, 2, 0)] + spec))  # plus lone early instructions
        (x,) = IT.invocations_from_parquet(d)
        self.assertAlmostEqual(x[2], 1250.0, delta=0.6)  # prologue start .. dW end
        self.assertAlmostEqual(x[3], 40.0, delta=0.1)


class TestAutoFullAC(unittest.TestCase):
    """Full AC: the backward graph re-runs the forward kernels (recompute) between backward kernels,
    and two forward sites have equal GFLOP (as w1/w3 and w2 do in an 8B-class dense decoder at TP4)."""

    def seg(self, ex, t_us, dur_us, gf):
        return (ex, int(t_us * 1e3), dur_us, gf)

    def test_recompute_in_backward_graph(self):
        segs, t = [], 0.0
        for _ in range(3):  # forward graph: x (50 GF), y (80 GF), z (80 GF)
            for dur, gf in ((100, 50.0), (200, 80.0), (210, 80.0)):
                segs.append(self.seg(1, t, dur, gf))
                t += 1000
        for _ in range(
            3
        ):  # backward graph per layer: recompute x, y, z, then bz, by (dX/dW split by a pause)
            for dur, gf in ((101, 50.0), (201, 80.0), (211, 80.0)):
                segs.append(self.seg(2, t, dur, gf))
                t += 1000
            for dur, gf in ((300, 160.0), (400, 160.0)):
                segs.append(self.seg(2, t, dur / 2, gf / 2))
                segs.append(self.seg(2, t + dur / 2 + 50, dur / 2 - 50, gf / 2))
                t += 1000
        wide = []
        for s in segs:  # 300 us split: dX/dW halves (50 us apart) join
            if (
                wide
                and s[0] == wide[-1][0]
                and s[1] - (wide[-1][1] + wide[-1][2] * 1e3) <= 300e3
            ):
                w = wide[-1]
                wide[-1] = (w[0], w[1], (s[1] + s[2] * 1e3 - w[1]) / 1e3, w[3] + s[3])
            else:
                wide.append(s)
        gflop = {"x": 50.0, "y": 80.0, "z": 80.0, "bz": 160.0, "by": 160.0}
        blocks = [["x", "y", "z"], ["x", "y", "z", "bz", "by"]]
        spans, matched = IT.attribute_auto(segs, wide, blocks, gflop, {"bz", "by"}, "t")
        self.assertEqual([(m[0], m[2]) for m in matched], [(1, 3), (2, 3)])
        self.assertEqual(len(spans["y"]), 6)  # 3 forward + 3 recompute
        self.assertAlmostEqual(spans["z"][0], 210, delta=0.1)
        self.assertAlmostEqual(spans["bz"][0], 300, delta=0.1)
        self.assertAlmostEqual(spans["by"][0], 400, delta=0.1)

    def test_periodic_blocks(self):
        seq = ["a", "b", "c", "c"] * 3 + ["t"] + ["d", "e"] * 4
        self.assertEqual(
            IT.periodic_blocks(seq),
            [(["a", "b", "c", "c"], 3), (["t"], 1), (["d", "e"], 4)],
        )


@unittest.skipUnless(
    os.path.exists(os.path.join(FRESH, "prof", "k3", "p_r2_base_20_seg.csv")),
    "fresh-agent segments not present",
)
class TestFreshProfiles(unittest.TestCase):
    """The fresh agent's 16-layer profiles (R1/R2, base and v1): the regressions it found by hand."""

    def rows(self, recipe):
        k3 = os.path.join(FRESH, "prof", "k3")
        out = os.path.join(tempfile.mkdtemp(), "T.csv")
        args = [
            "--manifest",
            os.path.join(FRESH, "kct", recipe, "manifest.json"),
            "--layer-order",
            "dense-decoder",
            "--linears",
            LIN,
            "--out",
            out,
        ]
        for v in ("base", "v1"):
            args += [
                "--segments",
                f"{v}={k3}/p_{recipe}_{v}_20_seg.csv,{k3}/p_{recipe}_{v}_300_seg.csv",
            ]
        IT.main(args)
        return {
            (r["variant"], r["site_id"]): float(r["ingraph_us"])
            for r in csv.DictReader(open(out))
        }

    def test_r1_w1w3_fused_bwd_regresses(self):
        t = self.rows("r1")
        self.assertEqual(len(t), 16)
        self.assertGreater(
            t[("v1", "s05")] / t[("base", "s05")], 1.08
        )  # ~3031 -> 3345 us (+10%)
        self.assertLess(t[("v1", "s00")], t[("base", "s00")])

    def test_r2_qkv_and_w1w3_fused_bwd_regress(self):
        t = self.rows("r2")
        self.assertGreater(
            t[("v1", "s11")] / t[("base", "s11")], 1.10
        )  # QKV bwd ~1460 -> 1644 us
        self.assertGreater(
            t[("v1", "s07")] / t[("base", "s07")], 1.05
        )  # w1/w3 bwd ~3327 -> 3665 us
        self.assertLess(t[("v1", "s05")], t[("base", "s05")])  # w2 bwd improves


class TestExportDir(unittest.TestCase):
    def test_descends_into_single_session_subdir(self):

        d = tempfile.mkdtemp()
        sub = os.path.join(d, "inst_pid_1_nc_0_session_0")
        os.makedirs(sub)
        open(os.path.join(sub, "Instruction_0.parquet"), "w").close()
        self.assertEqual(IT.export_dir(d), sub)
        self.assertEqual(IT.export_dir(sub), sub)


class TestAutoAttributionReorderAndPadding(unittest.TestCase):
    """14B-class dense decoder 1x32 two-GEMM run: the base profile matched no block because (a) the kernel pads K
    to 512, so MX GFLOP is up to 20% above the key's M x K x N, and (b) the compiler runs a backward
    layer's kernels in another order than the dump (qkv dW before qkv dX)."""

    @staticmethod
    def seg(ex, t, dur_us, gflop):
        return (ex, t, dur_us, gflop)

    def test_padded_targets(self):
        site = {"keys": ["2048x1280x5120_pe_1x32_pe_1x32"]}
        t = IT.site_gflop_targets(site)
        exact = 2 * 2048 * 1280 * 5120 / 1e9
        self.assertAlmostEqual(min(t), exact, places=3)
        self.assertAlmostEqual(max(t), exact * 1536 / 1280, places=3)  # K padded to 512: +20%

    def test_reordered_backward_layer_with_padding(self):
        # Forward site f (K=1280, padded on device), and a two-GEMM backward layer whose dump order
        # is o_dx o_dw q_dx q_dw but which runs q_dw before q_dx (not a rotation). A linear's dX and
        # dW have the same unpadded M x K x N; only dX (K = a model dim, padded to 512 on device) and
        # dW (K = tokens) differ, which is how the device order is recovered.
        sites = {
            "f": {"keys": ["2048x1280x5120_pe_1x32_pe_1x32"]},
            "o_dx": {"keys": ["2048x1280x2560_pe_1x32_pe_1x32"]},
            "o_dw": {"keys": ["1280x4096x2560_pe_1x32_pe_1x32"]},
            "q_dx": {"keys": ["2048x1792x5120_pe_1x32_pe_1x32"]},
            "q_dw": {"keys": ["1792x4096x5120_pe_1x32_pe_1x32"]},
        }
        targets = {k: IT.site_gflop_targets(v) for k, v in sites.items()}
        g = {k: IT.site_gflop(v) for k, v in sites.items()}
        dev = {"f": g["f"] * 1536 / 1280, "o_dx": g["o_dx"] * 1536 / 1280, "o_dw": g["o_dw"],
               "q_dx": g["q_dx"] * 2048 / 1792, "q_dw": g["q_dw"]}
        segs, t = [], 0
        for _ in range(4):  # forward graph
            segs.append(self.seg(1, t, 100, dev["f"]))
            t += 1e6
        for _ in range(4):  # backward graph, device order
            for sid, dur in (("o_dx", 110), ("o_dw", 120), ("q_dw", 130), ("q_dx", 140)):
                segs.append(self.seg(2, t, dur, dev[sid]))
                t += 1e6
        blocks = [["f"], ["o_dx", "o_dw", "q_dx", "q_dw"]]
        spans, matched = IT.attribute_auto(segs, [], blocks, targets, set(), "t")
        for sid, dur in (("f", 100), ("o_dx", 110), ("o_dw", 120), ("q_dw", 130), ("q_dx", 140)):
            self.assertEqual(len(spans[sid]), 4, sid)
            self.assertAlmostEqual(spans[sid][0], dur, delta=0.1, msg=sid)
        # the unpadded single-value GFLOP (the old behaviour) cannot match the padded graphs
        with self.assertRaises(SystemExit):
            IT.attribute_auto(segs, [], blocks, g, set(), "t")

    def test_dump_order_preferred_when_it_fits(self):
        segs = [(1, 0, 10, 50.0), (1, 1e6, 20, 50.0)] * 3
        segs = [(1, i * 1e6, d, gf) for i, (_, _, d, gf) in enumerate(segs)]
        spans, _ = IT.attribute_auto(segs, [], [["a", "b"]], {"a": 50.0, "b": 50.0}, set(), "t")
        self.assertEqual(spans["a"], [10.0, 10.0, 10.0])  # same GFLOP: assigned in dump order
        self.assertEqual(spans["b"], [20.0, 20.0, 20.0])


if __name__ == "__main__":
    unittest.main()
