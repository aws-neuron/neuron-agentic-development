"""CPU tests for titan_ab.py: step time, MFU, loss and hits from a synthetic titan.log."""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import titan_ab  # noqa: E402


def _log(step_s, mfu=13.0, hit=True, start=1):
    lines = ["[titan] 2026-10-27 10:00:00,000 - root - INFO - MXFP8 tuned matmul configs from /j.json on 180 linears\n",
             f"MXFP8_AUTOTUNE shape=8192x5120x2560 key=4096x5120x2560_dgt_fast_dgt_fast hit={hit}\n"]
    for s in range(start, start + 20):
        ms = int((s - start + 1) * step_s * 1000)
        t = f"2026-10-27 10:{ms // 60000:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
        lines.append(f"[titan] {t} - root - INFO - \x1b[31mstep: {s:2d}  \x1b[32mloss: {12 - s * 0.1:.5f}  "
                     f"\x1b[35mmfu: {mfu:.2f}%\x1b[39m\n")
    f = tempfile.NamedTemporaryFile("w", suffix=".log", delete=False)
    f.writelines(lines)
    f.close()
    return f.name


class TestTitanAB(unittest.TestCase):
    def test_resumed_run_counts_from_its_first_step(self):
        # A run resumed from a step-2000 checkpoint logs steps 2001..2020: same window, same loss steps.
        r = titan_ab.parse(_log(0.8, start=2001))
        self.assertAlmostEqual(r["step_s"], 0.8, places=3)
        self.assertEqual(r["intervals"], 11)
        self.assertEqual(len(r["loss"]), 3)

    def test_baselines_without_steps_do_not_crash(self):
        empty = tempfile.NamedTemporaryFile("w", suffix=".log", delete=False)
        empty.write("no steps here\n")
        empty.close()
        self.assertEqual(titan_ab.main([_log(0.8), "--baseline", empty.name, "--json"]), 0)

    def test_step_time_mfu_loss_and_hits(self):
        r = titan_ab.parse(_log(0.8, mfu=12.5))
        self.assertAlmostEqual(r["step_s"], 0.8, places=3)
        self.assertEqual(r["intervals"], 11)  # steps 10..20
        self.assertAlmostEqual(r["mfu"], 12.5)
        self.assertEqual(len(r["loss"]), 3)
        self.assertEqual(r["hit"], ["4096x5120x2560_dgt_fast_dgt_fast"])
        self.assertEqual(r["tuned_linears"], {"json": "/j.json", "n": 180})

    def test_main_reports_change_vs_baselines(self):
        out = []
        old = sys.stdout
        sys.stdout = type("W", (), {"write": lambda self, s: out.append(s), "flush": lambda self: None})()
        try:
            titan_ab.main([_log(0.76), "--baseline", _log(0.8, hit=False), _log(0.8, hit=False)])
        finally:
            sys.stdout = old
        self.assertIn("-5.0% vs baseline mean", "".join(out))


if __name__ == "__main__":
    unittest.main()
