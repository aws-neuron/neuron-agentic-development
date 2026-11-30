# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests of step_profile.py on a synthetic parquet export (needs pandas + pyarrow)."""

import io
import os
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

try:
    import pandas as pd

    import step_profile
except ImportError:  # pragma: no cover
    pd = None


@unittest.skipIf(pd is None, "needs pandas + pyarrow")
class StepProfileTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = os.path.join(self.tmp.name, "i-0_nc_0_session_0")
        os.makedirs(self.dir)
        ms = 1_000_000
        # Execution 0: a 10 ms graph; 1-2: two runs of a 1 ms eager graph.
        pd.DataFrame(
            {
                "execution_index": [0, 1, 2],
                "neff_name": ["big.neff", "small.neff", "small.neff"],
                "execution_start_ts": [0, 20 * ms, 30 * ms],
                "execution_end_ts": [10 * ms, 21 * ms, 31 * ms],
            }
        ).to_parquet(os.path.join(self.dir, "ExecutionInfo.parquet"))
        # An all-to-all-v inside execution 0, an all-gather in execution 1.
        pd.DataFrame(
            {
                "id": [1, 2],
                "start_ts": [2 * ms, 20 * ms + 100],
                "end_ts": [6 * ms, 20 * ms + 600_100],
                "duration_ns": [4 * ms, 600_000],
                "operation": ["ALLTOALL_V", "ALLGATHER"],
                "replica_group": ["[[0,1,2,3]]", "[[0,1]]"],
                "dtype": ["bf16", "bf16"],
                "output_size": [64e6, 8e6],
                "bus_bandwidth": [8e9, 100e9],
            }
        ).to_parquet(os.path.join(self.dir, "CcOp.parquet"))
        # Execution 0: an MoE forward instruction 0-2 ms, an HLO add 7-8 ms, a NOP that must be ignored.
        pd.DataFrame(
            {
                "execution_index": [0, 0, 0],
                "start_ts": [0, 7 * ms, 3 * ms],
                "end_ts": [2 * ms, 8 * ms, 5 * ms],
                "opcode": ["MATMUL", "TENSOR_TENSOR", "NOP"],
                "hlo_name": ["", "%add.1 = add(%a, %b)", ""],
                "nki_source_location": [
                    "nkilib/experimental/moe_mxfp8/fwd/x.py:10",
                    None,
                    None,
                ],
            }
        ).to_parquet(os.path.join(self.dir, "Instruction_0.parquet"))

    def tearDown(self):
        self.tmp.cleanup()

    def run_cmd(self, fn, **kw):
        out = io.StringIO()
        with redirect_stdout(out):
            fn(types.SimpleNamespace(dir=self.tmp.name, **kw))
        return out.getvalue()

    def test_execs_groups_repeated_neffs(self):
        text = self.run_cmd(step_profile.cmd_execs, top=5)
        self.assertIn("3 executions, device sum 12.0 ms", text)
        self.assertRegex(text, r"small\.neff\s+2\s+2\.00")

    def test_cc_assigns_collectives_to_executions(self):
        text = self.run_cmd(step_profile.cmd_cc, graphs=1)
        self.assertIn("== execution 0: 1 CC ops, 4.0 ms", text)
        self.assertIn("ALLTOALL_V", text)
        self.assertIn("== execution other: 1 CC ops, 0.6 ms", text)

    def test_timeline_attributes_buckets_and_idle(self):
        text = self.run_cmd(step_profile.cmd_timeline, exec=[0], bucket_us=500, top=10)
        self.assertRegex(text, r"2\.0 ms .*nki:moe_fwd")
        self.assertRegex(text, r"1\.0 ms .*hlo:add")
        self.assertRegex(text, r"5\.0 ms .*idle")  # 2-7 ms: only the NOP runs

    def test_timeline_reads_a_single_file_export(self):
        os.rename(os.path.join(self.dir, "Instruction_0.parquet"), os.path.join(self.dir, "Instruction.parquet"))
        text = self.run_cmd(step_profile.cmd_timeline, exec=[0], bucket_us=500, top=10)
        self.assertRegex(text, r"2\.0 ms .*nki:moe_fwd")

    def test_timeline_without_instruction_files_exits_clearly(self):
        os.remove(os.path.join(self.dir, "Instruction_0.parquet"))
        with self.assertRaises(SystemExit) as cm:
            self.run_cmd(step_profile.cmd_timeline, exec=[0], bucket_us=500, top=10)
        self.assertIn("no Instruction*.parquet", str(cm.exception))

    def test_union_ms_merges_overlaps(self):
        self.assertEqual(
            step_profile.union_ms(
                [(0, 2_000_000), (1_000_000, 3_000_000), (5_000_000, 6_000_000)]
            ),
            4.0,
        )


if __name__ == "__main__":
    unittest.main()
