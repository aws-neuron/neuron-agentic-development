# Collectives data (nad-collectives/1)

The measured collective latencies the planner prices from. One file per platform and LNC, named by the hardware
constants file's `collective_calibration`: `trn2_collectives_lnc2.json`, `trn3_collectives_lnc1.json`,
`trn3_collectives_lnc2.json`. `collectives.schema.json`, next to this file, is the machine-readable schema, and
`load_hardware` refuses a file that breaks it.

## Terms

| term | meaning |
|---|---|
| chip | one Trainium chip; a Trainium2 chip has 8 NeuronCores, so it holds 4 ranks at LNC2 and 8 at LNC1 |
| node | one trn2.48xlarge or one Trn3.PDS node: 16 chips |
| rank | one logical NeuronCore; ranks are numbered chip by chip, so rank r sits on chip r divided by ranks per chip |
| group | the ranks that run one collective call together, starting at a rank and stepping by a constant stride |
| stride | the gap between consecutive ranks of a group: 1 for a contiguous group, TP for a DP column |
| placement | on_chip: all ranks on one chip; contiguous: consecutive ranks over several chips; one_rank_per_chip: one rank on each chip it touches; cross_chip: anything else |
| concurrent groups | how many groups of the same shape ran the collective at the same time |

## Format

A file holds measurements only: a header and a list of records, one record per operation, group size and stride.

```json
{
  "schema": "nad-collectives/1",
  "platform": "trn2",
  "lnc": 2,
  "latency_unit": "microseconds",
  "statistic": "p50",
  "size_convention": "nccom-test size(B)",
  "sizes_bytes": [256, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216, 67108864, 268435456, 1073741824],
  "records": [
    {
      "operation": "all_reduce",
      "group_size": 4,
      "stride": 1,
      "placement": "on_chip",
      "concurrent_groups": 1,
      "latency_us": [8.0, 8.1, 8.2, 8.5, 10.6, 12.5, 19.4, 41.8, 129.0, 521.0, 3384.9, 13453.9],
      "source": {"kind": "perf-bot", "suite": "trn2_48xl_4r_lnc2_allinc", "cadence": "nightly", "date": "2026-10-14",
                 "runtime_commit": "kaena-runtime/develop@6532241932", "suite_commit": "NcclLatencyTests@9c723d9 (groups verified)"}
    }
  ]
}
```

`sizes_bytes` is the one size grid for every record in the file. `latency_us` has one entry per grid size: the
measured latency, or `null` (N/A) where the source did not measure that size. A size follows nccom-test's size(B):

| operation | size(B) is |
|---|---|
| all_reduce | the per-rank buffer, input equals output |
| all_gather | the gathered output; each rank contributes size / group size |
| reduce_scatter | the per-rank input; each rank keeps size / group size |
| all_to_all, all_to_all_v | the per-rank input (uniform counts for all_to_all_v) |

## Schema

| field | rule |
|---|---|
| header | exactly `schema`, `platform`, `lnc`, `latency_unit` (microseconds), `statistic` (p50), `size_convention`, `sizes_bytes` (the 12 sizes above) and `records` |
| `operation` | all_reduce, all_gather, reduce_scatter, all_to_all or all_to_all_v |
| `group_size`, `stride`, `concurrent_groups` | integers; a group of at least 2 ranks that fits in one node, with its concurrent groups |
| `placement` | the placement of {0, stride, ..., (group_size - 1) x stride}; checked against the node's ranks per chip |
| `statistic` | optional; absent means the header's p50; `avg` marks a source that published only a mean |
| `latency_us` | 12 entries, each a positive number or `null`, at least two measured |
| `p99_us` | optional, 12 entries, `null` where not measured, each at least the latency |
| `source` | see below; required on every record |

A second record for the same operation, group size and stride is refused.

## Source of collection

Every record comes from [nccom-test](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/tools/neuron-sys-tools/nccom-test.html),
the Neuron collective-communication benchmark, run one of two ways:

- **perf-bot** (`"kind": "perf-bot"`): the ect-trn-perf-bot nightly, which runs nccom-test for each suite of
  NcclLatencyTests. The source names the suite, cadence, date, runtime commit and suite commit. Its values are
  copied unchanged; only the 12 grid sizes are kept.
- **hand-measured** (`"kind": "hand-measured"`): our own nccom-test run with the flags and replica-group file of the
  matching perf-bot suite. The source names the tool, host and date, is marked `"provisional": true`, and lists any
  flag that differs in `deviations` and the suite that will replace it in `replaced_by`.

A perf-bot record replaces a hand-measured one for the same group when the nightly covers it.
