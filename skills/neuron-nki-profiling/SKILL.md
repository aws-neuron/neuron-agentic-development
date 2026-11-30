---
name: neuron-nki-profiling
description: |
  This skill guides using the cli to generate NKI kernel profiles (NEFF + NTFF pairs) to analyze performance on Neuron hardware.
  Use when encountering "profile kernel", "capture execution trace",
  "generate NEFF", "get summary-json",
  or asking "how to profile NKI kernel".
argument-hint: "[kernel file]"
---

# Profiling NKI Kernels

This skill provides a complete workflow for profiling NKI kernel execution on Trainium/Inferentia hardware using Neuron profiling tools.

## Quick Start

Minimal workflow to profile a kernel:

```bash
# 1. Run the kernel with runtime inspection on; the runtime writes every NEFF it loads under ./output
NEURON_RT_INSPECT_ENABLE=1 NEURON_RT_INSPECT_DEVICE_PROFILE=1 NEURON_RT_INSPECT_OUTPUT_DIR=./output \
    python my_kernel.py

# 2. Find the NKI kernel NEFF. On torch-neuronx's native "neuron" device a script that runs only
#    the kernel on the device leaves one neff_*.neff (see "Step 2: Execute Kernel")
NEFF_PATH=$(find ./output -name 'neff_*.neff' | head -1)
#    On the torch-xla device, skip the XLA-generated NEFFs instead:
#    NEFF_PATH=$(python3 scripts/identify-neffs.py ./output my_kernel_func_name)

# 3. Capture profile with neuron-explorer, then take the NTFF it wrote (its name depends on the flags, see Step 4)
neuron-explorer capture -n $NEFF_PATH -s profile.ntff --profile-nth-exec=2 --enable-dge-notifs
NTFF_PATH=$(ls -t *.ntff | head -1)

# 4. View results with neuron-explorer
neuron-explorer view --output-format summary-json -n $NEFF_PATH -s $NTFF_PATH
```

The workflow generates two key artifacts:
- **NEFF file**: Compiled kernel binary, generated during execution
- **NTFF file**: Execution trace captured by neuron-explorer

## Where outputs go (the shared project-root contract)

`$NEURON_PROJECT_ROOT` names the PROJECT directory this analysis belongs to; everything this
skill generates lands under `<root>/agent_artifacts/`, and it defaults to the cwd, so an ordinary
interactive run needs no extra input. It is the SAME input the rest of this family takes — the
parallelism-planner and hardware-entitlement skills accept it as `--project-root`, the
vllm-neuron profiling skill writes its profiles under it — which is what lets one run's plan,
per-operator floor, profile and ingested parquet sit in a single evidence trail instead of four
unrelated directories.

```
an explicit `-s` / output path you pass to neuron-explorer   (if given)
  else $NEURON_PROJECT_ROOT/agent_artifacts/data/profiles/<run-name>/   (NEFF, NTFF, summary JSON)
    else $PWD/agent_artifacts/data/profiles/<run-name>/   (NEFF, NTFF, summary JSON)
```

The relative paths in the examples below (`./profiles/run_001/profile_exec_2.ntff`) are relative to the project root. Capture must run on the Trainium box that owns the device, so when that box is not your project directory, pass the output path explicitly and copy the pair back into `<root>/agent_artifacts/data/profiles/` — the querying skill then finds it where every other skill looks.

## Prerequisites

Before profiling kernels, resolve the NKI virtual environment path:

1. Check environment: `echo $NKI_VENV_PATH`
2. If empty, read `.claude/nki-dev-suite.local.md` and extract `nki_venv_path` from YAML frontmatter
3. If still not found, report: "NKI_VENV_PATH not configured. Set the environment variable or create .claude/nki-dev-suite.local.md with nki_venv_path in frontmatter."

Activate before running any profiling commands:
```bash
source $NKI_VENV_PATH/bin/activate
```

**Hardware requirement:** Profiling requires execution on actual Trainium/Inferentia hardware.

## Complete Profiling Workflow

### Step 1: Set Environment Variables

Add these environment variables in your Python script before kernel execution:

```python
import os

# Enable runtime inspection and device profiling
os.environ['NEURON_RT_INSPECT_ENABLE'] = '1'
os.environ['NEURON_RT_INSPECT_DEVICE_PROFILE'] = '1'
os.environ['NEURON_RT_INSPECT_OUTPUT_DIR'] = './output'

# Compiler flags for target hardware
os.environ['NEURON_CC_FLAGS'] = '--target trn2 --lnc 1' # use lnc=2 if explicitely told to.
# Runtime LNC, matching --lnc. Set it before importing torch_neuronx, which otherwise sets 2 on trn2;
# an NKI kernel called without brackets then fails to compile with NCC_EVRF066 (kernel LNC=2, neuronx-cc LNC=1).
os.environ['NEURON_LOGICAL_NC_CONFIG'] = '1'

# Pin to a specific neuron core(s) to avoid conflicts with concurrent sessions
os.environ['NEURON_RT_VISIBLE_CORES'] = '0' # '0,1', '0-1'
```

| Environment Variable | Description |
|---------------------|-------------|
| `NEURON_RT_INSPECT_ENABLE` | Enable runtime inspection |
| `NEURON_RT_INSPECT_DEVICE_PROFILE` | Enable device-level profiling |
| `NEURON_RT_INSPECT_OUTPUT_DIR` | Directory for NEFF output |
| `NEURON_LOGICAL_NC_CONFIG` | Physical cores per NeuronCore for the runtime; must match `--lnc` (torch-neuronx sets it to 2 on trn2 when unset) |
| `NEURON_RT_VISIBLE_CORES` | Pin to specific core(s) — prevents contention when multiple agents profile concurrently |

### Step 2: Execute Kernel

Run your kernel script. This compiles and executes the kernel, generating the NEFF file in the output directory.

```bash
python my_kernel.py
```

**Important: Compute references on CPU.** If the test script computes a reference result (e.g., `torch.matmul` for comparison), do it on CPU — not on the XLA device. Every XLA graph compiled on-device generates a separate NEFF. Running reference operations on-device creates extra NEFFs that make it hard to identify the NKI kernel's NEFF.

```python
# CORRECT: Reference on CPU — generates only the NKI kernel NEFF
expected = torch.relu(torch.matmul(lhs.cpu(), rhs.cpu()))
result = my_nki_kernel(lhs, rhs)  # Only this generates a NEFF

# WRONG: Reference on device — generates an extra NEFF
expected = torch.relu(torch.matmul(lhs, rhs))  # Compiles to its own NEFF!
result = my_nki_kernel(lhs, rhs)                # Another NEFF
```

The runtime creates a subdirectory with instance and process ID naming:
```
./output/
└── i-0823210096b01e7ec_pid_1187583/
    └── neff_*_vnc_0.neff
```

On torch-neuronx's native `neuron` device (torch-neuronx 2.13: an NKI kernel called on tensors
moved with `.to("neuron")`, or a model run with `torch.compile(backend="neuron")`), each kernel
the script runs leaves one NEFF (a reference computed on the device adds its own), one folder
deeper. The runtime adds a barrier NEFF of its own and writes no NTFF there (Step 4 captures one):
```
./output/
├── i-<instance>_pid_<pid>/<session>/neff_<id>_vnc_0.neff
└── neffs/barrier_<hash>.neff
```
torch-neuronx also keeps every NEFF it compiles, with or without the inspect variables, in
`$TORCH_NEURONX_NEFF_CACHE_DIR` (default `/tmp/neff_cache`) as `<xx>/<yy>/<hash>.neff`;
`neuron-explorer capture -n` takes these files as they are.

### Step 3: Create Dedicated Profile Folder

Create a dedicated folder for this profiling iteration. This prevents confusion when comparing multiple optimization attempts:

```bash
mkdir -p ./profiles/run_001
```

Organize profile iterations:
```
./profiles/
├── run_001/              # Baseline profiling
│   ├── profile_exec_2.ntff
│   └── metrics.json
├── run_002/              # After first optimization
│   ├── profile_exec_2.ntff
│   └── metrics.json
└── run_003/              # After second optimization
```

### Step 4: Capture Profile with neuron-explorer

Locate the NKI kernel NEFF and capture execution profile:

```bash
# Find the NKI kernel NEFF. On torch-neuronx's native "neuron" device, the script's one neff_*.neff:
NEFF_PATH=$(find ./output -name 'neff_*.neff' | head -1)
# On the torch-xla device, find it by function name (skips XLA-generated NEFFs):
# NEFF_PATH=$(python3 scripts/identify-neffs.py ./output my_kernel_func_name)

# Capture profile trace
neuron-explorer capture \
    -n $NEFF_PATH \
    -s ./profiles/run_001/profile.ntff \
    --profile-nth-exec=2 \
    --enable-dge-notifs

# Take the NTFF capture wrote
NTFF_PATH=$(ls -t ./profiles/run_001/*.ntff | head -1)
```

| Flag | Description |
|------|-------------|
| `-n` | Path to NEFF file |
| `-s` | Output path for NTFF trace file |
| `--profile-nth-exec=2` | Profile the 2nd execution (skip warmup) |
| `--enable-dge-notifs` | Enable DMA engine notifications for detailed analysis |

Capture names the NTFF after `-s` and the flags. The 1st execution keeps the name and execution N
adds `_exec_<N>`, so `--profile-nth-exec=2` writes `./profiles/run_001/profile_exec_2.ntff`. A
multi-worker (collectives) capture also adds `_rank_<worker>`, as in `profile_rank_0_exec_2.ntff`.
Pass `$NTFF_PATH` to `view`, not a name typed by hand.

### Step 5: View Results with neuron-explorer (JSON)

Generate a JSON summary of the profile results:

```bash
neuron-explorer view \
    --output-format summary-json \
    -n $NEFF_PATH \
    -s $NTFF_PATH
```

This outputs structured JSON with all metrics, as one object keyed by the trace name
(`device_profile_profile_exec_2`); `.[]` selects it. Times are in seconds, and `*_percent` fields
are fractions (0.98 = 98%). Parse for specific values:

```bash
neuron-explorer view \
    --output-format summary-json \
    -n $NEFF_PATH \
    -s $NTFF_PATH | jq '.[] | .total_time'
```

**Common JSON queries:**

```bash
# Get the kernel's run time in seconds
jq '.[] | .total_time'

# Get all engine utilizations
jq '.[] | {tensor: .tensor_engine_active_time_percent, vector: .vector_engine_active_time_percent}'

# Get memory metrics
jq '.[] | {hbm_read: .hbm_read_bytes, hbm_write: .hbm_write_bytes}'

# Check if memory-bound or compute-bound
jq '.[] | {intensity: .mm_arithmetic_intensity, peak_ratio: .peak_flops_bandwidth_ratio}'
```

Save the full JSON output for later comparison:

```bash
neuron-explorer view \
    --output-format summary-json \
    -n $NEFF_PATH \
    -s $NTFF_PATH > ./profiles/run_001/metrics.json
```

### Step 6: Querying the profile and/or profile analysis (optional)

For detailed analysis of the kernel profile, use the /neuron-nki-profile-querying skill. It allows for high level performance bounds analysis, as well as zoomed in, instruction level
investigation of specific inefficiencies through python on parquet. 

## Output Directory Structure

Understanding the generated file structure:

```
./output/                                    # NEURON_RT_INSPECT_OUTPUT_DIR
└── i-0823210096b01e7ec_pid_1187583/        # Instance ID + process ID
    ├── neff_307444798579300_vnc_0.neff     # One NEFF per compiled XLA graph
    ├── neff_324387526933418_vnc_0.neff     # (may include non-NKI NEFFs)
    ├── 307444798579300_vnc_0.ntff          # Matching execution traces
    ├── 324387526933418_vnc_0.ntff
    └── ntrace.pb                           # System trace metadata

./profiles/                                  # Organized profile iterations
├── run_001/
│   ├── profile_exec_2.ntff                 # Execution trace
│   └── metrics.json                        # Summary metrics
├── run_002/
│   └── ...
```

The instance/pid subdirectory naming (`i-xxx_pid_xxx`) is automatic and includes the EC2 instance ID and process ID for traceability.

## NEFF Identification

When the output directory contains multiple NEFFs (from multiple on-device operations), use the included `identify-neffs.py` script to identify which NEFF belongs to which kernel:

```bash
# List all NEFFs with identification
python3 scripts/identify-neffs.py ./output/i-*_pid_*/
# Output:
#   [NKI:matmul_relu] ./output/.../neff_389250674131083_vnc_0.neff
#     inputs: ['lhs_T', 'rhs', 'tmp.4']  outputs: ['output.51']
#     ntff: ./output/.../389250674131083_vnc_0.ntff
#   [XLA:broadcast,dot,maximum] ./output/.../neff_418708643727628_vnc_0.neff

# Find a specific kernel by name (useful with multiple NKI kernels)
NEFF_PATH=$(python3 scripts/identify-neffs.py ./output/i-*_pid_*/ matmul_relu)
```

**How it works:** Each NEFF embeds its compile workdir path (`/tmp/.../neuroncc_compile_workdir/<uuid>/`). The script reads the HLO module in that workdir. NKI kernels appear as `custom-call` ops with `AwsNeuronCustomNativeKernel` and carry a base64-encoded JSON blob containing `func_name`, `input_names`, and `output_names`.

**Limitation:** Depends on compile workdirs in `/tmp/` still existing. Run promptly after kernel execution.
NEFFs from torch-neuronx's native `neuron` device name no `neuroncc_compile_workdir`, and
torch-neuronx deletes the folder it compiles them in, so the script prints `[XLA:unknown]` for each
of them and finds no kernel by name. There, run only the kernel on the device and take its one
`neff_*.neff` (Quick Start step 2).

## Key Metrics Quick Reference

| Metric | Description | Target |
|--------|-------------|--------|
| `total_time` | Kernel execution time (s) | Lower is better |
| `tensor_engine_active_time_percent` | TensorE utilization, a fraction (0.98 = 98%) | >0.9 for compute-bound |
| `hbm_read_bytes` | HBM read traffic | Minimize |
| `hbm_write_bytes` | HBM write traffic | Minimize |
| `mm_arithmetic_intensity` | FLOPs per byte of memory traffic | Compare to peak ratio |

## Comparing Optimization Iterations

When optimizing a kernel, compare metrics across iterations:

```bash
# Baseline measurement
neuron-explorer view --output-format summary-json \
    -n $NEFF -s ./profiles/baseline/profile_exec_2.ntff > ./profiles/baseline/metrics.json

# After optimization
neuron-explorer view --output-format summary-json \
    -n $NEFF -s ./profiles/optimized/profile_exec_2.ntff > ./profiles/optimized/metrics.json

# Compare latencies
echo "Baseline: $(jq '.[] | .total_time' ./profiles/baseline/metrics.json) s"
echo "Optimized: $(jq '.[] | .total_time' ./profiles/optimized/metrics.json) s"
```

**Optimization tracking table:**

| Iteration | Change | Latency (ms) | TensorE (%) |
|-----------|--------|--------------|-------------|
| Baseline | - | 1.23 | 45% |
| Larger tiles | Increased tile 64→128 | 0.95 | 72% |
| Double buffer | Added prefetching | 0.78 | 89% |

Keep notes on what changed between iterations to correlate optimizations with metric improvements.

## Complete Example

See `examples/basic-profiling-workflow.py` for a complete end-to-end profiling script demonstrating all steps: environment setup, kernel execution, NEFF identification, profile capture, and JSON metric extraction.

## Configuration

**Required settings:**

| Setting | Source | Description |
|---------|--------|-------------|
| `nki_venv_path` | `.claude/nki-dev-suite.local.md` or `NKI_VENV_PATH` | Python venv with neuronx packages |

**Environment variables (set in kernel script):**

| Variable | Value | Purpose |
|----------|-------|---------|
| `NEURON_RT_INSPECT_ENABLE` | `1` | Enable runtime inspection |
| `NEURON_RT_INSPECT_DEVICE_PROFILE` | `1` | Enable device profiling |
| `NEURON_RT_INSPECT_OUTPUT_DIR` | Path | NEFF output directory |

## Related Skills

| Skill | Purpose |
|-------|---------|
| `/neuron-nki-profile-querying` | Detailed profile querying and analysis |
| `/neuron-explorer-profile-schema` | Reference for the parquet schema produced by `neuron-explorer` |
| `/neuron-nki-debugging` | Debug compilation errors |
| `/neuron-nki-docs` | Look up API documentation |
| `/neuron-nki-writing` | Write NKI kernels |

## Troubleshooting

**Multiple NEFFs generated (can't tell which is the NKI kernel):**
- **Primary fix**: Compute reference operations (e.g., `torch.matmul`) on CPU, not on the XLA device. Each on-device XLA graph generates its own NEFF.
- **Identify NEFFs**: Use `python3 scripts/identify-neffs.py ./output` to list all NEFFs with their type (NKI vs XLA) and kernel names. See the [NEFF Identification](#neff-identification) section for details.
- **Match NEFF to NTFF**: Each NEFF `neff_<ID>_vnc_0.neff` has a matching trace `<ID>_vnc_0.ntff` in the same directory.

**No NEFF file generated:**
- On torch-neuronx's native `neuron` device the NEFF is one folder deeper: `find ./output -name 'neff_*.neff'`
- Verify `NEURON_RT_INSPECT_ENABLE=1` is set before imports
- Check `NEURON_RT_INSPECT_OUTPUT_DIR` path exists and is writable
- Ensure kernel actually executed (print forces XLA compilation)
- Confirm you are on Trainium/Inferentia hardware: `neuron-ls`

**neuron-explorer capture fails:**
- Verify running on Trainium/Inferentia hardware
- Check NEFF file path is correct with `ls -la <path>`
- Ensure neuronx packages are installed in venv
- Check sufficient disk space for NTFF file

**Empty or minimal profile data:**
- Use `--profile-nth-exec=2` to skip warmup execution
- Add `--enable-dge-notifs` for detailed DMA analysis
- Verify kernel ran successfully before profiling
- Check NTFF file size is non-trivial: `ls -lh profile_exec_2.ntff`

**Latency varies between runs:**
- Use `--profile-nth-exec=2` or higher to skip warmup
- Ensure system is not under other load
- Run multiple iterations and average results
- Check for thermal throttling in profile output
