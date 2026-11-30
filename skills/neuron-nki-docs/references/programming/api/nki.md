# nki

The `nki` module provides the top-level entry points for compiling and running NKI kernels.
Use the `jit` decorator to compile a kernel for NeuronDevices,
`simulate` / `multi_rank_simulate` to run a kernel in the CPU simulator for
debugging, or `execute` / `multi_rank_execute` to run a kernel on Neuron
hardware without a machine learning framework.

## NKI Decorators

Compile and run decorated kernels on Neuron hardware.

| Symbol | Summary |
| --- | --- |
| [jit](api-nki-tools.md#nki-jit) | Just-in-time compile a top-level NKI function to run on NeuronDevices. |

## NKI Simulator

Run a kernel on the CPU without Neuron hardware.

| Symbol | Summary |
| --- | --- |
| [simulate](api-nki-tools.md#nki-simulate) | Create a CPU-simulated version of an NKI kernel. |
| [multi_rank_simulate](api-nki-tools.md#nki-multi_rank_simulate) | Run a kernel across multiple ranks in one CPU process. |

## NKI Standalone

Run a kernel on Neuron hardware without a machine learning framework.

| Symbol | Summary |
| --- | --- |
| [execute](api-nki-tools.md#nki-execute) | Specializes a kernel into a NEFF (Neuron Executable File Format) and executes it on hardware. |
| [multi_rank_execute](api-nki-tools.md#nki-multi_rank_execute) | Specializes a kernel into a NEFF (Neuron Executable File Format) and executes it on hardware across multiple ranks. |
