# NKI Compile Configuration

## Overview

Two decisions determine how a compiled kernel uses the hardware: where each
tile is placed in SBUF, PSUM and HBM, and in which order the instructions run.
In the current flow, the compiler makes both decisions after it traces the
kernel, and the kernel has limited means to influence them. The new allocation
and scheduling flow gives the kernel developer control over allocation,
scheduling and other optimizations. [`nki.compiler.CompileConfig`](../programming/api/api-nki-compiler.md#nki-compiler-CompileConfig)
selects the flow and sets these controls for each kernel.

### Capabilities of the new flow

* **New allocation** (`allocation=Allocation.LINEAR`) places each tile when
  it is first written and frees it after its last read, so the lifetime of a
  tile follows from the kernel source.
* **New scheduling** (`scheduling=True`, together with the new allocation)
  orders the instructions, and the rest of compilation keeps that order.
* **Per-kernel optimizations.** Each kernel can enable optimizations that remove
  waits between DMA loads and compute, remove copies that the kernel does not
  need, and distribute work across engines. This page describes each
  optimization, the conditions in which it helps, and its cost.
* **Diagnostic out-of-memory errors.** When the new allocation runs out of
  memory, the error identifies the largest live buffer and lists the changes
  that can make the kernel fit.

### Availability and usage

The new flow is opt-in and experimental. The current flow is the default, and
a kernel that sets no `allocation` compiles in the current flow. Kernels
whose profile shows DMA loads that wait for compute, or the copies and engine
imbalance that the options on this page address, are the most likely to
benefit. To evaluate the new flow on a kernel, compare its runtime with the
current flow by following the steps in [How to tune a kernel](#how-to-tune-a-kernel).

To select the new flow, pass a [`nki.compiler.CompileConfig`](../programming/api/api-nki-compiler.md#nki-compiler-CompileConfig) to
[`nki.jit`](../programming/api/api-nki-tools.md#nki-jit). The following kernel uses the new allocation and enables
`prefetch_auto`:

```python
import nki
import nki.isa as nisa
import nki.language as nl
from nki.compiler import Allocation, CompileConfig

@nki.jit(
    compile_config=CompileConfig(allocation=Allocation.LINEAR, prefetch_auto=True)
)
def add_one_kernel(x):
    """out = x + 1."""
    tile = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=tile, src=x)
    result = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=result, data=tile, op0=nl.add, operand0=1.0)
    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=result)
    return out
```

The API reference of [`CompileConfig`](../programming/api/api-nki-compiler.md#nki-compiler-CompileConfig) describes every
option. This page covers the options that need more than a few sentences.

## Terminology

Allocation
   The assignment of an address in SBUF, PSUM or HBM to each tile, and the
   release of that address when the tile is no longer used.
Scheduling
   The order in which the instructions of the kernel are issued to the engines.
   A schedule must respect the dependencies between instructions.
Current flow
   The flow of a kernel that sets no `allocation`, or sets
   `allocation=Allocation.COLORING`. After the compiler traces the
   kernel, it allocates the tiles with graph coloring and schedules the
   instructions. *Current allocation* and *current scheduling* are these
   two steps.
New flow
   The flow of a kernel that sets `allocation=Allocation.LINEAR`. The tiles
   are allocated with linear scan before the rest of compilation. With
   `scheduling=True`, the instructions are also scheduled before the rest of
   compilation. *New allocation* and *new scheduling* are these two steps.
   Compiler messages say "NKI allocates" and "NKI schedules" for them, and
   "neuronx-cc allocation" for the current allocation.
Graph coloring allocation
   An allocation that considers the live ranges of all tiles together and
   assigns addresses so that tiles whose live ranges overlap do not share
   memory.
Linear scan allocation
   An allocation that visits the instructions in program order. It assigns an
   address to a tile at the tile's first write and releases the address after
   the tile's last read.
Live range
   The interval from a write that defines the data of a tile to the last read
   of that data. A tile that the kernel overwrites with unrelated data has more
   than one live range (see [split_reused_buffers](#split_reused_buffers)).
Data dependency
   A read-after-write order between two instructions: the second instruction
   reads data that the first one writes.
Anti-dependency
   A write-after-read order: an instruction must wait to overwrite memory until
   an earlier instruction has read it, although it needs no data from that
   instruction (see [Why loads wait for compute](#why-loads-wait-for-compute)).
Output dependency
   A write-after-write order between two instructions that write the same
   memory.
Allocation strategy
   The policy with which the new allocation selects an address in free memory,
   an [`AllocationMode`](../programming/api/api-nki-compiler.md#nki-compiler-AllocationMode) (see
   [Allocation strategies](#allocation-strategies)).
Prefetch tensor
   An SBUF tensor that a DMA fills before compute reads it, and that
   `prefetch_auto` places apart from the other tensors (see
   [prefetch_auto](#prefetch_auto)).

## Which option do I need?

Start from what you see in the kernel or in its profile (see
[Profile a NKI Kernel](../optimization/use-neuron-profile.md#profile-a-nki-kernel)). For a performance problem, try
`opt_level=OptLevel.O2` first: it turns on most of the options below at once.
If `O2` helps, you can turn on only the options that the kernel needs
instead.

| What you see | What to try | Needs | Details |
| --- | --- | --- | --- |
| A performance problem, and you do not know which option helps. | `opt_level=OptLevel.O2` | `LINEAR` | [Optimization levels](#optimization-levels) |
| A DMA load waits for compute that reads a tensor the load does *not* write. | `prefetch_auto=True` | `LINEAR` | [Why loads wait for compute](#why-loads-wait-for-compute) |
| A DMA load waits for compute that reads the *same* tensor the load writes, as in a loop that reuses one tile. | `split_reused_buffers=True` | `LINEAR` | [Why loads wait for compute](#why-loads-wait-for-compute) |
| The same wait as the row above, in the current flow. | `non_ssa_legalization=True` | current flow | [non_ssa_legalization](#non_ssa_legalization) |
| With `allocation=Allocation.LINEAR`, a write waits for a read of a different tensor that shares its memory. In the current flow, the default `AUTO` already acts on this wait. | `address_rotation=AddressRotation.ENABLE` | -- | [address_rotation](#address_rotation) |
| Copies only move data that the next instruction could read in place. | `tensor_copy_elim=True` | `LINEAR` | [tensor_copy_elim](#tensor_copy_elim) |
| The same data is loaded into SBUF more than once while the first copy is still there. | `dma_copy_elim=True` | `LINEAR` | [dma_copy_elim](#dma_copy_elim) |
| Copies or zero memsets of 1- or 2-byte data take a noticeable share of engine time. | `element_widening=True` | `LINEAR` | [element_widening](#element_widening) |
| One engine is busy while another engine that could run the same work is idle. | `engine_balancing=True` | `LINEAR` and `scheduling=True` | [engine_balancing](#engine_balancing) |
| The kernel fails to compile because too many registers are live at the same time. | `register_load_reuse=False` | `LINEAR` and `scheduling=True` | [register_load_reuse](#register_load_reuse) |
| The compiler removes an instruction that you need, such as a section you time on its own. | `dead_code_elim=False`; in the new flow also `remove_unused_instructions=False` and `remove_overwritten_writes=False` | -- | [Removing unused instructions](#removing-unused-instructions) |
| The new allocation fails with an out-of-memory error. | Change the kernel to fit, or `sbuf_allocation_fallback=True` | `LINEAR` | [Running out of memory](#running-out-of-memory) |

`LINEAR` is `allocation=Allocation.LINEAR`, and `--` means that the
option acts in every flow. The **Needs** column gives the settings in which an
option acts. With other settings, the option has no effect, or
`CompileConfig` raises `ValueError`. For the `LINEAR` rows, the table in
[Options that need the new flow](#options-that-need-the-new-flow) shows which of the two occurs.

### How to tune a kernel

1. Profile the kernel in the current flow, and keep the profile as the
   baseline.
2. Profile it with `allocation=Allocation.LINEAR` at the default
   `OptLevel.O1`. The new allocation alone can make a kernel faster or slower.
3. Profile it with `opt_level=OptLevel.O2` as well, and compare the runtime
   with both earlier profiles.
4. Profile it with `scheduling=True` added, at `OptLevel.O1` and at
   `OptLevel.O2`. The new scheduling changes the order of the instructions,
   so it can make a kernel faster or slower, and `engine_balancing` and
   `register_load_reuse` act only with it.
5. Take the fastest of these profiles. If it uses `O2`, find the options that
   make the difference: set one of the options that `O2` turns on to
   `False` at a time, and compare the runtime (see
   [Optimization levels](#optimization-levels)).
6. Keep only the options that make the kernel faster. Profile again after a
   large change to the kernel, because the best options can change.

## allocation, scheduling and opt_level

Select which compiler allocates and schedules this kernel, and at what
optimization level. The kernel below uses the new allocation and scheduling at
`OptLevel.O2`:

```python
import nki
import nki.isa as nisa
import nki.language as nl
from nki.compiler import Allocation, CompileConfig, OptLevel

@nki.jit(
    compile_config=CompileConfig(
        allocation=Allocation.LINEAR,
        scheduling=True,
        opt_level=OptLevel.O2,
    )
)
def add_one_per_tile(in_tensor):
    """out = in + 1, one (128, 512) tile at a time."""
    out = nl.ndarray(in_tensor.shape, dtype=in_tensor.dtype, buffer=nl.shared_hbm)
    for i in range(in_tensor.shape[0]):
        tile = nl.ndarray((128, 512), dtype=in_tensor.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=tile, src=in_tensor[i])
        result = nl.ndarray((128, 512), dtype=in_tensor.dtype, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=result, data=tile, op0=nl.add, operand0=1.0)
        nisa.dma_copy(dst=out[i], src=result)
    return out
```

### Valid combinations

| `allocation` | `scheduling` | Compile flow |
| --- | --- | --- |
| `None` | `None` or `False` | The default: the current flow. |
| `Allocation.COLORING` | `None` or `False` | The current flow. |
| `Allocation.LINEAR` | `None` or `False` | The new flow: new allocation, current scheduling. |
| `Allocation.LINEAR` | `True` | The new flow: new allocation and new scheduling. |

Any other combination raises `ValueError` when you create the
`CompileConfig`: `scheduling=True` needs `Allocation.LINEAR`.

`None` and `Allocation.COLORING` compile the kernel the same way today. Use
`None` to follow the default, which can change in a future release. Use
`Allocation.COLORING` to keep the current flow for this kernel when the
default changes, or when a framework integration selects another flow for
kernels that set no `allocation`.

### Options that need the new flow

Most options on this page change the new allocation or scheduling, so they act
only in the new flow. The table below gives the rules for all of them, and the
sections below do not repeat them. "Error" means that `CompileConfig` raises
`ValueError` when you set the option to a value other than its default.

| Options | `allocation` not set | `Allocation.COLORING` | `Allocation.LINEAR`, `scheduling` not `True` | `Allocation.LINEAR`, `scheduling=True` |
| --- | --- | --- | --- | --- |
| Allocation options: `split_reused_buffers`, `tensor_copy_elim`, `remove_unused_instructions`, `remove_overwritten_writes`, `sbuf_allocation_fallback` and the `experimental_*_allocation_mode` options | No effect (see the note below) | Error | Act | Act |
| `prefetch_auto`, `dma_copy_elim` and `element_widening` | No effect (see the note below) | No effect, no error | Act | Act |
| Scheduling options: `engine_balancing`, `register_load_reuse` and `experimental_scheduling_heuristic` | No effect (see the note below). Error with `scheduling=False`. | Error | Error | Act |

For `register_load_reuse`, a value other than its default is `False`.

When the kernel sets no `allocation`, it compiles in the default flow, which
is the current flow, and these options have no effect. A framework integration
can select the new flow for kernels that set no `allocation`. In that case,
the allocation options act as in the new flow. The scheduling options act only
when the framework also selects the new scheduling; otherwise they have no
effect, and no `ValueError` is raised.

Other rules:

* `non_ssa_legalization` acts only in the current flow. With
  `Allocation.LINEAR` it raises no error and gives no benefit; use
  `split_reused_buffers` there.
* `nki_alloc_fallback` acts only in the new flow. With
  `Allocation.COLORING` it raises no error and has no effect.
* `barrier_check`, `dead_code_elim` and `address_rotation` act in every
  flow.
* With `nki_alloc_fallback=True`, a kernel that runs out of memory in the new
  allocation is compiled in the current flow, and these options have no effect
  for it (see [nki_alloc_fallback](#nki_alloc_fallback)).
* The `experimental_*` options are experimental features (see
  [Experimental options](#experimental-options)).

For every option on this page:

* An optimization can make one kernel faster and another slower. Compare the
  runtime with and without it, and check its effect in a profile.
* The option is part of the compiled kernel, so a kernel compiled with it does
  not reuse a cached compilation without it.

### Running out of memory

If the new allocation runs out of memory, compilation raises the out-of-memory
error. The new allocation uses only the strategy that the kernel selects
(`RING` by default, see [Allocation strategies](#allocation-strategies)), and does
not try another strategy on its own. The error identifies the largest live
buffer and lists the changes that can make the kernel fit, best performance
first:

1. Change the kernel so that it fits, for example with smaller tiles or fewer
   tensors live at the same time. The kernel keeps the new allocation, the new
   scheduling and the overlap of loads and compute that its strategy gives.
2. Select a more compact strategy:
   `experimental_sbuf_allocation_mode=AllocationMode.FAST` or
   `AllocationMode.MAX_REUSE` (`experimental_hbm_allocation_mode` for HBM),
   or set `sbuf_allocation_fallback=True` to try them in turn. They use less
   memory, with less overlap of loads and compute (see
   [Allocation strategies](#allocation-strategies)). A kernel with many HBM tensors
   can also run out of device memory after it compiles; see
   [HBM under RING](#hbm-under-ring).
3. Use the current flow. `allocation=Allocation.COLORING` selects it for
   every compilation. `nki_alloc_fallback=True` selects it only when the new
   allocation runs out of memory (see
   [nki_alloc_fallback](#nki_alloc_fallback)). In both cases, the kernel
   loses the new allocation and scheduling.

### Optimization levels

| `opt_level` | Effect |
| --- | --- |
| `OptLevel.O0` | A predictable baseline. Each instruction that has no `engine=` and that more than one engine can run, `nisa.tensor_copy` included, runs on its default engine. `engine_balancing` has no effect. |
| `OptLevel.O1` (default) | The compiler chooses the engine of each `nisa.tensor_copy` that has no `engine=`. Other instructions that have no `engine=` run on their default engine, unless `engine_balancing` is on. |
| `OptLevel.O2` | `O1`, plus these options: [prefetch_auto](#prefetch_auto), [split_reused_buffers](#split_reused_buffers), [tensor_copy_elim](#tensor_copy_elim), [dma_copy_elim](#dma_copy_elim), [element_widening](#element_widening), and `address_rotation=AddressRotation.ENABLE` when [address_rotation](#address_rotation) is `AUTO`. With `scheduling=True`, also [engine_balancing](#engine_balancing). `O2` also removes work that the results of the kernel do not need, with `remove_unused_instructions` and `remove_overwritten_writes` (see [Removing unused instructions](#removing-unused-instructions)). |

Under `O2`, an option that you set explicitly works as follows:

* `prefetch_auto`, `split_reused_buffers`, `dma_copy_elim`,
  `element_widening`, `engine_balancing`, `tensor_copy_elim`,
  `remove_unused_instructions` and `remove_overwritten_writes` default to
  `None`, which follows the opt level: off at `O0` and `O1`, on at
  `O2`. `True` turns an option on at every level, and `False` keeps it
  off, also under `O2`.
* `address_rotation` defaults to `AUTO`, which `O2` changes to
  `ENABLE`. An explicit `ENABLE` or `DISABLE` is kept.

`O2` does not change the other options, such as `register_load_reuse`,
`non_ssa_legalization` and `dead_code_elim`.

`opt_level` applies only in the new flow. The current flow is the same at
every level. An explicit `engine=` on an instruction applies at every level.

### Nested kernels

A nested `@nki.jit` kernel runs inline in the top-level kernel and uses the
top-level kernel's configuration. If a nested kernel sets a `CompileConfig`
option, or `lnc`, to a value that differs from the top-level kernel's value,
the call raises `NkiValidationError`, also when both kernels would compile in
the same flow. Set `SpecializationConfig(allow_nested_config_override=True)`
on the top-level kernel to apply its configuration to the nested kernel with a
warning instead.

## Why loads wait for compute

A kernel that streams data through SBUF loads tile *i+1* while the engines
compute on tile *i*. The two overlap only when the tiles are at different SBUF
addresses. When the load destination is at an address that compute still
reads, the load must wait until the read is done before it overwrites the
memory. This wait is a write-after-read *anti-dependency*: the load needs no
data from the compute, only the memory.

On the critical path, these waits serialize loading and computing. The DMA
queue is idle until compute is done, then compute is idle until the load
lands, and the kernel takes about the sum of DMA and compute time instead of
the larger of the two. In a profile, DMA loads and compute take turns instead
of overlapping.

Two options remove these waits. The kernel source shows which one applies:

* The load writes a **different** tensor than the one compute reads, and the new
  allocation placed the two at the same address. `prefetch_auto` keeps load
  destinations apart from compute tensors (see
  [prefetch_auto](#prefetch_auto)).
* The load writes the **same** tensor that compute reads, as in a loop that
  reloads one tile every iteration. `split_reused_buffers` gives each reuse
  its own tensor (see [split_reused_buffers](#split_reused_buffers)). In the
  current flow, `non_ssa_legalization` does the same (see
  [non_ssa_legalization](#non_ssa_legalization)).

`OptLevel.O2` turns on `prefetch_auto` and `split_reused_buffers`.

Where the new allocation can place two tensors at one address depends on its
allocation strategy (see [Allocation strategies](#allocation-strategies)).

## prefetch_auto

`prefetch_auto` keeps DMA prefetch tensors apart from compute tensors in
SBUF, so a DMA that loads the next tile does not wait for compute still reading
the current one. It is off by default, and `OptLevel.O2` turns it on. It
removes the waits in [Why loads wait for compute](#why-loads-wait-for-compute) when the load and the
compute use different tensors.

### What it does

With `prefetch_auto` enabled, the compiler sorts SBUF tensors into two groups
and places each group in its own part of SBUF:

* **Prefetch tensors.** Every destination of a DMA that loads from HBM is a
  prefetch tensor. A tensor allocated with `nl.ndarray(..., prefetch=True)`
  is a prefetch tensor too.
* **Compute tensors.** Every other SBUF tensor.

A load into a prefetch tensor then seldom takes the memory of a compute tensor,
so it waits less often for compute to finish reading. The placement reduces
these waits; it does not remove them. A load still waits for the last read of
the tensor whose memory it takes:

* of an earlier prefetch tensor, when the prefetch tensors do not all fit in
  their part at different addresses;
* of an earlier compute tensor, when the soft bounds below let the load use
  memory that the compute tensor freed.

By default the compiler sizes the two parts itself, and their bounds are soft.
Prefetch tensors prefer the top half of SBUF, compute tensors the bottom
quarter, and both can use the quarter between them. When its part is full,
either group may use any memory the other group is not using at the time: a
prefetch tensor only has to stay above the live compute tensors, and a compute
tensor below the live prefetch tensors.

### Sizing the prefetch region

Set the `NKI_PREFETCH_RING_SIZE` environment variable to a number of bytes
per SBUF partition to give prefetch tensors a fixed region of that size at the
top of SBUF instead. The variable is not a per-kernel option: it applies to
every kernel the process compiles. For example:

```bash
NKI_PREFETCH_RING_SIZE=65536 python my_script.py
```

The bounds of this region are hard. Every prefetch tensor is placed in the
region and every compute tensor below it; compute tensors never use the region,
even when it is empty, and prefetch tensors never leave it, even when the rest
of SBUF is free. A prefetch tensor that does not fit makes the new allocation
fail with an error naming the prefetch region:

```text
error: Out of DMA prefetch region in sbuf while allocating 16384 bytes for a
prefetch buffer (prefetch region 8192 bytes/partition, 0 bytes live)
```

This error is an out-of-memory error of the new allocation (see
[Running out of memory](#running-out-of-memory)). Raise `NKI_PREFETCH_RING_SIZE` to
fit the tensor. Use the variable
when you know how much SBUF the kernel's prefetch tensors need: reserve that
much and leave the rest to compute.

### Marking tensors with prefetch=True

The compiler only recognizes DMA loads from HBM on its own. Mark a tensor with
`prefetch=True` when it is filled ahead of the compute that reads it but is
not a DMA load destination, for example the destination of an SBUF-to-SBUF
DMA, or a compute output written well before the compute that reads it. The
marked tensor is then placed with the prefetch tensors and gets the same
protection.

`prefetch=True` changes only where a tensor is placed. It does not give the
tensor a second buffer. When a loop writes the same tensor in each iteration,
the write for the next iteration waits until the current iteration has read the
tensor, wherever the tensor is placed. To overlap the two, use a separate
tensor for each iteration, or
[split_reused_buffers](#split_reused_buffers).

Where the marked tensor goes depends on `prefetch_auto` and
`NKI_PREFETCH_RING_SIZE`:

| Setting | `NKI_PREFETCH_RING_SIZE` not set | `NKI_PREFETCH_RING_SIZE` above `0` |
| --- | --- | --- |
| `prefetch_auto` enabled | Placed with the prefetch tensors. | Placed in the prefetch region, with the DMA load destinations. |
| `prefetch_auto` disabled | The mark is ignored. | Placed in the prefetch region. DMA load destinations are not. |

With `NKI_PREFETCH_RING_SIZE=0` there is no prefetch region, so prefetch
tensors are placed like compute tensors and the mark has no effect.

### When to use it

Enable `prefetch_auto` when the profile shows the waits in
[Why loads wait for compute](#why-loads-wait-for-compute) and the load writes a different tensor
than the compute reads. If the waits are a small share of the kernel's runtime,
the option cannot help much.

### Cost

Splitting SBUF into a prefetch part and a compute part constrains placement:

* Compute tensors cannot reuse memory held by a prefetch tensor, and with
  `NKI_PREFETCH_RING_SIZE` cannot use the prefetch region at all, so the
  kernel's peak SBUF usage can rise, and a kernel that fits in SBUF with mixed
  placement may no longer fit.
* The stricter placement can introduce new waits elsewhere, for example
  between compute tensors that now share a smaller part of SBUF.

When anti-dependencies were not the bottleneck, these costs can make the
kernel slower.

### Limits

`prefetch=True` is accepted only for SBUF tensors, and cannot be combined with
an explicit `address`. The compiler recognizes only DMA loads from HBM as
prefetch tensors on its own.

### How to check it

In the profile timeline, a load that waits starts only after the compute
instruction that reads its SBUF ends. With the option in effect, the load
starts while that instruction still runs.

### Example

The kernel below loads `x` into SBUF, computes `1 / x` into `computed`,
then adds one. `loaded` is a DMA load destination, so `prefetch_auto`
treats it as a prefetch tensor on its own. `computed` is a compute output;
`prefetch=True` places it with the prefetch tensors as well. `result` stays
a compute tensor, at the bottom of SBUF.

```python
import nki
import nki.isa as nisa
import nki.language as nl
from nki.compiler import Allocation, CompileConfig

@nki.jit(
    compile_config=CompileConfig(allocation=Allocation.LINEAR, prefetch_auto=True)
)
def prefetch_hint_kernel(x):
    """out = 1 / x + 1."""
    loaded = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=loaded, src=x)
    computed = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.sbuf, prefetch=True)
    nisa.reciprocal(dst=computed, data=loaded)
    result = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=result, data=computed, op0=nl.add, operand0=1.0)
    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=result)
    return out
```

### Example: the next load overlaps compute

The kernel below doubles `x` one tile at a time, and keeps each tile in a
separate tensor. It uses `FAST`, which reuses freed memory early (see
[Allocation strategies](#allocation-strategies)).

* Without `prefetch_auto`, each `tile` takes the address that the previous
  `tile` freed. The load of tile *i + 1* then waits until the compute on tile
  *i* has read it, and the kernel loads, computes and stores one tile at a
  time.
* With `prefetch_auto`, the tiles are prefetch tensors, at different
  addresses above the `doubled` tensors. The new scheduling issues the load
  of tile *i + 1* before the compute on tile *i*, so the two can run at the same
  time.

Under `RING`, the default, the tiles of this small kernel are at different
addresses with or without the option, so the option changes nothing here.

```python
import nki
import nki.isa as nisa
import nki.language as nl
from nki.compiler import Allocation, AllocationMode, CompileConfig

@nki.jit(
    compile_config=CompileConfig(
        allocation=Allocation.LINEAR,
        scheduling=True,
        experimental_sbuf_allocation_mode=AllocationMode.FAST,
        prefetch_auto=True,
    )
)
def double_each_tile(x):
    """out[i] = 2 * x[i] for x of shape (n, 128, 512)."""
    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    for i in range(x.shape[0]):
        # A separate tensor for each tile, so the load of tile i + 1 does not
        # have to overwrite tile i.
        tile = nl.ndarray((128, 512), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=tile, src=x[i])
        doubled = nl.ndarray((128, 512), dtype=x.dtype, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=doubled, data=tile, op0=nl.multiply, operand0=2.0)
        nisa.dma_copy(dst=out[i], src=doubled)
    return out
```

## split_reused_buffers

`split_reused_buffers` splits the live ranges of a reused SBUF tensor into
separate tensors, so instructions that work on different live ranges no longer
depend on each other through the memory they share. It is off by default, and
`OptLevel.O2` turns it on.

A *reused buffer* is one `nl.ndarray` that the kernel fills, reads, then
fills again with new data that does not depend on the old data. Each fill and
the reads of it are one *live range* of the buffer. The kernel source does not
change.

### What it does

A kernel often allocates one tile and reuses it for every iteration of a loop,
as in this part of the
[example](#example-1) below:

```python
tile = nl.ndarray((128, x.shape[1]), dtype=x.dtype, buffer=nl.sbuf)
res = nl.ndarray((128, x.shape[1]), dtype=x.dtype, buffer=nl.sbuf)
for i in range(x.shape[0] // 128):
    # Load block i of x into tile, overwriting block i - 1.
    nisa.dma_copy(dst=tile, src=x[i * 128 : (i + 1) * 128, :])
    # Read block i.
    nisa.reciprocal(dst=res, data=tile)
    nisa.dma_copy(dst=out[i * 128 : (i + 1) * 128, :], src=res)
```

Each iteration loads a new block of `x` into `tile` and reads it. Block
*i+1* does not depend on block *i*: the two only share the tensor. The span
from loading a block to the last read of that block is one live range of
`tile`, so this loop gives `tile` one live range per block.

The new allocation places `tile` once, so every block is loaded to the same
SBUF address. To keep the blocks from corrupting each other, the compiler has to
order the load of block *i+1* after the accesses to block *i*:

* **Write after read.** The load of block *i+1* must wait until the
  `reciprocal` has finished reading block *i*, or it would overwrite data
  that is still being read.
* **Write after write.** The load of block *i+1* must also land after the load
  of block *i*, so the memory ends up holding the newer block.

These are *anti-dependencies* and *output dependencies*: they come from sharing
memory, not from data the instructions need, and they serialize loading and
computing (see [Why loads wait for compute](#why-loads-wait-for-compute)).

A loop is the common source, but any two independent overwrites of one tensor
count, for example two different weight tiles loaded into the same tensor one
after another.

With `split_reused_buffers` enabled, the compiler finds the live ranges of
each reused SBUF tensor and replaces the tensor with one clone per live range.
Every access in a live range is rewritten to use that live range's clone. In
the loop above, block *i* is loaded into and read from its own copy of
`tile`, as if the kernel had allocated a separate `nl.ndarray` for each
iteration.

After the split, two blocks share no tensor, so the compiler records no
write-after-read or write-after-write dependency between them. The new
allocation places the clones like separate `nl.ndarray` calls and can place
them at different addresses. The load of block *i+1* can then run while the
`reciprocal` still reads block *i*: DMA and compute can overlap, and the loop
can approach the larger of DMA and compute time.

A live range starts at a write that replaces every byte the following reads
consume, and ends at the last read of those bytes. An in-place or accumulating
write, such as `nisa.tensor_tensor(dst=acc, data1=acc, ...)`, reads the
current data, so it continues the live range instead of starting a new one.
Live ranges whose accesses interleave in program order stay in one clone.

The split runs before the new allocation. A Python `for` loop is unrolled
when the kernel is traced, and `nl.fori_loop(..., unroll=True)` is unrolled
before the split, so each of their iterations can get its own clone. An
`nl.fori_loop` that stays rolled (the default, or `unroll=False`) is still
a loop when the split runs, so its iterations are not split.

### When to use it

Enable `split_reused_buffers` when the profile timeline shows loads into one
tile and the compute that reads it taking turns: the load for the next
iteration does not start until compute on the previous iteration finishes. The
biggest wins are DMA-bound kernels that reload a weight or activation tile into
the same tensor many times. Kernels that are bound by compute rarely get
faster.

### Cost

Splitting does not raise the amount of SBUF that is live at any point: live
ranges that overlap stay in one clone, so no two clones of a tensor are live at
the same time. What changes is where the clones go. Under `RING`, the clones
spread over more of SBUF, and they can share an address again when `RING`
wraps around. Under `FAST` and `MAX_REUSE`, every clone can be at the
address of the previous one, and the option does not help. With
`sbuf_allocation_fallback=True`, the new allocation can switch to these
strategies when SBUF runs short (see
[sbuf_allocation_fallback](#sbuf_allocation_fallback)).

When the waits on the reused tensor were not the bottleneck, the option does
not help.

### Limits

The compiler leaves a tensor as it is when any of the following holds:

* It is not in SBUF, or it has only one live range.
* It has an explicit `address`.
* It is used inside a loop that stays rolled, such as an `nl.fori_loop`
  without `unroll=True`, that it was not allocated in.
* A write to it may leave some of the bytes it addresses unchanged, such as a
  predicated copy, a stream shuffle, or a DMA with a dynamic or
  out-of-bounds-skipping access pattern. Such a write does not show which data
  later reads see, so the tensor cannot be split safely.
* Its reuse is not regular: the first write that recurs does not do so after a
  read of the tensor, as a write repeated by loop iterations would.

On an LNC=2 kernel each core holds its own copy of the tensor, so a write on
one core never ends a live range on the other.

### How to check it

In the profile timeline, without the option, the load for the next iteration
starts only after the compute of the current iteration ends. With the option in
effect, the load starts while that compute still runs.

### Example

The kernel below streams `x` through SBUF 128 rows at a time. `tile` and
`res` are each allocated once and overwritten by every iteration. With
`split_reused_buffers`, each iteration gets its own copy of both, so the load
for the next iteration can run while the current one is computed.

```python
import nki
import nki.isa as nisa
import nki.language as nl
from nki.compiler import Allocation, CompileConfig

@nki.jit(
    compile_config=CompileConfig(
        allocation=Allocation.LINEAR, split_reused_buffers=True
    )
)
def split_reused_kernel(x):
    """out = 1 / x, streamed through SBUF 128 rows at a time."""
    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    tile = nl.ndarray((128, x.shape[1]), dtype=x.dtype, buffer=nl.sbuf)
    res = nl.ndarray((128, x.shape[1]), dtype=x.dtype, buffer=nl.sbuf)
    for i in range(x.shape[0] // 128):
        nisa.dma_copy(dst=tile, src=x[i * 128 : (i + 1) * 128, :])
        nisa.reciprocal(dst=res, data=tile)
        nisa.dma_copy(dst=out[i * 128 : (i + 1) * 128, :], src=res)
    return out
```

## non_ssa_legalization

`non_ssa_legalization` lets the compiler split a reused tensor into one copy
per live range. It is off by default. It works only in the current flow
(`allocation=Allocation.COLORING`, or no `allocation`), not in the new flow
(`allocation=Allocation.LINEAR`). It removes, in the current flow, the same
waits that `split_reused_buffers` removes in the new flow.
[split_reused_buffers](#split_reused_buffers) defines a reused tensor and its
live ranges, and [Why loads wait for compute](#why-loads-wait-for-compute) tells why the load into
a reused tensor waits.

### What it does

By default the compiler does not split the tensors of the kernel. With
`non_ssa_legalization=True`, the compiler replaces each reused tensor with
one copy per live range. The current allocation then places each copy
separately, so it can place them at different addresses, and the load for the
next use can overlap with the compute that still reads the previous one.

### When to use it

Enable `non_ssa_legalization` in the current flow in the same conditions as
`split_reused_buffers` in the new flow (see
[split_reused_buffers](#split_reused_buffers)): the profile shows that the
load into a reused tile waits for the compute that reads the previous use, and
these waits are on the critical path.

### Cost

Each copy has the full size of the original tensor, and the current allocation
decides where the copies go and how much SBUF they take together. When the
waits on the reused tensor were not the bottleneck, the option does not help.

### Limits

The compiler leaves a tensor as it is when any of the following holds:

* It is an input or output of the kernel, or it is shared between cores.
* It has only one live range, or its reuse is not regular: the same write does
  not recur after a read of the tensor, as a write repeated by loop iterations
  would.
* A write to it may leave some of the bytes it addresses unchanged, such as a
  predicated copy or a DMA with a dynamic access pattern.
* It is a PSUM tensor that a matrix multiplication accumulates into.
* It is accessed from more than one block of control flow, for example inside
  and outside a loop that stays rolled.

With `allocation=Allocation.LINEAR`, the new allocation has already placed
every tensor when the compiler splits them. Every copy keeps the address that
the new allocation selected for the original tensor, so the uses still share
memory and the option does not help, unless `nki_alloc_fallback` compiles
the kernel again with the current allocation. In the new flow, use
[split_reused_buffers](#split_reused_buffers)
instead.

### How to check it

Compare two profiles of the kernel, one with the option and one without. With
it in effect, the load into the reused tile for the next iteration starts while
compute still reads the tile of the current iteration, instead of after it.

## tensor_copy_elim

`tensor_copy_elim` removes an `nisa.tensor_copy` whose readers can read
the copy's source directly. The readers are rewired to read the source, and the
copy's destination tile is no longer allocated. It is off by default, and
`OptLevel.O2` turns it on. It acts only in the new flow
(`allocation=Allocation.LINEAR`).

### What it does

A kernel often copies a tile only to move it somewhere an instruction can read
it, for example a matmul result from PSUM to SBUF before an activation reads
it. When the reading instruction can read the original tile itself, the copy
costs engine time and a second tile for nothing. `tensor_copy_elim` removes
such a copy before the new allocation runs, so the copy takes no engine time and
its destination takes no SBUF or PSUM.

A copy is removed only when every check below holds. Otherwise it is kept,
and the kernel compiles as written:

* The copy moves the tile unchanged: the same shape, data type and layout on
  both sides, constant indices, and every element of the destination written
  once. A copy that converts the data type, transposes, broadcasts, strides or
  uses a run-time index is kept.
* Every instruction that reads the copied data reads only inside the region
  the copy wrote, and nothing writes that region afterwards.
* Nothing overwrites or frees the source between the copy and its last reader.
* The copy does not carry an ordering edge such as `depends_on`.
* The copy and its readers are not inside an `nl.no_reorder` block, or inside
  a loop that the compiler keeps rolled.

For a copy from PSUM to SBUF, every reader must also be able to read PSUM.
The copy is kept when a reader needs SBUF, for example a matmul, a DMA or a
gather. An activation must read the copied value as its data input; when it
reads it as any other operand, such as its bias, the copy is kept. It is also
kept when another PSUM tile is first written between the copy and the last
reader, since keeping the source longer would compete with that tile for PSUM.

A copy whose reader is a select instruction (such as `nisa.range_select` or
`nisa.select_reduce`) is kept. A copy read by a tensor-tensor instruction is
kept when, after the rewrite, both inputs of that instruction would be in the
same memory (both SBUF or both PSUM). For example, an SBUF to SBUF copy is
kept when the instruction's other input is also in SBUF. An integer
tensor-tensor instruction may run on GpSimd, which cannot read PSUM, so a copy
out of PSUM that it reads is kept. After the rewrite, each reader must still be
legal on its engine; if one is not, the copy is kept.

### When to use it

Enable `tensor_copy_elim` when a profile shows `tensor_copy` instructions
that only move a tile the next instruction could read in place, and the
engines that run those copies (Vector, Scalar or GpSimd) are busy.

It matters most with the new scheduling (`scheduling=True`). Without the
new scheduling, the compiler removes many such copies later (see
[Removing unused instructions](#removing-unused-instructions)): it removes a copy when nothing
writes the source between the copy and its last reader. The new scheduling
moves copies away from their readers, so that later removal keeps them.
`tensor_copy_elim` runs before the new scheduling, while the kernel is still
in the order it was written.

### Cost

* The source tile stays allocated until its last reader instead of until the
  copy. For a PSUM source this holds its PSUM bank longer, which can leave
  other PSUM tiles less room.
* A reader that read SBUF now reads PSUM, which can change how long the
  reader takes.

### Limits

* `tensor_copy_elim` defaults to `None`, which follows the opt level:
  off at `OptLevel.O0` and `OptLevel.O1`, on at `OptLevel.O2`.
  `tensor_copy_elim=False` keeps it off, also under `OptLevel.O2`.
* `tensor_copy_elim` runs before the new allocation assigns any address, so
  the allocation modes, such as `experimental_sbuf_allocation_mode`, do not
  change which copies it removes.

### How to check it

In the profile, the removed copies no longer appear on the Vector, Scalar or
GpSimd engine, and their readers start without waiting for them. Compare the
number of `tensor_copy` instructions in two profiles of the kernel, one with
the option and one without.

### Example

The kernel below multiplies two tiles into PSUM, copies the result to SBUF, and
applies `exp`. The activation can read PSUM, so `tensor_copy_elim` removes
the copy and the activation reads `product` in PSUM directly.
`product_sbuf` is never allocated.

```python
import nki
import nki.isa as nisa
import nki.language as nl
from nki.compiler import Allocation, CompileConfig

@nki.jit(
    compile_config=CompileConfig(
        allocation=Allocation.LINEAR,
        scheduling=True,
        tensor_copy_elim=True,
    )
)
def exp_of_matmul(a, b):
    """out = exp(a.T @ b) for a of shape (128, 128) and b of shape (128, 512)."""
    a_tile = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)
    b_tile = nl.ndarray(b.shape, dtype=b.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=a_tile, src=a)
    nisa.dma_copy(dst=b_tile, src=b)

    product = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
    nisa.nc_matmul(dst=product, stationary=a_tile, moving=b_tile)

    # The copy only moves the matmul result out of PSUM. The activation can
    # read PSUM itself, so tensor_copy_elim removes the copy and the
    # activation reads `product` directly.
    product_sbuf = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=product_sbuf, src=product)

    result = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=result, op=nl.exp, data=product_sbuf)
    out = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=result)
    return out
```

## address_rotation

`address_rotation` lets the compiler move a tensor to a different SBUF address
or PSUM bank after allocation, so that a write no longer waits for a read of a
different tensor that shares its memory. It takes an
[`nki.compiler.AddressRotation`](../programming/api/api-nki-compiler.md#nki-compiler-AddressRotation), `AUTO` by default.

### What it does

An allocator reuses memory: once a tensor is no longer needed, a later tensor
can be placed at an address that overlaps it. When the two tensors do not
depend on each other, the write into the later tensor still has to wait until
every read of the earlier tensor at that address has finished, or it would
overwrite data that is still being read. This write-after-read wait comes only
from where the tensors were placed. On the critical path it serializes
instructions that could otherwise overlap, for example a load into the later
tensor and the compute that reads the earlier one.

After allocation, the compiler looks for such waits and, where it finds free
memory, moves the later tensor there, so the two instructions no longer touch
the same memory. `address_rotation` decides which tensors it may move:

| Value | What the compiler may move |
| --- | --- |
| `AUTO` (default) | Only the tensors the current allocation places. A tensor whose address is already fixed keeps it: one allocated with `nl.ndarray(..., address=...)`, and, with `allocation=Allocation.LINEAR`, every tensor the new allocation places. |
| `ENABLE` | Every tensor, including tensors whose address is fixed. |
| `DISABLE` | None. |

Thus, in the current flow, `AUTO` already lets the compiler move most
tensors. With `allocation=Allocation.LINEAR`, `AUTO` keeps every tensor
where the new allocation put it, and only `ENABLE` lets the compiler remove
waits that the new allocation created.

With `allocation=Allocation.LINEAR`, `OptLevel.O2` turns `AUTO` into
`ENABLE`. `O2` also turns on `prefetch_auto`, which places DMA load
destinations apart from compute tensors in the first place, so fewer such
waits are left for rotation to remove. An explicit `ENABLE` or `DISABLE` is
kept at every optimization level.

### When to use it

Keep `AUTO` unless a profile shows a reason to change it.

* Set `ENABLE` when the kernel uses the new flow and the profile shows a write
  waiting for a read of a different tensor that shares its memory.
  `OptLevel.O2` does this for you.
* Set `DISABLE` to keep every tensor where the kernel or the compiler placed
  it, for example to compare a profile against one without rotation.

### Cost

Rotation uses no additional memory: the compiler moves a tensor only into
memory that is free while the tensor is live. When the waits that it removes
are not on the critical path, changing the value does not make the kernel
faster.

### Limits

* Rotation does not separate the uses of one tensor that the kernel reloads
  every iteration; it moves one tensor away from another. Use
  `split_reused_buffers` or `non_ssa_legalization` for that case.
* With `ENABLE`, a tensor placed with `nl.ndarray(..., address=...)` may no
  longer be at that address in the compiled kernel.
* The compiler does not move a tensor allocated with
  `nl.ndarray(..., prefetch=True)`, with any value of `address_rotation`.
* With `allocation=Allocation.LINEAR` at `OptLevel.O2`, `AUTO` and
  `ENABLE` compile the same kernel and share one cached compilation.

### How to check it

Compare two profiles of the kernel, one with each value. Find the write that
waited and the read of the other tensor it overlapped: where rotation moved
the tensor, the write starts before that read finishes instead of after it.

## dma_copy_elim

`dma_copy_elim` removes a `nisa.dma_copy` that loads data an earlier
`nisa.dma_copy` already loaded into SBUF. Instructions that read the removed
`dma_copy`'s tile read the earlier `dma_copy`'s tile instead, so the data
is copied into SBUF only once. It is off by default, and `OptLevel.O2` turns
it on. It acts only in the new flow (`allocation=Allocation.LINEAR`). The
kernel source does not change.

### What it does

A kernel often loads the same block of a tensor more than once, for example a
weight tile that two stages of the kernel both read:

```python
a = nl.ndarray((128, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
nisa.dma_copy(dst=a, src=w[0:128, :])
nisa.reciprocal(dst=inv, data=a)

b = nl.ndarray((128, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
nisa.dma_copy(dst=b, src=w[0:128, :])   # the same bytes as a
nisa.tensor_tensor(dst=inv, data1=inv, data2=b, op=nl.add)
```

The second load moves the same bytes from HBM again. It takes DMA bandwidth,
and the instructions that read `b` wait for it to finish. In a DMA-bound
kernel, each repeated load makes the kernel slower by about the time the load
takes.

After the new allocation has placed every tensor in memory, the compiler looks
for a `dma_copy` whose source matches an earlier `dma_copy` exactly: the
same tensor, the same access pattern and the same element type. The compiler
removes the later `dma_copy` and points its readers at the earlier destination
when:

* neither the source nor the earlier destination is written between the two
  `dma_copy` instructions. Here, `a` changes before the second load, so the
  second load is kept:

```python
nisa.dma_copy(dst=a, src=w)
nisa.tensor_tensor(dst=a, data1=a, data2=a, op=nl.add)
nisa.dma_copy(dst=b, src=w)
```

* the earlier destination is not overwritten while the later destination is
  still in use. Here, `a` changes before `tensor_tensor` reads `b`, so
  the second load is kept:

```python
nisa.dma_copy(dst=b, src=w)
nisa.tensor_tensor(dst=a, data1=a, data2=a, op=nl.add)
nisa.tensor_tensor(dst=inv, data1=inv, data2=b, op=nl.add)
```

* the later destination is not partly overwritten while it is in use. Here,
  half of `b` changes before `tensor_tensor` reads all of it, so the second
  load is kept:

```python
nisa.dma_copy(dst=b, src=w)
nisa.tensor_tensor(dst=b[:, 0:256], data1=inv[:, 0:256],
                   data2=inv[:, 0:256], op=nl.add)
nisa.tensor_tensor(dst=inv, data1=inv, data2=b, op=nl.add)
```

  An instruction that overwrites all of `b` does not keep the load: the
  loaded data is no longer in use after it.

On an LNC=2 kernel, a redundant `dma_copy` is removed independently on each
core.

### When to use it

Enable `dma_copy_elim` when the profile shows the same HBM data loaded into
SBUF more than once while the first copy is still in SBUF. The biggest wins are
DMA-bound kernels that reload a weight or activation tile for each use instead
of keeping it.

### Cost

The option runs after allocation, so it does not change where tensors are placed
or how much SBUF is allocated. For the same reason, a load is kept when the new
allocation has already given the memory of the earlier tile to another tensor
before the last read of the later one. The earlier destination now stays in use
until the last redirected read, so a later write to its address waits for that
read. When that address is reused soon after, removing a load can add a wait
elsewhere.

### Limits

The compiler keeps a `dma_copy` when any of the following holds:

* Its source has a dynamic access pattern, such as an index computed at run
  time.
* Its destination is not in SBUF.
* It fills only part of its destination, such as `dst=b[:, 0:256]`.
* It waits on another instruction or core, or another instruction waits on it,
  such as through `depends_on`.
* It is inside a rolled loop, such as an `nl.fori_loop` without
  `unroll=True`.
* A rolled loop or a runtime branch, such as `nl.if_else`, runs between it
  and the earlier `dma_copy`, or reads its destination.

A Python `for` loop is unrolled when the kernel is traced, so its iterations
are checked like straight-line code.

### How to check it

Compare two profiles of the kernel, one with the option and one without. With
the option in effect, the profile shows fewer DMA loads of the same HBM data.

### Example

The kernel below reads `w` in two stages, and each stage loads it into its
own tile. With `dma_copy_elim`, the second load is removed and the second
stage reads the tile of the first. The second stage writes its result into
`inv` in place; a new result tile could take the memory that `a` frees
after the first stage, and the second load would then be kept.

```python
import nki
import nki.isa as nisa
import nki.language as nl
from nki.compiler import Allocation, CompileConfig

@nki.jit(
    compile_config=CompileConfig(allocation=Allocation.LINEAR, dma_copy_elim=True)
)
def dma_copy_elim_kernel(w):
    """out = 1 / w + w, in two stages that each load w."""
    out = nl.ndarray(w.shape, dtype=w.dtype, buffer=nl.shared_hbm)

    # Stage 1 loads w and computes 1 / w.
    a = nl.ndarray(w.shape, dtype=w.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=a, src=w)
    inv = nl.ndarray(w.shape, dtype=w.dtype, buffer=nl.sbuf)
    nisa.reciprocal(dst=inv, data=a)

    # Stage 2 loads w again. dma_copy_elim removes this load and reads a.
    b = nl.ndarray(w.shape, dtype=w.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=b, src=w)
    nisa.tensor_tensor(dst=inv, data1=inv, data2=b, op=nl.add)

    nisa.dma_copy(dst=out, src=inv)
    return out
```

## element_widening

`element_widening` runs a `nisa.tensor_copy` or a zero `nisa.memset` of
1- or 2-byte elements on fewer, wider elements. The instruction moves the same
bytes, so the result is bit-exact, and it takes less time. It is off by
default, and `OptLevel.O2` turns it on. It acts only in the new flow
(`allocation=Allocation.LINEAR`). The kernel source does not change.

### What it does

The time a `tensor_copy` or `memset` takes grows with the number of
elements it processes in each partition. A `bfloat16` tile has twice as many
elements as a `float32` tile of the same bytes, and a `float8` tile four
times as many. Neither of these instructions needs to know that the bytes are
`bfloat16`:

* A `tensor_copy` whose source and destination have the same data type
  copies the bytes unchanged:

```python
src = nl.ndarray((128, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
dst = nl.ndarray((128, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
nisa.tensor_copy(dst=dst, src=src)   # 512 elements per partition
```

* A `memset` to zero writes all-zero bytes, and zero has the same bit pattern
  at every element width:

```python
tile = nl.ndarray((128, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
nisa.memset(dst=tile, value=0.0)     # 512 elements per partition
```

After the new allocation has placed every tensor in memory, the compiler
rewrites each of these instructions to treat its bytes as 2- or 4-byte integers:

* For a same-type `tensor_copy`, both the source and the destination are
  rewritten. The `tensor_copy` snippet above then moves 256 4-byte elements
  per partition instead of 512 `bfloat16` elements.
* For a zero `memset`, the destination is rewritten and the value becomes an
  integer zero of the new width. The `memset` snippet above then writes 256
  4-byte elements per partition instead of 512 `bfloat16` elements.

For both, the compiler uses the widest element, 2 or 4 bytes, that keeps every
access whole:

* the start address and the bytes accessed in each partition are a multiple of
  the new element size, and
* the innermost dimension of each access is contiguous, and every other
  dimension steps by whole new elements.

### When to use it

Enable `element_widening` when the profile shows `tensor_copy` or
`memset` instructions on 1- or 2-byte data types, such as `bfloat16`,
`float16`, `float8` or `int8`, taking a noticeable share of engine time.

### Cost

None known: the option does not change where tensors are placed, how much
memory the kernel uses, or the results.

### Limits

The compiler leaves an instruction as it is when any of the following holds.

For a `tensor_copy`:

* Its source and destination data types differ, so it converts each element.

For a `memset`:

* Its value is not zero. `-0.0` does not count as zero, because its sign bit
  is set.

For both:

* Its elements are 4 bytes or wider, such as `float32`.
* An access is not aligned to a wider element: its start or its size is not a
  multiple of twice the element size, such as `dst=padded[:, 1:513]` or
  `dst=padded[:, 0:511]`.
* An access is strided in its innermost dimension, such as `src=tile[:, ::2]`.
* An access is indirect or has an address known only at run time, such as an
  index computed at run time.

### How to check it

Compare two profiles of the kernel, one with the option and one without. With
the option in effect, the `tensor_copy` and `memset` instructions that the
option rewrites take less time.

### Example

The kernel below pads a `float16` tile with zero columns. With
`element_widening`, the `memset` that zeroes `padded` runs on 512 4-byte
elements per partition instead of 1024 2-byte ones, and the `tensor_copy`
into its left half on 256 instead of 512.

```python
import nki
import nki.isa as nisa
import nki.language as nl
from nki.compiler import Allocation, CompileConfig

@nki.jit(
    compile_config=CompileConfig(allocation=Allocation.LINEAR, element_widening=True)
)
def element_widening_kernel(x):
    """out = x with 512 zero columns appended, for a (128, 512) float16 x."""
    out = nl.ndarray((128, 1024), dtype=x.dtype, buffer=nl.shared_hbm)

    tile = nl.ndarray((128, 512), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=tile, src=x)

    # Both instructions move 2-byte elements; element_widening runs each of
    # them on half as many 4-byte elements.
    padded = nl.ndarray((128, 1024), dtype=x.dtype, buffer=nl.sbuf)
    nisa.memset(dst=padded, value=0.0)
    nisa.tensor_copy(dst=padded[:, 0:512], src=tile)

    nisa.dma_copy(dst=out, src=padded)
    return out
```

## engine_balancing

`engine_balancing` lets the new scheduling choose, as it orders the kernel,
the engine of each instruction written without `engine=` that more than one
engine can run. It is off by default, and `OptLevel.O2` turns it on. It acts
only with the new scheduling (`allocation=Allocation.LINEAR` and
`scheduling=True`).

### What it does

Without the option, such an instruction gets a fixed default engine, the same
for every call: Vector for `nisa.tensor_scalar`, `nisa.tensor_tensor` and
`nisa.memset`. A kernel that issues many of them queues them all on Vector
while Scalar or GpSimd may sit idle. With `engine_balancing`, the new
scheduling estimates when each instruction would finish on every engine that can
run it, counting the work already waiting there, and places it where it finishes
first. Near ties go to the engine given less of this work so far. The new
scheduling already places `nisa.tensor_copy` this way without the option.

The instructions that can move, when they have no `engine=`:

* `nisa.tensor_scalar`: Vector, GpSimd, and Scalar on trn2 and later.
* `nisa.tensor_tensor` and `nisa.memset`: Vector or GpSimd.

GpSimd is not a candidate when an operand is in PSUM, and integer arithmetic in
`nisa.tensor_tensor` stays on GpSimd. `nisa.activation` and
`nisa.activate2` always run on the engine their `engine=` names, Scalar by
default. DMAs, `nisa.tensor_reduce`, random-number instructions, collectives
and single-engine instructions such as `nisa.nc_matmul` keep their engine too.

### When to use it

Enable it when the kernel uses the new scheduling and a profile shows one
engine, usually Vector, busy for most of the kernel while another engine that
can run the same instructions is idle, and those instructions have no
`engine=`. It cannot help when the busy engine runs instructions that cannot
move, or when the kernel waits for DMAs. To move a few known instructions,
setting `engine=` on them is more predictable.

### Cost

* Scheduling takes longer, more so for kernels with many movable instructions.
* The choice comes from the new scheduling's estimate, not a measurement.
* Work moved to GpSimd can delay DMAs that use software DGE
  (`nisa.dge_mode.swdge`), whose descriptors GpSimd generates.

### Limits

* `OptLevel.O0` keeps every instruction on its default engine, even with
  `engine_balancing=True`.
* On an LNC=2 kernel each core chooses its own engines, except where the cores
  are not scheduled together, such as inside an `nl.no_reorder` block, where
  both use the first core's choice.

### How to check it

Compare two profiles of the kernel, one with the option and one without. With
the option in effect, some instructions that ran on the busy engine run on
another engine, at the same time as the instructions that remain.

### Example

The kernel below multiplies one tile by four constants with independent
`nisa.tensor_scalar` instructions. Without `engine_balancing` all four run
on Vector, one after another; with it, the new scheduling moves some to another
engine, such as Scalar, so they run at the same time.

```python
import nki
import nki.isa as nisa
import nki.language as nl
from nki.compiler import Allocation, CompileConfig

@nki.jit(
    compile_config=CompileConfig(
        allocation=Allocation.LINEAR,
        scheduling=True,
        engine_balancing=True,
    )
)
def scale_four_ways(x):
    """out[k] = x * (k + 1) for k in 0..3, for x of shape (128, 512)."""
    x_tile = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_tile, src=x)

    out = nl.ndarray((4,) + x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    for k in range(4):
        # No engine=, so each multiply may run on Vector, Scalar or GpSimd.
        # Without engine_balancing all four run on Vector, one after another.
        scaled = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=scaled, data=x_tile, op0=nl.multiply, operand0=float(k + 1)
        )
        nisa.dma_copy(dst=out[k], src=scaled)
    return out
```

## register_load_reuse

`register_load_reuse` lets instructions that take the same runtime index from
the same SBUF tile share one register load of that index, instead of each one
loading it again. It is on by default, and it acts only with the new scheduling
(`allocation=Allocation.LINEAR` and `scheduling=True`).

### What it does

A kernel that reads a tensor at a runtime position keeps the position in a
`(1, 1)` SBUF tile and passes that tile as the `scalar_offset` of an access
pattern, or as the index of `NkiTensor.select`. An instruction that
computes on an SBUF or PSUM tile, such as `nisa.activation` or
`nisa.tensor_copy`, reads that offset from a register, so the compiler loads
the index into a register before each such instruction. Each load waits for the
write of the tile. Each engine has its own register file, so the compiler puts
a copy of the load on every engine, one in each register file. A register that
the kernel loads itself, with [`nki.isa.scalar_load`](../programming/api/api-nki-isa-misc.md#nki-isa-scalar_load) or
[`nki.isa.register_load`](../programming/api/api-nki-isa-misc.md#nki-isa-register_load), and that only DMAs started by one engine read,
is loaded on that engine only.

With `register_load_reuse`, an instruction that takes the same element of the
same tile as an earlier one reads the register the earlier load filled,
provided nothing in between may write the tile. A DMA whose `scalar_offset`
is an SBUF tile reads the offset from the tile itself, so it needs no register
load either way.
To control the register yourself, load the index once with
[`nki.isa.scalar_load`](../programming/api/api-nki-isa-misc.md#nki-isa-scalar_load) and pass the scalar as the offset.

### When to use it

Keep the default unless the kernel fails to compile because too many registers
are live at the same time, or to measure what the reuse saves.

### Cost

A reused register stays live from its load to the last instruction that reads
it, on every engine the load runs on, and the compiler cannot spill registers
to memory. To bound this, the compiler keeps at most four loads available for
reuse at a time. When it makes a new load while four are available, it drops
the one made or reused least recently. The option uses no SBUF or PSUM.

### Limits

An instruction loads the index into its own register, as without the option,
when:

* No earlier load reads the same element of the same tile, or the compiler
  dropped that load at the four-load cap (see Cost).
* An instruction in between may write or free the tile, or any other tile that
  a load still available for reuse reads. A write to a kernel input or output,
  or to a tile at an explicit `address`, also ends the reuse, so keep stores
  to the outputs after the instructions that share an index.
* The two instructions are at different loop levels, or a rolled loop (such as
  `nl.fori_loop` without `unroll=True`) or an `nl.if_else` is between
  them. A Python `for` loop is unrolled at trace time, so its iterations are
  at one level.

It is on at every `opt_level`.

### How to check it

Compare the register loads of the kernel in two profiles, one with
`register_load_reuse=False`. With the reuse in effect, the instructions that
share an index share one register load.

### Example

The kernel below applies `exp` to the table entry at a runtime index in four
column blocks and stores the result only after the last activation, so the four
activations share one register load of `index`. With
`register_load_reuse=False` the kernel loads `index` into a register four
times, once for each activation.

```python
import nki
import nki.isa as nisa
import nki.language as nl
from nki.compiler import Allocation, CompileConfig

@nki.jit(
    compile_config=CompileConfig(
        allocation=Allocation.LINEAR,
        scheduling=True,
        register_load_reuse=True,
    )
)
def exp_of_entry(table, entry):
    """out = exp(table[:, entry[0, 0], :]) for a table of shape (128, 4, 512)."""
    index = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=index, src=entry)
    table_sb = nl.ndarray(table.shape, dtype=table.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=table_sb, src=table)

    # Each activation reads `table_sb` at the runtime index held in `index`, so
    # each needs the index in a register. With register_load_reuse, the four
    # activations share one register load.
    selected = table_sb.select(1, index)
    result = nl.ndarray((128, 512), dtype=table.dtype, buffer=nl.sbuf)
    for j in range(4):
        cols = slice(j * 128, (j + 1) * 128)
        nisa.activation(dst=result[:, cols], op=nl.exp, data=selected[:, cols])

    out = nl.ndarray((128, 512), dtype=table.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=result)
    return out
```

## Removing unused instructions

Three options control the removal of instructions whose results the kernel
does not use:

| Option | Flow | Effect |
| --- | --- | --- |
| `dead_code_elim` | Every flow | `True` (the default) lets the compiler remove an instruction whose output is never read, and an `nisa.tensor_copy` whose readers can read the source directly. `False` keeps these instructions. |
| `remove_unused_instructions` | New flow | Before the new allocation, removes an instruction whose output no other instruction reads, so the instruction takes no engine time and its tile takes no memory. |
| `remove_overwritten_writes` | New flow | Before the new allocation, removes a write that a later write fully replaces before anything reads it, and a write that nothing reads before the kernel ends. |

`dead_code_elim` controls a removal that occurs in every flow, later in
compilation. The two new-flow options control a removal that occurs before the
new allocation.
`dead_code_elim` does not affect them.

[tensor_copy_elim](#tensor_copy_elim) also removes an
`nisa.tensor_copy` whose readers can read its source, but it is a different
removal. It acts only in the new flow, before the new allocation, so the
destination tile of the copy takes no memory. The removal that
`dead_code_elim` controls occurs later in compilation. It removes a copy
only when nothing writes the source between the copy and its last reader, so
it keeps a copy that the new scheduling has moved away from its readers (see
[tensor_copy_elim](#tensor_copy_elim)). `dead_code_elim=False` does not keep a copy that
`tensor_copy_elim` removes.

The two new-flow options default to `None`, which follows the opt level: off
at `OptLevel.O0` and `OptLevel.O1`, on at `OptLevel.O2`. `True` turns
an option on, and `False` keeps it off, also under `OptLevel.O2`.

### What it does

The compiler always keeps writes to kernel outputs. The new flow also keeps
writes to kernel arguments and to `nl.shared_hbm` tensors, and collective
operations. `remove_overwritten_writes` has no effect on a kernel with
`nl.if_else`, `nl.while_loop` or an `nl.fori_loop` that is not fully
unrolled. An accumulating write, such as a matmul into PSUM that adds to the
earlier value, does not count as an overwrite.

### When to use it

Keep an instruction whose result the kernel does not use, for example a copy
that moves data off PSUM early so that a PSUM bank becomes free sooner, or a
section of the kernel that you time on its own:

* In the current flow, set `dead_code_elim=False`.
* In the new flow, also set `remove_unused_instructions=False` and
  `remove_overwritten_writes=False`. Both are needed, because
  `remove_overwritten_writes` also removes a write that nothing reads.

### Cost

Every instruction that is kept takes engine time, and every tile it writes
takes memory.

### How to check it

An instruction that the compiler removed does not appear in the profile.

### Example

In the kernel below, nothing reads `unused`. Under `OptLevel.O2`, the new
flow removes the `reciprocal` and the tile, so the compiled kernel has only
the two DMA copies. With `remove_unused_instructions=False`,
`remove_overwritten_writes=False` and `dead_code_elim=False` added to the
`CompileConfig`, the compiled kernel keeps the `reciprocal`.

```python
import nki
import nki.isa as nisa
import nki.language as nl
from nki.compiler import Allocation, CompileConfig, OptLevel

@nki.jit(
    compile_config=CompileConfig(allocation=Allocation.LINEAR, opt_level=OptLevel.O2)
)
def unused_reciprocal_kernel(x):
    """out = x. The reciprocal is never read, so the compiler removes it."""
    tile = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=tile, src=x)
    unused = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.sbuf)
    nisa.reciprocal(dst=unused, data=tile)
    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=tile)
    return out
```

## nki_alloc_fallback

`nki_alloc_fallback` lets a kernel in the new flow compile in the current flow
when the new allocation runs out of memory. It is off by default.

### What it does

With `nki_alloc_fallback=True`, when the new allocation runs out of SBUF,
PSUM or HBM, the kernel is compiled again in the current flow instead of
raising the out-of-memory error, and a warning names the failure. This
includes an error for the prefetch region (see
[Sizing the prefetch region](#sizing-the-prefetch-region)). Allocation failures that
are not a memory shortage are always raised.

### When to use it

Turn it on when a kernel must compile even if the new allocation cannot place
it, for example in a model that compiles many kernels. Prefer changing the
kernel so that it fits (see [Running out of memory](#running-out-of-memory)), because
the fallback gives up the new flow for that kernel.

### Cost

After the fallback, the kernel uses the current allocation and scheduling, and
none of the options that need the new flow has an effect for it (see
[Options that need the new flow](#options-that-need-the-new-flow)). Its performance can be different
from its performance in the new flow.

### How to check it

The fallback emits a warning that starts with ``Kernel '<name>': NKI memory
allocation ran out of memory``. In this warning, "NKI allocation" is the new
allocation, "neuronx-cc allocation" is the current allocation, and an
"NKI-allocated build" is a compilation in the new flow.

## sbuf_allocation_fallback

`sbuf_allocation_fallback` lets the new allocation retry with a more compact
strategy when the requested strategy runs out of memory. It is off by default,
so a kernel keeps the strategy it asked for, and an out-of-memory error
names the strategies to try (see [Running out of memory](#running-out-of-memory)).

### What it does

The SBUF strategy is `experimental_allocation_mode`, or
`experimental_sbuf_allocation_mode` when it is set. The default is
`AllocationMode.RING`. With `sbuf_allocation_fallback=True`, when the
strategy runs out of SBUF, the new allocation tries the next one, and uses the
first that fits:

* `RING`, then `FAST`, then `MAX_REUSE`.
* `FAST`, then `MAX_REUSE`.
* `MAX_REUSE` is not retried.

An HBM shortage retries once under `MAX_REUSE`. PSUM is not retried. If every
retry fails, the out-of-memory error occurs as without the option (see
[Running out of memory](#running-out-of-memory)).

### When to use it

Turn it on when a kernel runs out of memory under its requested strategy and
you prefer a compiled kernel with less overlap of loads and compute to an error. To keep
control of the strategy, set `experimental_sbuf_allocation_mode` yourself
instead.

### Cost

A kernel that fits only after a retry can be slower than under `RING` (see
[Allocation strategies](#allocation-strategies)), and each retry adds compile time.

### How to check it

The compiler does not report a retry. Compile the kernel without the option:
if the compile fails with an out-of-memory error, the kernel fits only with a
more compact strategy.

### Example

In the kernel below, `a` is freed before `d` and `e` are allocated, and
`b` stays live until the end. `RING` places `d` after `b` instead of in
the memory of `a`, so no free part of SBUF is large enough for `e`, although
the three live tiles fit in SBUF together. `FAST` places `d` in the memory
of `a`, and `e` fits. With its configuration, the kernel fails to compile
with an SBUF out-of-memory error. With `sbuf_allocation_fallback=True`, the
new allocation retries with `FAST` and the kernel compiles. The widths are
for trn2. On a target with more SBUF, scale them to its SBUF size.

```python
import nki
import nki.isa as nisa
import nki.language as nl
from nki.compiler import Allocation, CompileConfig

# Widths in float32 columns. trn2 SBUF holds about 53,000 per partition.
A, B, D, E = 17408, 11776, 11776, 20480

@nki.jit(
    compile_config=CompileConfig(
        allocation=Allocation.LINEAR,
        sbuf_allocation_fallback=False,
        nki_alloc_fallback=False,
    )
)
def fragmenting_kernel(x):
    """out = x, for x of shape (128, E)."""
    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    a = nl.ndarray((128, A), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=a, src=x[:, :A])
    b = nl.ndarray((128, B), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=b, src=x[:, :B])
    # The last read of a: its SBUF is free from here on.
    nisa.dma_copy(dst=out[:, :A], src=a)
    d = nl.ndarray((128, D), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=d, src=x[:, :D])
    e = nl.ndarray((128, E), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=e, src=x)
    nisa.dma_copy(dst=out[:, :B], src=b)
    nisa.dma_copy(dst=out[:, :D], src=d)
    nisa.dma_copy(dst=out, src=e)
    return out
```

## Experimental options

The options in this section are experimental features. Their names, values,
defaults and behavior can change in a future release. Use them to investigate
a kernel, and do not depend on them in production code. They act only in the
new flow (see [Options that need the new flow](#options-that-need-the-new-flow)).

### Allocation strategies

`experimental_allocation_mode` selects the allocation strategy of the new
allocation, an [`AllocationMode`](../programming/api/api-nki-compiler.md#nki-compiler-AllocationMode), for SBUF, HBM and PSUM
together. It is `RING` by default. `experimental_sbuf_allocation_mode`,
`experimental_hbm_allocation_mode` and `experimental_psum_allocation_mode`
set the strategy for one memory, and override `experimental_allocation_mode`
there.

* `RING` gives each tensor a fresh address and reuses freed memory only after
  it reaches the end of the memory and wraps around. Until then, separate
  tensors, such as the copies that `split_reused_buffers` makes, stay at
  their own addresses, so loads can overlap with compute (see
  [Why loads wait for compute](#why-loads-wait-for-compute)). `RING` fragments memory the most.
* `FAST` and `MAX_REUSE` reuse freed memory sooner, so the kernel fits in
  less memory. A tensor can then take the address of a tensor freed shortly
  before, and the waits of loads for compute come back.

When SBUF runs out, see [Running out of memory](#running-out-of-memory).

#### HBM under RING

In HBM, the end of the memory under `RING` is the end of the DRAM of one
core, so the new allocation reuses freed HBM only after the kernel has used all
of that DRAM. The HBM that a kernel uses is then about the sum of all the HBM
tensors that it allocates, also of tensors that are never live at the same
time. This has the following effects:

* A kernel that reaches the end of the DRAM fails to compile with an HBM
  out-of-memory error. With `sbuf_allocation_fallback=True`, the new
  allocation then tries `MAX_REUSE` for HBM (see
  [sbuf_allocation_fallback](#sbuf_allocation_fallback)).
* With `lnc` greater than 1, the compilation also fails when the HBM of all
  the cores adds up to more than the DRAM of one core plus 10 percent.
* A kernel that compiles can need more device memory than is available when it
  is loaded. `sbuf_allocation_fallback` does not help in this case, because
  the compilation does not fail.

If such a kernel runs out of device memory, set
`experimental_hbm_allocation_mode=AllocationMode.FAST` or
`AllocationMode.MAX_REUSE`. These strategies reuse the HBM of a tensor after
its last use. A write into reused HBM waits for the reads of the tensor that
used it before, so compare the runtime with and without the change.

### Scheduling heuristic

`experimental_scheduling_heuristic` selects how the new scheduling chooses
the next instruction from the instructions that are ready, a
[`SchedulingHeuristic`](../programming/api/api-nki-compiler.md#nki-compiler-SchedulingHeuristic). It acts only with the new
scheduling (`allocation=Allocation.LINEAR` and `scheduling=True`).

* `ASAP` (the default, `None`): the instruction that can start first.
* `CRITICAL_PATH`: the instruction on the longest path to the outputs of the
  kernel.
* `DMA_PREFETCH`: a DMA before an instruction that is not a DMA.
* `TRIVIAL`: the program order of the kernel.

`ASAP` suits most kernels. Another value can make a kernel slower, so compare
the runtime with and without it.

## Troubleshooting

| Message or symptom | What to do |
| --- | --- |
| `ValueError: scheduling=True needs an allocation; set allocation=Allocation.LINEAR as well.` or `ValueError: scheduling=True needs allocation=Allocation.LINEAR, got allocation=...` | Set `allocation=Allocation.LINEAR` with `scheduling=True`. |
| `ValueError: <option> acts only when NKI allocates; it cannot be set with allocation=Allocation.COLORING.` | "NKI allocates" means the new allocation. Remove the option, or use `allocation=Allocation.LINEAR`. |
| `ValueError: <option> acts only when NKI schedules; set scheduling=True as well.` | "NKI schedules" means the new scheduling. Set `scheduling=True` and `allocation=Allocation.LINEAR`, or remove the option. |
| `TypeError: <option> must be an nki.compiler.AllocationMode or None` (or `SchedulingHeuristic`, `Allocation`, `OptLevel`) | Pass a member of the named enum, such as `AllocationMode.FAST`, not a string. |
| `NkiValidationError: Kernel '<name>' is called from inside another kernel but sets compile config that disagrees with the top-level kernel` | Give the nested kernel the same configuration as the top-level kernel, set the configuration only on the top-level kernel, or set `SpecializationConfig(allow_nested_config_override=True)` on the top-level kernel (see [allocation, scheduling and opt_level](#allocation-scheduling-and-opt_level)). |
| An option has no effect, and there is no error. | The option needs a flow that the kernel does not use (see [Options that need the new flow](#options-that-need-the-new-flow)), or the kernel fell back to the current flow (see the next row). Set `allocation=Allocation.LINEAR`, and `scheduling=True` for a scheduling option. |
| Warning: `Kernel '<name>': NKI memory allocation ran out of memory; the kernel was recompiled with neuronx-cc allocation.` | `nki_alloc_fallback=True` compiled the kernel in the current flow (see [nki_alloc_fallback](#nki_alloc_fallback)). Make the kernel fit (see [Running out of memory](#running-out-of-memory)), or remove `nki_alloc_fallback=True` to get the error itself. |
| A compile error that too many registers are live at the same time. | Set `register_load_reuse=False` (see [register_load_reuse](#register_load_reuse)). |
| `error: Out of DMA prefetch region in sbuf while allocating ...` | Raise `NKI_PREFETCH_RING_SIZE`. With `prefetch_auto`, you can also unset it to use the default region, whose bounds are soft (see [Sizing the prefetch region](#sizing-the-prefetch-region)). |
| `error: Out of memory in sbuf while allocating ...` | The requested SBUF strategy ran out of memory. Follow the steps in [Running out of memory](#running-out-of-memory). |
| A kernel in the new flow compiles, then fails with a device out-of-memory error when it is loaded or run. | The kernel allocates many or large HBM tensors, and `RING` reuses freed HBM only after it has used all the DRAM of the core. Set `experimental_hbm_allocation_mode=AllocationMode.FAST` or `AllocationMode.MAX_REUSE` (see [HBM under RING](#hbm-under-ring)). |
