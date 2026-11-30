# nki.compiler — Compiler Configuration

> **Module**: nki.compiler
> **Functions**: 7

## Overview

Compiler Configuration instructions.

## Functions

### nki.compiler.AddressRotation {#nki-compiler-AddressRotation}

`nki.compiler.AddressRotation(value)`

**Signature:**
```python
compiler.AddressRotation(value)
```

Which tensors the compiler can move to a different SBUF address or PSUM
bank after allocation (see `CompileConfig.address_rotation`).

- `AUTO` (default): the compiler can move the tensors that the current
  allocation places. A tensor whose address is fixed keeps it: a tensor
  allocated with `nl.ndarray(..., address=...)`, and, in the new flow,
  every tensor that the new allocation places.
- `ENABLE`: the compiler can move every tensor, also a tensor whose
  address is fixed.
- `DISABLE`: the compiler moves no tensor.

**Attributes**

| Name | Description |
| --- | --- |
| `AUTO` |  |
| `ENABLE` |  |
| `DISABLE` |  |

---

### nki.compiler.Allocation {#nki-compiler-Allocation}

`nki.compiler.Allocation(value)`

**Signature:**
```python
compiler.Allocation(value)
```

How the compiler assigns SBUF, PSUM and HBM addresses to the tiles of
the kernel (`CompileConfig.allocation`).

- `COLORING`: the current flow. The compiler allocates the tiles with
  graph coloring after it traces the kernel.
- `LINEAR`: the new flow. The compiler allocates the tiles with linear
  scan before the rest of compilation. It assigns an address to a tile at
  its first write and releases the address after its last read.

See [allocation, scheduling and opt_level](../../deep-dives/nki-compile-config.md#allocation-scheduling-and-opt_level).

**Attributes**

| Name | Description |
| --- | --- |
| `COLORING` |  |
| `LINEAR` |  |

---

### nki.compiler.AllocationMode {#nki-compiler-AllocationMode}

`nki.compiler.AllocationMode(value)`

**Signature:**
```python
compiler.AllocationMode(value)
```

How the new allocation selects an address for each tile
(`CompileConfig.experimental_allocation_mode`).

- `RING`: give each tile a fresh address, and reuse freed memory only
  after the allocation wraps around, so a DMA into a new tile seldom
  waits for compute that reads an earlier tile. Fragments SBUF the most.
  In PSUM, rotates through the 8 banks.
- `FAST`: stack tiles whose lifetimes nest, and put every other tile in
  the freed memory that fits it best. Compact, but a tile can take the
  address of a tile freed shortly before, so a DMA into it waits for the
  compute that reads the earlier tile.
- `MAX_REUSE`: always put a tile in the freed memory that fits it best.
  Uses the least memory, with the least overlap of loads and compute.

**Attributes**

| Name | Description |
| --- | --- |
| `RING` |  |
| `FAST` |  |
| `MAX_REUSE` |  |

---

### nki.compiler.CompileConfig {#nki-compiler-CompileConfig}

`nki.compiler.CompileConfig()`

**Signature:**
```python
compiler.CompileConfig
```

Per-kernel compile configuration passed to `@nki.jit(compile_config=...)`.

Options that change how the compiler allocates, schedules and optimizes
the kernel. Every option is keyword-only. See [NKI Compile Configuration](../../deep-dives/nki-compile-config.md#nki-compile-configuration) for
the current and new flows and for the options that need more than a few
sentences.

**Attributes**

| Name | Description |
| --- | --- |
| `allocation: Allocation \| None` | How the compiler allocates the tiles of the kernel (an `Allocation`). |
| `scheduling: bool \| None` | Whether the compiler schedules the instructions of the kernel in the new flow, before the rest of compilation. |
| `opt_level: OptLevel \| None` | How many optimizations the compiler applies in the new flow (an `OptLevel`). |
| `address_rotation: AddressRotation` | Which tensors the compiler can move to a different SBUF address or PSUM bank after allocation, so that a write no longer waits for a read of a different tensor that shares its memory (an `AddressRotation`). |
| `non_ssa_legalization: bool` | Let the compiler split a tensor that the kernel fills again with unrelated data into one copy per use. |
| `dead_code_elim: bool` | Let the compiler remove instructions whose output is never read, and `nisa.tensor_copy` instructions whose readers can read the source directly. |
| `barrier_check: bool` | Compile with the LNC core barrier checker enabled. |
| `prefetch_auto: bool \| None` | Keep DMA prefetch tensors apart from compute tensors in SBUF, so that a DMA that loads the next tile does not wait for compute that still reads the current one. |
| `nki_alloc_fallback: bool` | Compile the kernel again in the current flow when the new allocation runs out of SBUF, PSUM or HBM, instead of raising the out-of-memory error. |
| `dma_copy_elim: bool \| None` | Remove a `nisa.dma_copy` that loads data that an earlier `nisa.dma_copy` already loaded into SBUF. |
| `element_widening: bool \| None` | Run a `nisa.tensor_copy` that does not convert the data type, or a `nisa.memset` to zero, of 1- or 2-byte elements on fewer 2- or 4-byte elements. |
| `tensor_copy_elim: bool \| None` | Remove a `nisa.tensor_copy` whose readers can read the source of the copy directly, before the new allocation, so that the copy takes no memory and no engine time. |
| `remove_unused_instructions: bool \| None` | Remove an instruction whose output no other instruction reads, before the new allocation, so that the instruction takes no engine time and its tile takes no memory. |
| `remove_overwritten_writes: bool \| None` | Remove an instruction whose output is fully overwritten before an instruction reads it, before the new allocation, so that the instruction takes no engine time. |
| `split_reused_buffers: bool \| None` | Split a single-buffered SBUF tile that the kernel fills again with unrelated data into one tile per use, so that the new allocation can put the tiles at different addresses and the load for the next use can start while the previous use is still read. |
| `experimental_allocation_mode: AllocationMode \| None` | How the new allocation selects addresses in SBUF, HBM and PSUM (an `AllocationMode`). |
| `experimental_sbuf_allocation_mode: AllocationMode \| None` | How the new allocation selects addresses in SBUF only. |
| `experimental_hbm_allocation_mode: AllocationMode \| None` | How the new allocation selects addresses in HBM only. |
| `experimental_psum_allocation_mode: AllocationMode \| None` | How the new allocation selects addresses in PSUM only. |
| `sbuf_allocation_fallback: bool` | When the new allocation runs out of SBUF or HBM, retry with more compact strategies before failing. |
| `engine_balancing: bool \| None` | Let the new scheduling choose the engine of each instruction that has no `engine=` and that more than one engine can run, such as `nisa.tensor_scalar`, `nisa.tensor_tensor` or `nisa.memset`, instead of its default engine. |
| `experimental_scheduling_heuristic: SchedulingHeuristic \| None` | How the new scheduling selects the next instruction from the ready instructions (a `SchedulingHeuristic`). |
| `register_load_reuse: bool` | Let instructions that take the same SBUF tile as their `scalar_offset` share one register load of the index, instead of one load each. |

---

### nki.compiler.OptLevel {#nki-compiler-OptLevel}

`nki.compiler.OptLevel(value)`

**Signature:**
```python
compiler.OptLevel(value)
```

How many optimizations the compiler applies in the new flow
(`CompileConfig.opt_level`).

- `O0`: a predictable baseline. Each instruction that can run on more
  than one engine and has no `engine=` runs on its default engine, also
  `nisa.tensor_copy`.
- `O1` (default): the compiler chooses the engine of each
  `nisa.tensor_copy` that has no `engine=`. Other instructions that
  have no `engine=` run on their default engine, unless
  `engine_balancing` is on.
- `O2`: `O1`, plus the optimizations that the flow can turn on, for
  example `prefetch_auto`, `dma_copy_elim` and `element_widening`.

The current flow is the same at every level. See
[Optimization levels](../../deep-dives/nki-compile-config.md#optimization-levels).

**Attributes**

| Name | Description |
| --- | --- |
| `O0` |  |
| `O1` |  |
| `O2` |  |

---

### nki.compiler.SchedulingHeuristic {#nki-compiler-SchedulingHeuristic}

`nki.compiler.SchedulingHeuristic(value)`

**Signature:**
```python
compiler.SchedulingHeuristic(value)
```

How the new scheduling selects the next instruction from the ready
instructions (`CompileConfig.experimental_scheduling_heuristic`).

- `ASAP` (default): select the instruction that can start first.
- `CRITICAL_PATH`: prefer the instruction on the longest path to the
  kernel's outputs.
- `DMA_PREFETCH`: prefer a DMA to an instruction that is not a DMA.
- `TRIVIAL`: keep the program order of the kernel.

**Attributes**

| Name | Description |
| --- | --- |
| `ASAP` |  |
| `CRITICAL_PATH` |  |
| `DMA_PREFETCH` |  |
| `TRIVIAL` |  |

---

### nki.compiler.SpecializationConfig {#nki-compiler-SpecializationConfig}

`nki.compiler.SpecializationConfig()`

**Signature:**
```python
compiler.SpecializationConfig
```

Per-kernel specialization-time config passed to `@nki.jit(specialization_config=...)`.

Options that tune the specialization phase (turning the kernel into IR).

**Attributes**

| Name | Description |
| --- | --- |
| `allow_nested_config_override: bool` | When this kernel is the top-level compiled kernel, warn (instead of raising) if a nested @nki.jit sub-kernel's config disagrees, and let it inline under this kernel's config. |

---

