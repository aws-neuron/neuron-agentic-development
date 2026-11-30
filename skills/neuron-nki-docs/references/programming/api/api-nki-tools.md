# nki — Tools

> **Module**: nki
> **Functions**: 5

## Overview

Tools instructions.

## Functions

### nki.execute {#nki-execute}

`nki.execute(kernel, *args, **kwargs)`

**Signature:**
```python
nki.execute(kernel, *args, **kwargs)
```

Specializes a kernel into a NEFF (Neuron Executable File Format) and executes it
on hardware. `kernel` may be a `nki.jit` kernel or a plain Python function.

**Example**

```python
import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

@nki.jit
def matmul_kernel(X: nl.NkiTensor, y: nl.NkiTensor) -> nl.NkiTensor:
    X_sbuf = nl.ndarray(shape=X.shape, dtype=X.dtype, buffer=nl.sbuf)
    y_sbuf = nl.ndarray(shape=y.shape, dtype=y.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=X_sbuf, src=X)
    nisa.dma_copy(dst=y_sbuf, src=y)

    z_psum = nl.matmul(X_sbuf, y_sbuf)  # X @ y
    z_sbuf = nl.ndarray(shape=z_psum.shape, dtype=X.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(z_sbuf, z_psum)

    z = nl.ndarray(shape=z_sbuf.shape, dtype=X.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=z, src=z_sbuf)
    return z

X = np.random.rand(2, 2).astype(np.float32)
y = np.random.rand(2, 1).astype(np.float32)

# Specialization and execution.
results = nki.execute(matmul_kernel, X, y)

```

- **kernel** — The kernel to execute, either a `nki.jit` kernel or a plain
               Python function.
- **args** — Positional arguments to pass to `kernel`.
- **kwargs** — Keyword arguments to pass to `kernel`.
**Returns:** The kernel's return value.

---

### nki.jit {#nki-jit}

`nki.jit(fn, compile_config, specialization_config, **kwargs)`

**Signature:**
```python
nki.jit(fn=None, compile_config=None, specialization_config=None, **kwargs)
```

Just-in-time compile a top-level NKI function to run on NeuronDevices.

The returned callable detects the current framework and compiles the function as a
custom operator. It detects the current framework by inspecting its arguments:

- `torch.Tensor`: uses PyTorch integration.
- `jax.Array`: uses JAX integration.
- `np.ndarray`: compiles and executes standalone kernel, without a framework.

You might need to explicitly set the target platform using the
`NEURON_PLATFORM_TARGET_OVERRIDE` environment variable. Supported values:

- `trn1|inf2|gen2`
- `trn2|gen3`
- `trn3|gen4`

Configure the LNC (Logical NeuronCore) degree by setting the
`NEURON_LOGICAL_NC_CONFIG` environment variable to 1 or 2 before invoking
the kernel. If the LNC degree is not explicitly set, the default is LNC=1.

Per-kernel config is passed through two typed objects:

- `compile_config` -- a `nki.compiler.CompileConfig` of options that
  impact downstream compiler behavior (`address_rotation`,
  `non_ssa_legalization`, `dead_code_elim`, `barrier_check`,
  `prefetch_auto`, `nki_alloc_fallback`, `dma_copy_elim`,
  `element_widening`, `tensor_copy_elim`,
  `remove_unused_instructions`, `remove_overwritten_writes`,
  `split_reused_buffers`, `experimental_allocation_mode`,
  `experimental_sbuf_allocation_mode`, `experimental_hbm_allocation_mode`,
  `experimental_psum_allocation_mode`, `sbuf_allocation_fallback`,
  `engine_balancing`, `experimental_scheduling_heuristic`,
  `register_load_reuse`, `allocation`, `scheduling`, `opt_level`).
  Every field is keyword-only.
- `specialization_config` -- a `nki.compiler.SpecializationConfig` of
  options that tune the specialization phase (`allow_nested_config_override`).

e.g.::

    from nki.compiler import CompileConfig, SpecializationConfig

    @nki.jit(compile_config=CompileConfig(non_ssa_legalization=True))
    def my_kernel(...): ...

`SpecializationConfig.allow_nested_config_override` -- when this kernel is used
as the top-level compiled kernel:

* default (`False`): a nested sub-kernel whose config disagrees raises an error.
* `True`: warn instead, and inline the sub-kernel under this kernel's config.

Useful for composing @nki.jit kernels whose config you cannot edit.

Returns a `Kernel` instance wrapping the decorated function.

---

### nki.multi_rank_execute {#nki-multi_rank_execute}

`nki.multi_rank_execute(kernel, world_size, per_rank_inputs)`

**Signature:**
```python
nki.multi_rank_execute(kernel, world_size, per_rank_inputs)
```

Specializes a kernel into a NEFF (Neuron Executable File Format) and executes it
on hardware across multiple ranks. `kernel` may be a `nki.jit` kernel or
a plain Python function.

`per_rank_inputs` gives each rank an `(args, kwargs)` pair, where `args` is
a tuple and `kwargs` is a dict. It is either a sequence in rank order or a
mapping with one key for each rank from `0` to `world_size - 1`. Rank `r`
runs `kernel(*args, **kwargs)` with its pair.

Every rank runs the same NEFF, so each rank must pass arguments for the same
parameters. Tensor arguments are dynamic: they are NumPy arrays
(`numpy.ndarray`) whose contents can differ across ranks, but they must have
the same shape and dtype on every rank. All other arguments are static and must
be equal on every rank.

**Example**

```python
import nki
import nki.collectives as nccl
import nki.isa as nisa
import nki.language as nl
import numpy as np

@nki.jit
def all_reduce_kernel(x, replica_group):
    src = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.private_hbm)
    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=src, src=x)
    nccl.all_reduce(srcs=[src], dsts=[out], replica_group=replica_group, op=nl.add)
    return out

```

Run it on two ranks:

```python
# Rank r's input is filled with r.
inputs = [np.full((128, 512), rank, dtype=np.float32) for rank in range(2)]
replica_group = nccl.ReplicaGroup([[0, 1]])

results = nki.multi_rank_execute(
    all_reduce_kernel,
    world_size=2,
    per_rank_inputs=[((x,), {"replica_group": replica_group}) for x in inputs],
)

# Every rank returns the sum of all ranks' inputs.
for out in results:
    np.testing.assert_allclose(out, inputs[0] + inputs[1])

```

- **kernel** — The kernel to execute, either a `nki.jit` kernel or a plain
               Python function.
- **world_size** — Number of ranks to execute on.
- **per_rank_inputs** — Each rank's `(args, kwargs)` pair, as a sequence in
                        rank order or a mapping keyed by rank.
**Returns:** A list with one entry per rank, where entry `i` is rank `i`'s return
         value.

---

### nki.multi_rank_simulate {#nki-multi_rank_simulate}

`nki.multi_rank_simulate(kernel, world_size, per_rank_inputs)`

**Signature:**
```python
nki.multi_rank_simulate(kernel, world_size, per_rank_inputs)
```

Run a kernel across multiple ranks in one CPU process.

> **Warning:**
>
> This API is experimental and may change in future releases.
>

`per_rank_inputs` gives each rank an `(args, kwargs)` pair, where
`args` is a tuple and `kwargs` is a dict. It is either a sequence in rank
order or a mapping with one key for each rank from `0` to
`world_size - 1`. Rank `r` runs `kernel(*args, **kwargs)` with its pair.

Every rank runs the same kernel specialization, so each rank must pass
arguments for the same parameters. Tensor arguments are dynamic: they are
NumPy arrays (`numpy.ndarray`) whose contents can differ across ranks, but
they must have the same shape and dtype on every rank. All other arguments
are static and must be equal on every rank.

**Example**

```python
import nki
import nki.collectives as nccl
import nki.isa as nisa
import nki.language as nl
import numpy as np

@nki.jit
def all_reduce_kernel(x, replica_group):
    src = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.private_hbm)
    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=src, src=x)
    nccl.all_reduce(srcs=[src], dsts=[out], replica_group=replica_group, op=nl.add)
    return out

```

Run it on two ranks:

```python
# Rank r's input is filled with r.
inputs = [np.full((128, 512), rank, dtype=np.float32) for rank in range(2)]
replica_group = nccl.ReplicaGroup([[0, 1]])

results = nki.multi_rank_simulate(
    all_reduce_kernel,
    world_size=2,
    per_rank_inputs=[((x,), {"replica_group": replica_group}) for x in inputs],
)

# Every rank returns the sum of all ranks' inputs.
for out in results:
    np.testing.assert_allclose(out, inputs[0] + inputs[1])

```

Args:
  kernel: NKI kernel decorated with `@nki.jit`, or a plain Python function.
  world_size: Number of ranks to simulate.
  per_rank_inputs: Each rank's `(args, kwargs)` pair, as a sequence in rank
    order or a mapping keyed by rank.

Returns:
  A list containing each rank's kernel return value, in rank order.

---

### nki.simulate {#nki-simulate}

`nki.simulate(kernel)`

**Signature:**
```python
nki.simulate(kernel)
```

Create a CPU-simulated version of an NKI kernel.

> **Warning:**
>
> This API is experimental and may change in future releases.
>

See NKI CPU Simulator for full documentation including target platform
selection, precise floating-point mode, debugging, and known limitations.

Example::

    import os

    @nki.jit
    def my_kernel(a, b): ...

    # Explicit simulation
    result = nki.simulate(my_kernel)(a_np, b_np)

    # With LNC2
    os.environ["NEURON_LOGICAL_NC_CONFIG"] = "2"
    result = nki.simulate(my_kernel)(a_np, b_np)

Args:
  kernel: NKI kernel function, typically decorated with `@nki.jit`.
    If a plain function is passed, it is automatically wrapped.

Returns:
  A callable that, when invoked with NumPy arrays or torch Tensors,
  executes the kernel on CPU and returns results in the same format
  (NumPy arrays or torch Tensors respectively).

---

