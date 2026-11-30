# nki.language — Dimensions & Indexing

> **Module**: nki.language
> **Functions**: 11

## Overview

Dimensions & Indexing instructions.

## Functions

### nki.language.affine_range {#nki-language-affine_range}

`nki.language.affine_range(start, stop, step)`

**Signature:**
```python
language.affine_range(start, stop=None, step=1)
```

Create a sequence for fully unrolled loop iteration.

Create a sequence of numbers for use as loop iterators in NKI, resulting in
a fully unrolled loop. This function is an alias for Python's `range()`
function. Prefer using `range()` directly instead.

> **Warning:**
>
> This API is deprecated and will be removed in future releases.
>

- **start** — start value (or stop if `stop` is None).
- **stop** — stop value (exclusive).
- **step** — step size.
**Returns:** an iterator yielding integer values from start to stop.

Examples:

```python
import nki.language as nl

# nki.language.affine_range
for i in nl.affine_range(input_tensor.shape[1] // 512):
    offset = i * 512
    tile = nl.load(input_tensor[0:128, offset:offset+512])
    result = nl.multiply(tile, tile)
    nl.store(out_tensor[0:128, offset:offset+512], result)
```

---

### nki.language.ds {#nki-language-ds}

`nki.language.ds(start, size)`

**Signature:**
```python
language.ds(start, size)
```

A `size`-element window starting at `start`.

Used inside an index expression: `t[nl.ds(start, size), :]` is equivalent
to `t[start:start + size, :]` for a compile-time `start`. `size` must
be a compile-time integer (the access pattern needs a static element count);
`start` may be an `int` or a runtime index (see
`NkiTensor.select`). A runtime `start` is only spelled this way,
because a slice needs both bounds while the kernel is built.

```python
t = nl.ndarray((128, 64), dtype=nl.float32, buffer=nl.sbuf)
t[:, nl.ds(8, 16)]        # static: columns 8..23

idx = nl.ndarray((1, 1), dtype=nl.uint32, buffer=nl.sbuf)
t[:, nl.ds(idx, 16)]      # runtime: 16 columns starting at idx

```

With a runtime `start` the window slides at execution time and the
resulting view is indirect (see `NkiTensor.is_indirect`).

- **start** — window start — compile-time `int` or a runtime
    `NkiTensor` / `VirtualRegister` / `NkiScalar`
- **size** — window length, must be a compile-time integer
**Returns:** a `DynamicSlice` to use inside an index expression

---

### nki.language.fori_loop {#nki-language-fori_loop}

`nki.language.fori_loop(lower, upper, body_fun, step, unroll)`

**Signature:**
```python
language.fori_loop(lower, upper, body_fun, step=1, unroll=None)
```

Structured counted loop over `range(lower, upper, step)`.

Executes `body_fun(i)` for each iteration value from `lower` to
`upper` (exclusive) with the given `step`. The body is a callable that
receives the current iteration value.

The loop is roughly equivalent to the following Python code:

```python
for i in range(lower, upper, step):
    body_fun(i)

```

By default (`unroll=None`) the compiler decides whether to unroll the
loop at all, and how much. `unroll=False` always keeps the loop rolled: it
compiles to a real on-device loop that branches on a counter, so a single
body is emitted and the bounds may be runtime values. `unroll=True` always
fully unrolls the loop at compile time, which replicates the body once per
iteration and emits no loop; compilation fails if a bound is known only at
run time.

The body receives the current iteration value `i` as a VirtualRegister or NkiScalar,
passed by value. Read it inside the body (for example, as a `scalar_offset`
into a tensor). The loop controls iteration via `lower`/`upper`/`step`,
so writing to `i` has no effect on the loop; carry any other loop state
through SBUF/HBM.

- **lower** — start value (int, VirtualRegister, or NkiScalar).
- **upper** — end value (exclusive) (int, VirtualRegister, or NkiScalar).
- **body_fun** — function `(i) -> None` called each iteration with the
                current iteration value. `i` is a `NkiScalar` unless
                either `lower` or `upper` is a  `VirtualRegister`,
                then it will be a `VirtualRegister`
- **step** — step size, must be a compile-time positive integer.
- **unroll** — `None` (default) lets the compiler decide; `False` keeps
               the loop rolled; `True` fully unrolls the loop and requires
               `lower` and `upper` known at compile time.
**Returns:** None. Side effects in `body_fun` persist after the loop.

A bound must be 32-bit: the loop compiles into a compare-and-branch that has
no 64-bit form, so an `nl.int64` scalar cannot bound it. A 64-bit scalar can
still be computed inside the body and used as an offset there.

A `NkiScalar` bound must be available on all engines: every
sequencer runs the loop, so a value bound to one sequencer is rejected.

Examples:

```python
import nki.isa as nisa
import nki.language as nl

# nki.language.fori_loop -- counted loop with a runtime (dynamic) upper bound
ub_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
nisa.dma_copy(dst=ub_sb, src=ub_input)
ub_reg = nisa.register_alloc()
nisa.register_load(ub_reg, ub_sb)

zeros = nl.zeros((1, N), dtype=nl.float32, buffer=nl.sbuf)
nisa.dma_copy(dst=output, src=zeros)
temp = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)

def body(i):
    # `i` is the loop induction register; read it as a dynamic offset
    nisa.dma_copy(
        dst=temp,
        src=data.ap([[1, 1], [1, 1]], scalar_offset=i, indirect_dim=1),
    )
    nisa.dma_copy(
        dst=output.ap([[1, 1], [1, 1]], scalar_offset=i, indirect_dim=1),
        src=temp,
    )

nl.fori_loop(0, ub_reg, body)
```

---

### nki.language.if_else {#nki-language-if_else}

`nki.language.if_else(cond, then_fn, else_fn)`

**Signature:**
```python
language.if_else(cond, then_fn, else_fn=None)
```

Run one callback according to a scalar condition.

Runs `then_fn()` when `cond` is nonzero, otherwise `else_fn()` if
provided. Scalar comparisons such as `a < b` can be passed directly.
Any nonzero value, including a negative value, selects then_fn.
The callbacks take no arguments and do not return anything.

A Python `bool` or `int` condition is resolved at compile time.
Only the selected callback is called, and no conditional control flow is
emitted.

- **cond** — A Python `bool` or `int`, or a 32-bit
             `NkiScalar`. Arithmetic expressions and scalar
             comparison results are accepted. It must be available on all
             engines: every sequencer runs the branch, so a value bound to
             one sequencer is rejected.
- **then_fn** — Function `() -> None` executed when `cond` is nonzero.
- **else_fn** — Optional function `() -> None` executed when `cond` is zero.
**Returns:** None.

Examples:

```python
import nki
import nki.isa as nisa
import nki.language as nl

@nki.jit
def if_else_kernel(flag, data):
    flag_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=flag_sb, src=flag)
    condition = nisa.scalar_load(flag_sb) > 0
    result = nl.ndarray(data.shape, dtype=data.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=result, src=data)

    def then_branch():
        nisa.tensor_scalar(result, result, op0=nl.add, operand0=10.0)

    def else_branch():
        nisa.tensor_scalar(result, result, op0=nl.add, operand0=-1.0)

    nl.if_else(condition, then_branch, else_branch)

    out = nl.ndarray(data.shape, dtype=data.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=result)
    return out
```

---

### nki.language.num_programs {#nki-language-num_programs}

`nki.language.num_programs(axes)`

**Signature:**
```python
language.num_programs(axes=0)
```

Number of SPMD programs along the given axes in the launch grid.

- **axes** — the axes of the launch grid. If not provided, returns the total
    number of programs along the entire launch grid.
**Returns:** the number of SPMD programs along `axes` in the launch grid.

---

### nki.language.program_id {#nki-language-program_id}

`nki.language.program_id(axis)`

**Signature:**
```python
language.program_id(axis=0)
```

Index of the current SPMD program along the given axis in the launch grid.

- **axis** — the axis of the launch grid.
**Returns:** the program id along `axis`.

---

### nki.language.program_ndim {#nki-language-program_ndim}

`nki.language.program_ndim()`

**Signature:**
```python
language.program_ndim()
```

Number of dimensions in the SPMD launch grid.

**Returns:** the number of dimensions in the launch grid, i.e. the number of axes. 0 if no grid.

---

### nki.language.sequential_range {#nki-language-sequential_range}

`nki.language.sequential_range(start, stop, step)`

**Signature:**
```python
language.sequential_range(start, stop=None, step=1)
```

Create a sequence for fully unrolled loop iteration.

Create a sequence of numbers for use as loop iterators in NKI, resulting in
a fully unrolled loop. This function is an alias for Python's `range()`
function. Prefer using `range()` directly instead.

> **Warning:**
>
> This API is deprecated and will be removed in future releases.
>

- **start** — start value (or stop if `stop` is None).
- **stop** — stop value (exclusive).
- **step** — step size.
**Returns:** an iterator yielding integer values from start to stop.

Examples:

```python
import nki.language as nl

# nki.language.sequential_range
for i in nl.sequential_range(input_tensor.shape[1] // 512):
    offset = i * 512
    tile = nl.load(input_tensor[0:128, offset:offset+512])
    result = nl.multiply(tile, tile)
    nl.store(out_tensor[0:128, offset:offset+512], result)
```

---

### nki.language.static_range {#nki-language-static_range}

`nki.language.static_range(start, stop, step)`

**Signature:**
```python
language.static_range(start, stop=None, step=1)
```

Create a sequence for fully unrolled loop iteration.

Create a sequence of numbers for use as loop iterators in NKI, resulting in
a fully unrolled loop. This function is an alias for Python's `range()`
function. Prefer using `range()` directly instead.

> **Warning:**
>
> This API is deprecated and will be removed in future releases.
>

- **start** — start value (or stop if `stop` is None).
- **stop** — stop value (exclusive).
- **step** — step size.
**Returns:** an iterator yielding integer values from start to stop.

Examples:

```python
import nki.language as nl

# nki.language.static_range -- fully unrolled iteration over tiles
for i in nl.static_range(input_tensor.shape[1] // 512):
    offset = i * 512
    tile = nl.load(input_tensor[0:128, offset:offset+512])
    result = nl.multiply(tile, tile)
    nl.store(out_tensor[0:128, offset:offset+512], result)
```

---

### nki.language.tile_size {#nki-language-tile_size}

`nki.language.tile_size()`

**Signature:**
```python
language.tile_size
```

Hardware tile size constants (pmax, psum_bank_fmax, gemm_stationary_fmax, etc.).

**Attributes**

| Name | Description |
| --- | --- |
| `pmax: int` | Maximum partition dimension of a tile. |
| `psum_fmax: int` | Maximum free dimension per PSUM bank per partition, in FP32 elements. |
| `psum_bank_fmax: int` | Maximum free dimension per PSUM bank per partition, in FP32 elements. |
| `psum_bank_fmax_bytes: int` | Maximum free dimension per PSUM bank per partition, in bytes. |
| `gemm_stationary_fmax: int` | Maximum free dimension of the stationary operand of General Matrix Multiplication on Tensor Engine |
| `gemm_moving_fmax: int` | Maximum free dimension of the moving operand of General Matrix Multiplication on Tensor Engine |
| `bn_stats_fmax: int` | Maximum free dimension of BN_STATS |
| `psum_min_align: int` | Minimum byte alignment requirement for PSUM free dimension address |
| `sbuf_min_align: int` | Minimum byte alignment requirement for SBUF free dimension address |
| `psum_num_banks` | Number of usable PSUM banks per partition |
| `sbuf_size_bytes` | Total SBUF capacity in bytes (all partitions combined). |
| `sbuf_fmax` | Maximum free dimension of a tile on SBUF buffer, in FP32 elements. |
| `sbuf_fmax_bytes` | Maximum free dimension of a tile on SBUF buffer, in bytes. |
| `total_available_sbuf_size` | Usable SBUF free dimension per partition, in bytes. |

---

### nki.language.while_loop {#nki-language-while_loop}

`nki.language.while_loop(init, body_fun)`

**Signature:**
```python
language.while_loop(init, body_fun)
```

Structured while loop with a register condition.

Loops while the condition register is nonzero, checking the condition before
each iteration (a true `while`, not `do-while`: if `init` is zero the
body never runs).

The loop is roughly equivalent to the following Python code:

```python
r = init
while r != 0:
    r = body_fun(r)

```

`init` may be a compile-time `int` or an `nl.int32` `NkiScalar`, including
a value from `nki.isa.scalar_load` or a scalar comparison. The body
receives the current condition, `r`, as a `NkiScalar`, and **returns**
the next condition, as in `return r - 1` or `return r > 1`. The loop
updates its own condition value; `init` retains its original value.
Carry any other loop state through SBUF/HBM.

Both the initial and returned conditions must be signed 32-bit values and
available on all engines. `nl.uint32`, 64-bit scalars and Python `bool`
values are rejected. To use an unsigned value, compare it with zero
(`value != 0`) to produce an `nl.int32` condition.
A 64-bit scalar can still be computed inside the body and used as an offset there.

- **init** — Initial condition, an `int` or a `NkiScalar`.
- **body_fun** — function `(r) -> r` called each iteration with the current
                condition value; returns the next condition, a `NkiScalar`
                or an `int`.
**Returns:** None. Side effects in `body_fun` persist after the loop.

Examples:

```python
import nki.isa as nisa
import nki.language as nl

# nki.language.while_loop -- count down a trip count read at run time
val = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
nisa.dma_copy(dst=val, src=data)
acc = nl.zeros((1, 1), dtype=nl.float32, buffer=nl.sbuf)

count_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
nisa.dma_copy(dst=count_sb, src=count_input)
count = nisa.scalar_load(count_sb)

def body(r):
    nisa.tensor_tensor(dst=acc, data1=acc, data2=val, op=nl.add)
    return r - 1

nl.while_loop(count, body)
```

---

