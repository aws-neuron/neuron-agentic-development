# nki — Errors

> **Modules**: nki, nki.isa
> **Types**: 2

## Overview

Exception types raised by NKI APIs.

## Types

### nki.MultiRankExecutionError {#nki-MultiRankExecutionError}

`nki.MultiRankExecutionError()`

**Signature:**
```python
nki.MultiRankExecutionError
```

Raised when one or more ranks fail during multi-rank execution.

`rank_failures` maps each failing rank id to the exception it raised.

**Attributes**

| Name | Description |
| --- | --- |
| `rank_failures: dict[int, Exception]` | The exception raised by each failing rank, keyed by rank id. |

---

### nki.isa.NkiValidationError {#nki-isa-NkiValidationError}

`nki.isa.NkiValidationError()`

**Signature:**
```python
isa.NkiValidationError
```

Raised when hardware constraints are violated.

---

