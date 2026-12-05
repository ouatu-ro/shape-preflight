# Shape Preflight

Catch array shape problems before expensive NumPy execution.

Shape Preflight runs normal NumPy-style code once on metadata arrays instead of
real arrays. The metadata run records shape flow and reports requirements that
operations impose, such as `matmul` inner dimensions matching.

This is trace-time shape analysis: Python executes, but over symbolic metadata
values rather than numerical arrays.

## Dry-run a NumPy script

Install this repo with `pip install .`. For supported NumPy code, change
`import numpy as np` to `from preflight import np`:

```python
from preflight import np  # Swap back to NumPy to compute the numbers.

x = np.zeros((32, 64))
w = np.zeros((64, 16))
b = np.zeros((15,))
h = np.maximum(x @ w + b, 0)
```

This reports the source line and the incompatible shapes:
`add: cannot broadcast (32, 16) and (15,) (16 != 15)`.
Change the bias to `(16,)` and the dry run completes with
`h.shape == (32, 16)`. The fake constructors allocate no data buffers;
for an input normally read from a file, supply its shape to a fake constructor instead.

The concrete backend covers `empty`, `zeros`, `ones`, `@`/`matmul`,
`+`, `-`, `*`, `/`, `maximum`, `reshape`, `transpose`/`.T`,
and basic indexing. It checks shapes only, not dtypes or values.
`ShapeMismatch` means the concrete shapes don't work; `CouldNotCheck`
means an operation or value is unavailable. Python still runs, including
any side effects outside the fake NumPy calls. Other modules' NumPy
imports are unchanged.

The original symbolic demos below are still available.

## Example

```python
def matmul_program(x, w1, w2, *, iters=100, np=np):
    h = x
    for _ in range(iters):
        h = np.maximum(h @ w1, 0)
    return h @ w2
```

Given:

```text
x:  Mat<float32, n, d>
w1: Mat<float32, d, d>
w2: Mat<float32, k, out>
```

the final `h @ w2` requires `d == k`. If the input specs do not guarantee that,
preflight reports an unresolved obligation before real arrays are allocated.

## Try It

```bash
uv run shape_preflight.py matmul --w2-rows d --iters 3
uv run shape_preflight.py matmul --w2-rows k --iters 500
uv run shape_preflight.py matmul --w2-rows k --d 64 --k 32 --iters 3

uv run shape_preflight.py vector foo bar baz
uv run shape_preflight.py vector --case empty
```

Underconstrained input specs:

```text
unresolved obligations:
  [1003] matmul: requires d == k

preflight report:
  potential shape failure at matmul node [1003]
    required: d == k
    example failing assignment: d = 64, k = 32
```

Concrete contradiction:

```text
violations:
  [9] matmul: inner dimension requires d=64 == k=32
```

## Why

On large inputs, preflight can find the shape problem before NumPy does the
expensive loop:

```bash
uv run shape_preflight.py matmul --preset large --w2-rows k --iters 500
uv run shape_preflight.py matmul --preset large --run execute --w2-rows k --iters 500
```

Example timings:

```text
PREFLIGHT model-only: ok elapsed=0.001915s
EXECUTE model-only: error elapsed=14.181211s
```

## DOT

```bash
uv run shape_preflight.py matmul --w2-rows k --iters 3 --dot-file shape.dot
```

## Files

- `shape_preflight.py`: CLI and demo programs
- `preflight_core.py`: metadata arrays, dimensions, DAG, and NumPy-like backend
