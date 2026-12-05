"""Opt-in, concrete-shape dry runs for a small subset of NumPy."""

from dataclasses import dataclass
from itertools import zip_longest
import linecache
from math import prod
from numbers import Integral, Number
from operator import index
import sys


class PreflightError(Exception):
    """Base error for a dry run."""


class ShapeMismatch(PreflightError):
    """The supplied concrete shapes are incompatible."""


class CouldNotCheck(PreflightError):
    """The execution needed a value or operation the backend does not model."""


def _error(kind, message):
    frame = sys._getframe(1)
    while frame and frame.f_globals is globals():
        frame = frame.f_back
    if frame:
        path, line = frame.f_code.co_filename, frame.f_lineno
        source = linecache.getline(path, line).strip()
        message = f"{path}:{line}: {message}" + (f"\n    {source}" if source else "")
    return kind(message)


def _dims(shape):
    try:
        try:
            return (index(shape),)
        except TypeError:
            return tuple(index(d) for d in shape)
    except TypeError:
        raise _error(CouldNotCheck, "expected concrete integer dimensions") from None


def _shape(value, op):
    if isinstance(value, ShapeArray):
        return value.shape
    if isinstance(value, (Number, bool)):
        return ()
    raise _error(CouldNotCheck, f"{op}: unsupported operand {type(value).__name__}")


def _broadcast(a, b, op):
    result = []
    for left, right in zip_longest(reversed(a), reversed(b), fillvalue=1):
        if left == right or right == 1:
            result.append(left)
        elif left == 1:
            result.append(right)
        else:
            raise _error(ShapeMismatch,
                         f"{op}: cannot broadcast {a} and {b} ({left} != {right})")
    return tuple(reversed(result))


def _binary(op, a, b):
    return ShapeArray(_broadcast(_shape(a, op), _shape(b, op), op))


def _matmul(a, b):
    left, right = _shape(a, "matmul"), _shape(b, "matmul")
    if not left or not right:
        raise _error(ShapeMismatch, f"matmul: expected arrays with rank >= 1, got {left} @ {right}")
    a = left if len(left) > 1 else (1, *left)
    b = right if len(right) > 1 else (*right, 1)
    if a[-1] != b[-2]:
        raise _error(ShapeMismatch,
                     f"matmul: {left} @ {right} requires {a[-1]} == {b[-2]}")
    return ShapeArray((*_broadcast(a[:-2], b[:-2], "matmul batch axes"),
                       *((a[-2],) if len(left) > 1 else ()),
                       *((b[-1],) if len(right) > 1 else ())))


@dataclass(frozen=True, eq=False)
class ShapeArray:
    shape: tuple[int, ...]

    def __post_init__(self):
        shape = _dims(self.shape)
        if any(d < 0 for d in shape):
            raise _error(ShapeMismatch, f"negative dimension in {shape}")
        object.__setattr__(self, "shape", shape)

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def size(self):
        return prod(self.shape)

    @property
    def T(self):
        return self.transpose()

    def __len__(self):
        if not self.ndim:
            raise _error(CouldNotCheck, "len() of a scalar array")
        return self.shape[0]

    def __bool__(self):
        raise _error(CouldNotCheck, "array values are unavailable in a dry run")

    def __iter__(self):
        raise _error(CouldNotCheck, "iteration over a fake array is not supported")

    def __array__(self, dtype=None, copy=None):
        raise _error(CouldNotCheck, "cannot convert a fake array to a real NumPy array")

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        raise _error(CouldNotCheck, f"array.{name} is not supported")

    def __matmul__(self, other):
        return _matmul(self, other)

    def __rmatmul__(self, other):
        return _matmul(other, self)

    def __add__(self, other):
        return _binary("add", self, other)

    def __sub__(self, other):
        return _binary("subtract", self, other)

    def __rsub__(self, other):
        return _binary("subtract", other, self)

    def __mul__(self, other):
        return _binary("multiply", self, other)

    def __truediv__(self, other):
        return _binary("divide", self, other)

    def __rtruediv__(self, other):
        return _binary("divide", other, self)

    __radd__ = __add__
    __rmul__ = __mul__

    def _inplace(self, op, other):
        result = _binary(op, self, other)
        if result.shape != self.shape:
            raise _error(ShapeMismatch,
                         f"{op}: in-place output cannot expand {self.shape} to {result.shape}")
        return self

    def __iadd__(self, other):
        return self._inplace("add", other)

    def __isub__(self, other):
        return self._inplace("subtract", other)

    def __imul__(self, other):
        return self._inplace("multiply", other)

    def __itruediv__(self, other):
        return self._inplace("divide", other)

    def __imatmul__(self, other):
        raise _error(CouldNotCheck, "in-place matmul is not supported")

    def __eq__(self, other):
        raise _error(CouldNotCheck, "array comparisons are not supported")

    __ne__ = __lt__ = __le__ = __gt__ = __ge__ = __eq__

    def reshape(self, *shape):
        dims = _dims(shape[0] if len(shape) == 1 else shape)
        if dims.count(-1) > 1 or any(d < -1 for d in dims):
            raise _error(ShapeMismatch, f"reshape: invalid target shape {dims}")
        known = prod(d for d in dims if d != -1)
        if -1 in dims and known and self.size % known == 0:
            return ShapeArray(tuple(self.size // known if d == -1 else d for d in dims))
        if -1 not in dims and self.size == known:
            return ShapeArray(dims)
        raise _error(ShapeMismatch, f"reshape: cannot reshape {self.shape} to {dims}")

    def transpose(self, *axes):
        if not axes or (len(axes) == 1 and axes[0] is None):
            return ShapeArray(self.shape[::-1])
        dims = _dims(axes[0] if len(axes) == 1 else axes)
        normalized = tuple(a + self.ndim if a < 0 else a for a in dims)
        if sorted(normalized) != list(range(self.ndim)):
            raise _error(ShapeMismatch, f"transpose: {dims} is not a permutation of {self.ndim} axes")
        return ShapeArray(tuple(self.shape[a] for a in normalized))

    def __getitem__(self, key):
        keys = key if isinstance(key, tuple) else (key,)
        trailing = self.ndim - sum(k is not None and k is not Ellipsis for k in keys)
        if trailing < 0 or sum(k is Ellipsis for k in keys) > 1:
            raise _error(ShapeMismatch, f"invalid index for shape {self.shape}")
        expanded = []
        for k in keys:
            expanded.extend([slice(None)] * trailing if k is Ellipsis else [k])
        shapes = iter(self.shape)
        out = []
        for k in expanded:
            if k is None:
                out.append(1)
                continue
            d = next(shapes)
            if isinstance(k, slice):
                try:
                    out.append(len(range(*k.indices(d))))
                except ValueError as exc:
                    raise _error(ShapeMismatch, f"slice: {exc}") from None
                except TypeError:
                    raise _error(CouldNotCheck, "slice indices must be concrete integers") from None
                continue
            if isinstance(k, bool) or not isinstance(k, Integral):
                raise _error(CouldNotCheck, "only basic integer and slice indexing is supported")
            i = index(k)
            if not -d <= i < d:
                raise _error(ShapeMismatch, f"index {i} out of bounds for axis of size {d}")
        return ShapeArray((*out, *shapes))


class _Linalg:
    @staticmethod
    def solve(a, b):
        left, right = _shape(a, "solve"), _shape(b, "solve")
        if len(left) > 2 or len(right) > 2:
            raise _error(CouldNotCheck, "np.linalg.solve: batched systems are not supported")
        if len(left) != 2 or left[0] != left[1]:
            raise _error(ShapeMismatch, f"solve: expected a square matrix, got {left}")
        if not right or left[0] != right[0]:
            raise _error(ShapeMismatch,
                         f"solve: incompatible coefficient and right-hand-side shapes {left} and {right}")
        # A shape check cannot tell whether the coefficient matrix is singular.
        return ShapeArray(right)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        raise _error(CouldNotCheck, f"np.linalg.{name} is not supported")


class _Numpy:
    linalg = _Linalg()

    @staticmethod
    def eye(N, M=None, *, dtype=float):
        return ShapeArray((N, N if M is None else M))

    @staticmethod
    def empty(shape, dtype=None, **options):
        if options:
            raise _error(CouldNotCheck, f"unsupported constructor options: {', '.join(options)}")
        return ShapeArray(shape)

    zeros = ones = empty
    matmul = staticmethod(_matmul)

    @staticmethod
    def maximum(a, b):
        return _binary("maximum", a, b)

    @staticmethod
    def reshape(a, shape):
        if not isinstance(a, ShapeArray):
            raise _error(CouldNotCheck, "reshape requires a fake array")
        return a.reshape(shape)

    @staticmethod
    def transpose(a, axes=None):
        if not isinstance(a, ShapeArray):
            raise _error(CouldNotCheck, "transpose requires a fake array")
        return a.transpose(axes)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        raise _error(CouldNotCheck, f"np.{name} is not supported")


np = _Numpy()
