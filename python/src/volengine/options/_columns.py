"""Batches as columns: one length, contiguous, of the dtype the C API reads."""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

INTEGER_COLUMNS: dict[str, type[np.generic]] = {"side": np.int32, "expiry": np.int64}


def broadcast(values: dict[str, ArrayLike]) -> dict[str, NDArray[Any]]:
    """The columns as 1-D arrays of one length, a scalar repeated to it; side int32, expiry int64 and the others
    float64. Columns of different lengths, more than one dimension, or an integer column holding a value that is not
    an integer of its type raise ValueError (a length-1 column is a column, not a scalar)."""
    arrays = [np.asarray(value) for value in values.values()]
    count = _length(arrays)
    return {name: _column(name, array, count) for name, array in zip(values, arrays, strict=True)}


def _length(arrays: list[NDArray[Any]]) -> int:
    if any(array.ndim > 1 for array in arrays):
        raise ValueError("every column must be a scalar or one-dimensional")
    lengths = {array.shape[0] for array in arrays if array.ndim == 1}
    if len(lengths) > 1:
        raise ValueError(f"the columns have different lengths: {sorted(lengths)}")
    if not lengths:
        return 1
    return int(lengths.pop())


def _column(name: str, array: NDArray[Any], count: int) -> NDArray[Any]:
    """`array` (or the scalar repeated `count` times) as the contiguous column the C API reads."""
    dtype = INTEGER_COLUMNS.get(name, np.float64)
    if array.ndim == 0:
        array = np.full(count, array)
    if dtype is np.float64:
        return np.ascontiguousarray(array, dtype=np.float64)
    return _integers(name, array, dtype)


def _integers(name: str, array: NDArray[Any], dtype: type[np.generic]) -> NDArray[Any]:
    if array.dtype.kind not in "biuf":
        raise ValueError(f"{name} must hold integers")
    converted = np.ascontiguousarray(array, dtype=dtype)
    if not np.array_equal(converted, array):
        raise ValueError(f"{name} must hold integers that fit {np.dtype(dtype).name}")
    return converted


def fit_to(value: ArrayLike, count: int) -> NDArray[np.float64]:
    """value as `count` float64 entries: a scalar repeats, a 1-D column must have exactly `count`."""
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 0:
        return np.full(count, array)
    if array.ndim > 1 or array.shape[0] != count:
        raise ValueError(f"expected a scalar or {count} values, got shape {array.shape}")
    return np.ascontiguousarray(array)


def pointer(array: NDArray[Any]) -> int:
    return int(array.ctypes.data)
