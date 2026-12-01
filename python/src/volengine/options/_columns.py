"""Batches as columns: broadcast to one length, contiguous, of the dtype the C API reads."""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


INTEGER_COLUMNS: dict[str, type[np.generic]] = {"side": np.int32, "expiry": np.int64}


def broadcast(values: dict[str, ArrayLike]) -> dict[str, NDArray[Any]]:
    """The columns broadcast to one 1-D length (scalars repeat), side int32, expiry int64 and the others float64; a
    column that does not broadcast raises ValueError."""
    arrays = [np.asarray(value) for value in values.values()]
    if any(array.ndim > 1 for array in arrays):
        raise ValueError("every column must be a scalar or one-dimensional")
    result: dict[str, NDArray[Any]] = {}
    for name, array in zip(values, _same_length(arrays), strict=True):
        result[name] = np.ascontiguousarray(array.reshape(-1), dtype=INTEGER_COLUMNS.get(name, np.float64))
    return result


def _same_length(arrays: list[NDArray[Any]]) -> list[NDArray[Any]]:
    """The arrays as they are when they already share one 1-D length (the usual case, and the cheap one), else
    broadcast."""
    if all(array.ndim == 1 for array in arrays) and len({array.shape[0] for array in arrays}) == 1:
        return arrays
    return list(np.broadcast_arrays(*arrays))


def fit_to(value: ArrayLike, count: int, dtype: type[np.generic] = np.float64) -> NDArray[Any]:
    """value broadcast to `count` entries, contiguous; ValueError when it has another length."""
    array = np.asarray(value, dtype=dtype)
    if array.ndim > 1:
        raise ValueError("every column must be a scalar or one-dimensional")
    return np.ascontiguousarray(np.broadcast_to(array, (count,)))


def pointer(array: NDArray[Any]) -> int:
    return int(array.ctypes.data)
