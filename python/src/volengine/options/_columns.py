"""Batches as columns: broadcast to one length, contiguous, of the dtype the C API reads."""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


def broadcast(values: dict[str, ArrayLike], integers: tuple[str, ...] = ("side",)) -> dict[str, NDArray[Any]]:
    """The columns broadcast to one 1-D length (scalars repeat), int32 for `integers` and float64 otherwise; a column
    that does not broadcast raises ValueError."""
    arrays = [np.asarray(value) for value in values.values()]
    if any(array.ndim > 1 for array in arrays):
        raise ValueError("every column must be a scalar or one-dimensional")
    shaped = np.broadcast_arrays(*arrays)
    result: dict[str, NDArray[Any]] = {}
    for name, array in zip(values, shaped, strict=True):
        dtype = np.int32 if name in integers else np.float64
        result[name] = np.ascontiguousarray(array.reshape(-1), dtype=dtype)
    return result


def fit_to(value: ArrayLike, count: int, dtype: type[np.generic] = np.float64) -> NDArray[Any]:
    """value broadcast to `count` entries, contiguous; ValueError when it has another length."""
    array = np.asarray(value, dtype=dtype)
    if array.ndim > 1:
        raise ValueError("every column must be a scalar or one-dimensional")
    return np.ascontiguousarray(np.broadcast_to(array, (count,)))


def pointer(array: NDArray[Any]) -> int:
    return int(array.ctypes.data)
