"""The volatility surface of one session: quote admission and the IvyDB Gaussian kernel."""

import ctypes
import functools
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._native import Handle, check, create_handle, lib
from ._columns import broadcast, pointer

DEFAULT_TENORS = (30.0, 60.0, 91.0, 122.0, 152.0, 182.0, 273.0, 365.0)
DEFAULT_DELTAS = tuple(step / 20 for step in range(2, 19))
QUOTE_FIELDS = ("side", "strike", "forward", "t", "days", "mid", "spread", "vol", "vega")
INPUT_FIELDS = ("days", "call_delta", "vol", "vega", "expiry")


@dataclass(frozen=True)
class SurfaceOptions:
    """The admission limits, the vol bracket, the grid (calendar days x call deltas) and the kernel (bandwidths are
    variances); the defaults are the library's."""

    min_premium: float = 0.01
    max_relative_spread: float = 0.5
    min_days: float = 7.0
    low: float = 0.001
    high: float = 5.0
    tenor_days: tuple[float, ...] = DEFAULT_TENORS
    deltas: tuple[float, ...] = DEFAULT_DELTAS
    tenor_bandwidth: float = 0.1
    delta_bandwidth: float = 0.01
    min_coverage: float = 0.5

    def __post_init__(self) -> None:
        object.__setattr__(self, "tenor_days", tuple(float(days) for days in self.tenor_days))
        object.__setattr__(self, "deltas", tuple(float(delta) for delta in self.deltas))

    def build(self) -> Handle:
        """A new native options handle with these settings."""
        handle = create_handle(lib.ve_surface_options_create, lib.ve_surface_options_free)
        tenors = np.ascontiguousarray(self.tenor_days, dtype=np.float64)
        deltas = np.ascontiguousarray(self.deltas, dtype=np.float64)
        check(lib.ve_surface_options_set_admission(
            handle.pointer, self.min_premium, self.max_relative_spread, self.min_days))
        check(lib.ve_surface_options_set_vol_bracket(handle.pointer, self.low, self.high))
        check(lib.ve_surface_options_set_grid(
            handle.pointer, pointer(tenors), tenors.size, pointer(deltas), deltas.size))
        check(lib.ve_surface_options_set_kernel(
            handle.pointer, self.tenor_bandwidth, self.delta_bandwidth, self.min_coverage))
        return handle


DEFAULT_OPTIONS = SurfaceOptions()


@functools.lru_cache(maxsize=16)
def native_options(options: SurfaceOptions) -> Handle:
    """The native handle of `options`, built once and shared: the C API only reads it, so concurrent calls may use it."""
    return options.build()


@dataclass(frozen=True)
class Quotes:
    """One session's quotes as columns (scalars repeat): side, strike, forward F, t (vol-clock years), calendar days
    to expiry, the mid of the offers, the spread (ask - bid; NaN without both offers), and the vol and vega at the mid
    (vega in any positive scale). Form mid and spread from the quoted decimals or ticks: an ask - bid computed in
    floating point may land just over the spread limit."""

    side: ArrayLike
    strike: ArrayLike
    forward: ArrayLike
    t: ArrayLike
    days: ArrayLike
    mid: ArrayLike
    spread: ArrayLike
    vol: ArrayLike
    vega: ArrayLike

    def __post_init__(self) -> None:
        for name, array in broadcast({name: getattr(self, name) for name in QUOTE_FIELDS}).items():
            object.__setattr__(self, name, array)


@dataclass(frozen=True)
class KernelInputs:
    """The admitted options of one session: calendar days to expiry, call delta on the forward, vol, vega and an
    integer id per expiry (used only to count expiries)."""

    days: ArrayLike
    call_delta: ArrayLike
    vol: ArrayLike
    vega: ArrayLike
    expiry: ArrayLike

    def __post_init__(self) -> None:
        for name, array in broadcast({name: getattr(self, name) for name in INPUT_FIELDS}).items():
            object.__setattr__(self, name, array)


@dataclass(frozen=True)
class Surface:
    """Grids of tenor_days x deltas (a row per tenor), NaN where a point is null (coverage below the floor, no vega);
    option and expiry counts of weight >= 0.01; per tenor atm = vol(0.50), rr25 = vol(0.25) - vol(0.75) and
    bf25 = (vol(0.25) + vol(0.75)) / 2 - atm."""

    tenor_days: NDArray[np.float64]
    deltas: NDArray[np.float64]
    vol: NDArray[np.float64]
    coverage: NDArray[np.float64]
    option_counts: NDArray[np.uintp]
    expiry_counts: NDArray[np.uintp]
    atm: NDArray[np.float64]
    rr25: NDArray[np.float64]
    bf25: NDArray[np.float64]


def admit(quotes: Quotes, options: SurfaceOptions | None = None) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """Whether each quote enters the surface, and its call delta N(d1) on the forward (NaN where refused). A forward
    that is not finite and positive raises VolEngineError; any other bad field only refuses its quote."""
    count = int(np.asarray(quotes.side).shape[0])
    admitted = np.empty(count, dtype=np.int32)
    call_delta = np.empty(count, dtype=np.float64)
    columns = [pointer(np.asarray(getattr(quotes, name))) for name in QUOTE_FIELDS]
    handle = native_options(options or DEFAULT_OPTIONS)
    check(lib.ve_surface_admit(handle.pointer, count, *columns, pointer(admitted), pointer(call_delta)))
    return admitted.astype(np.bool_), call_delta


def _copy(function: Callable[..., int], surface: int, ctype: Any, dtype: Any) -> NDArray[Any]:
    data = ctypes.POINTER(ctype)()
    length = ctypes.c_size_t()
    check(function(surface, ctypes.byref(data), ctypes.byref(length)))
    if length.value == 0:
        return np.empty(0, dtype=dtype)
    # One copy out of the surface (string_at); the bytearray keeps the array writable, like every other result.
    return np.frombuffer(bytearray(ctypes.string_at(data, length.value * ctypes.sizeof(ctype))), dtype=dtype)


def _read(surface: int) -> Surface:
    def doubles(function: Callable[..., int]) -> NDArray[np.float64]:
        return _copy(function, surface, ctypes.c_double, np.float64)

    tenors = doubles(lib.ve_surface_tenor_days)
    deltas = doubles(lib.ve_surface_deltas)
    shape = (tenors.size, deltas.size)
    return Surface(
        tenor_days=tenors,
        deltas=deltas,
        vol=doubles(lib.ve_surface_vol).reshape(shape),
        coverage=doubles(lib.ve_surface_coverage).reshape(shape),
        option_counts=_copy(lib.ve_surface_option_counts, surface, ctypes.c_size_t, np.uintp).reshape(shape),
        expiry_counts=_copy(lib.ve_surface_expiry_counts, surface, ctypes.c_size_t, np.uintp).reshape(shape),
        atm=doubles(lib.ve_surface_atm),
        rr25=doubles(lib.ve_surface_rr25),
        bf25=doubles(lib.ve_surface_bf25),
    )


def fit_surface(inputs: KernelInputs, options: SurfaceOptions | None = None) -> Surface:
    """The surface of one session."""
    count = int(np.asarray(inputs.days).shape[0])
    columns = [pointer(np.asarray(getattr(inputs, name))) for name in INPUT_FIELDS]
    handle = native_options(options or DEFAULT_OPTIONS)
    with ExitStack() as stack:
        out = ctypes.c_void_p()
        check(lib.ve_surface_fit(handle.pointer, count, *columns, ctypes.byref(out)))
        assert out.value is not None
        surface = stack.enter_context(Handle(out.value, lib.ve_surface_free))
        return _read(surface.pointer)
