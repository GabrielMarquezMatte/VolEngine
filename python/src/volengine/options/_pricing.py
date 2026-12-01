"""Black-76 prices, greeks and implied vols over a batch of contracts."""

from dataclasses import dataclass
from enum import IntEnum
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._native import check, lib
from ._columns import broadcast, fit_to, pointer


class Side(IntEnum):
    CALL = 0
    PUT = 1


class IvReason(IntEnum):
    OK = 0
    EXPIRED = 1
    BELOW_INTRINSIC = 2
    ABOVE_BOUND = 3
    NO_CONVERGENCE = 4


@dataclass(frozen=True)
class Contracts:
    """European options as columns (scalars repeat): side (Side or 0/1), spot S, strike K, t the vol clock and tau the
    discount clock in years (both the caller's convention), rate the continuous zero rate to expiry. Built, every
    field holds a contiguous 1-D array of one length (int32 side, float64 otherwise)."""

    side: ArrayLike
    spot: ArrayLike
    strike: ArrayLike
    t: ArrayLike
    tau: ArrayLike
    rate: ArrayLike

    def __post_init__(self) -> None:
        columns = broadcast(
            {"side": self.side, "spot": self.spot, "strike": self.strike, "t": self.t, "tau": self.tau,
             "rate": self.rate}
        )
        for name, array in columns.items():
            object.__setattr__(self, name, array)

    @property
    def count(self) -> int:
        return int(np.asarray(self.side).shape[0])

    def pointers(self) -> list[int]:
        return [pointer(np.asarray(getattr(self, name))) for name in ("side", "spot", "strike", "t", "tau", "rate")]


class Greeks(NamedTuple):
    """Delta and gamma per unit of S; vega and rho per percentage point, vega_unit per unit of vol; theta over the
    step (dt, dtau)."""

    delta: NDArray[np.float64]
    gamma: NDArray[np.float64]
    vega: NDArray[np.float64]
    vega_unit: NDArray[np.float64]
    theta: NDArray[np.float64]
    rho: NDArray[np.float64]


class ImpliedVols(NamedTuple):
    """vol and vega_unit are NaN where reason (an IvReason code) is not OK."""

    vol: NDArray[np.float64]
    vega_unit: NDArray[np.float64]
    reason: NDArray[np.int32]


def price(contracts: Contracts, vol: ArrayLike) -> NDArray[np.float64]:
    """The Black-76 premiums at vol (scalar or one per contract); at t <= 0 the discounted payoff."""
    count = contracts.count
    vols = fit_to(vol, count)
    out = np.empty(count, dtype=np.float64)
    check(lib.ve_option_price(count, *contracts.pointers(), pointer(vols), pointer(out)))
    return out


def greeks(contracts: Contracts, vol: ArrayLike, *, dt: ArrayLike, dtau: ArrayLike) -> Greeks:
    """The greeks with S as the state variable; theta = -(dV/dt) dt - (dV/dtau) dtau, with the step of each clock
    (scalar or one per contract). Needs t > 0."""
    count = contracts.count
    steps = [fit_to(value, count) for value in (vol, dt, dtau)]
    out = np.empty(6 * count, dtype=np.float64)
    check(lib.ve_option_greeks(count, *contracts.pointers(), *(pointer(s) for s in steps), pointer(out)))
    return Greeks(*out.reshape(6, count))


def implied_vol(contracts: Contracts, premium: ArrayLike, *, low: float = 0.001, high: float = 5.0) -> ImpliedVols:
    """The vol in [low, high] whose premium is `premium`, with its vega_unit, or NaN and the reason it has none."""
    count = contracts.count
    premiums = fit_to(premium, count)
    vol = np.empty(count, dtype=np.float64)
    vega = np.empty(count, dtype=np.float64)
    reason = np.empty(count, dtype=np.int32)
    arrays: list[Any] = [pointer(vol), pointer(vega), pointer(reason)]
    check(lib.ve_option_implied_vol(count, *contracts.pointers(), pointer(premiums), low, high, *arrays))
    return ImpliedVols(vol, vega, reason)
