"""European options and the volatility surface: Hull's values, refused inputs, broadcasting and threads."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import volengine as ve
from numpy.typing import NDArray
from volengine.options import (
    Contracts,
    IvReason,
    KernelInputs,
    Quotes,
    Side,
    SurfaceOptions,
)


def hull() -> Contracts:
    """Hull's call and put: S = 42, K = 40, r = 0.10, t = tau = 0.5."""
    return Contracts(side=[Side.CALL, Side.PUT], spot=42.0, strike=40.0, t=0.5, tau=0.5, rate=0.1)


def test_price_matches_hull() -> None:
    prices = ve.options.price(hull(), 0.2)
    assert prices.dtype == np.float64
    assert prices[0] == pytest.approx(4.76, abs=0.005)
    assert prices[1] == pytest.approx(0.81, abs=0.005)


def test_greeks_unpack_greek_major() -> None:
    greeks = ve.options.greeks(hull(), 0.2, dt=1 / 252, dtau=1 / 365)
    assert greeks.delta[0] > 0.0 > greeks.delta[1]
    assert greeks.gamma[0] == greeks.gamma[1]
    np.testing.assert_allclose(greeks.vega_unit, 100.0 * greeks.vega, rtol=1e-12)
    assert greeks.theta.shape == (2,)


def test_implied_vol_round_trip_and_reasons() -> None:
    contracts = hull()
    premium = ve.options.price(contracts, [0.25, 0.35])
    solved = ve.options.implied_vol(contracts, premium)
    np.testing.assert_allclose(solved.vol, [0.25, 0.35], atol=1e-10)
    assert list(solved.reason) == [IvReason.OK, IvReason.OK]
    refused = ve.options.implied_vol(contracts, [42.0, -1.0])
    assert list(refused.reason) == [IvReason.ABOVE_BOUND, IvReason.BELOW_INTRINSIC]
    assert np.isnan(refused.vol).all() and np.isnan(refused.vega_unit).all()


def test_error_names_the_index() -> None:
    contracts = Contracts(side=Side.CALL, spot=[42.0, 0.0], strike=40.0, t=0.5, tau=0.5, rate=0.1)
    with pytest.raises(ve.VolEngineError, match="^option 1:"):
        ve.options.price(contracts, 0.2)


def test_price_refuses_a_result_that_overflows() -> None:
    contracts = Contracts(side=Side.CALL, spot=30.0, strike=30.0, t=1.0, tau=[1.0, 50.0], rate=[0.1, -1000.0])
    with pytest.raises(ve.VolEngineError, match="^option 1: the result is not finite"):
        ve.options.price(contracts, 0.3)


def test_mismatched_lengths_raise() -> None:
    with pytest.raises(ValueError):
        Contracts(side=Side.CALL, spot=[42.0, 43.0], strike=[40.0, 41.0, 42.0], t=0.5, tau=0.5, rate=0.1)
    with pytest.raises(ValueError):
        ve.options.price(hull(), [0.2, 0.3, 0.4])


def test_scalar_columns_broadcast() -> None:
    contracts = Contracts(side=Side.CALL, spot=30.0, strike=[25, 30, 35], t=0.5, tau=0.7, rate=0.1)
    prices = ve.options.price(contracts, 0.3)
    assert prices.shape == (3,)
    assert prices[0] > prices[1] > prices[2]


def test_empty_batch() -> None:
    empty = Contracts(side=np.empty(0, dtype=np.int32), spot=[], strike=[], t=[], tau=[], rate=[])
    assert ve.options.price(empty, []).shape == (0,)
    assert ve.options.greeks(empty, [], dt=[], dtau=[]).delta.shape == (0,)
    assert ve.options.implied_vol(empty, []).reason.shape == (0,)


def test_surface_defaults() -> None:
    surface = ve.options.fit_surface(KernelInputs(days=[], call_delta=[], vol=[], vega=[], expiry=[]))
    assert surface.vol.shape == (8, 17)
    assert np.isnan(surface.vol).all()
    assert (surface.option_counts == 0).all()
    assert surface.tenor_days.tolist() == [30, 60, 91, 122, 152, 182, 273, 365]
    np.testing.assert_array_equal(surface.deltas, np.arange(2, 19) / 20)
    assert np.isnan(surface.atm).all() and surface.atm.shape == (8,)


def test_surface_options_validate() -> None:
    with pytest.raises(ve.VolEngineError):
        ve.options.fit_surface(
            KernelInputs(days=[], call_delta=[], vol=[], vega=[], expiry=[]), SurfaceOptions(low=0.0)
        )


def test_admit_the_datapanel_rows() -> None:
    quotes = Quotes(
        side=[Side.CALL, Side.CALL, Side.PUT],
        strike=[32.0, 28.0, 28.0],
        forward=30.0,
        t=0.25,
        days=91,
        mid=1.25,
        spread=0.10,
        vol=0.30,
        vega=0.06,
    )
    admitted, call_delta = ve.options.admit(quotes)
    assert admitted.tolist() == [True, False, True]
    assert call_delta[0] == pytest.approx(0.3612, abs=1e-4)
    assert np.isnan(call_delta[1])


def session(seed: int) -> KernelInputs:
    rng = np.random.default_rng(seed)
    days = np.repeat([25.0, 60.0, 120.0, 300.0], 30)
    return KernelInputs(
        days=days,
        call_delta=rng.uniform(0.05, 0.95, days.size),
        vol=rng.uniform(0.2, 0.5, days.size),
        vega=rng.uniform(0.01, 0.1, days.size),
        expiry=days.astype(np.int64),
    )


def same(a: NDArray[np.float64], b: NDArray[np.float64]) -> bool:
    return bool(np.array_equal(a, b, equal_nan=True))


def test_threads_give_the_same_surfaces() -> None:
    sessions = [session(seed) for seed in range(4)]
    serial = [ve.options.fit_surface(inputs) for inputs in sessions]
    with ThreadPoolExecutor(4) as pool:
        parallel = list(pool.map(ve.options.fit_surface, sessions))
    for one, other in zip(serial, parallel, strict=True):
        assert same(one.vol, other.vol) and same(one.atm, other.atm)


def test_surface_options_take_lists_and_are_reused() -> None:
    options = SurfaceOptions(tenor_days=[30, 90], deltas=[0.25, 0.5, 0.75])
    inputs = session(7)
    first = ve.options.fit_surface(inputs, options)
    again = ve.options.fit_surface(inputs, SurfaceOptions(tenor_days=[30, 90], deltas=[0.25, 0.5, 0.75]))
    assert first.vol.shape == (2, 3)
    assert same(first.vol, again.vol)
    assert options == SurfaceOptions(tenor_days=(30.0, 90.0), deltas=(0.25, 0.5, 0.75))


def test_integer_columns_must_hold_integers() -> None:
    with pytest.raises(ValueError):
        Contracts(side=[0.7, 1.2], spot=30.0, strike=[30.0, 31.0], t=0.5, tau=0.5, rate=0.1)
    with pytest.raises(ValueError):
        Contracts(side=2**32 + 1, spot=30.0, strike=30.0, t=0.5, tau=0.5, rate=0.1)
    with pytest.raises(ValueError):
        KernelInputs(days=[30.0, 30.0, 60.0], call_delta=0.5, vol=0.2, vega=1.0, expiry=[1.9, 1.2, 2.0])
    accepted = KernelInputs(days=[30.0, 60.0], call_delta=0.5, vol=0.2, vega=1.0, expiry=[30.0, 60.0])
    assert np.asarray(accepted.expiry).dtype == np.int64


def test_a_length_one_column_is_not_broadcast() -> None:
    with pytest.raises(ValueError):
        Contracts(side=Side.CALL, spot=[100.0], strike=[90.0, 100.0, 110.0], t=0.5, tau=0.5, rate=0.1)
    with pytest.raises(ValueError):
        ve.options.price(hull(), [0.2])


def test_surface_arrays_are_writable() -> None:
    surface = ve.options.fit_surface(session(3))
    surface.vol[0, 0] = 0.5
    surface.atm[0] = 0.5
    assert surface.option_counts.flags.writeable
