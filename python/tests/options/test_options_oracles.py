"""Parity with DataPanel's C# option pricing and surface (fixtures/datapanel_options.json), as in
tests/unit/options/parity_test.cpp."""

import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

import volengine as ve
from volengine.options import Contracts, KernelInputs, Quotes

REFERENCE = Path(__file__).resolve().parents[3] / "tests" / "reference"
FIXTURE = json.loads((REFERENCE / "fixtures" / "datapanel_options.json").read_text(encoding="utf-8"))
TOLERANCE = 1e-12


def column(cases: list[dict[str, Any]], key: str) -> NDArray[np.float64]:
    # numpy reads a None as NaN in a float64 array: DataPanel's null.
    return np.array([case[key] for case in cases], dtype=np.float64)


def contracts(cases: list[dict[str, Any]]) -> Contracts:
    return Contracts(
        side=[case["side"] for case in cases],
        spot=column(cases, "spot"),
        strike=column(cases, "strike"),
        t=column(cases, "t"),
        tau=column(cases, "tau"),
        rate=column(cases, "rate"),
    )


def assert_close(actual: NDArray[np.float64], expected: NDArray[np.float64]) -> None:
    """|a - b| <= 1e-12 max(1, |b|), NaN where DataPanel has null."""
    assert np.array_equal(np.isnan(actual), np.isnan(expected))
    finite = ~np.isnan(expected)
    error = np.abs(actual[finite] - expected[finite])
    assert (error <= TOLERANCE * np.maximum(1.0, np.abs(expected[finite]))).all()


def test_price() -> None:
    cases = FIXTURE["price"]
    assert_close(ve.options.price(contracts(cases), column(cases, "vol")), column(cases, "price"))


def test_greeks() -> None:
    cases = FIXTURE["greeks"]
    greeks = ve.options.greeks(
        contracts(cases), column(cases, "vol"), dt=column(cases, "dt"), dtau=column(cases, "dtau")
    )
    for name in ("delta", "gamma", "vega", "theta", "rho"):
        assert_close(getattr(greeks, name), column(cases, name))


def test_implied_vol() -> None:
    cases = FIXTURE["implied_vol"]
    premium = column(cases, "premium")
    solved = ve.options.implied_vol(contracts(cases), premium)
    assert solved.reason.tolist() == [case["reason"] for case in cases]
    conditioned = np.array([case["conditioned"] for case in cases])
    assert_close(solved.vol[conditioned], column(cases, "vol")[conditioned])
    loose = (solved.reason == 0) & ~conditioned
    repriced = ve.options.price(
        Contracts(
            side=[case["side"] for case, keep in zip(cases, loose, strict=True) if keep],
            spot=column(cases, "spot")[loose],
            strike=column(cases, "strike")[loose],
            t=column(cases, "t")[loose],
            tau=column(cases, "tau")[loose],
            rate=column(cases, "rate")[loose],
        ),
        solved.vol[loose],
    )
    assert (np.abs(repriced - premium[loose]) <= TOLERANCE * premium[loose]).all()


def test_admission() -> None:
    cases = FIXTURE["admission"]
    quotes = Quotes(
        side=[case["side"] for case in cases],
        **{key: column(cases, key) for key in ("strike", "forward", "t", "days", "mid", "spread", "vol", "vega")},
    )
    admitted, call_delta = ve.options.admit(quotes)
    expected = column(cases, "call_delta")
    assert admitted.tolist() == (~np.isnan(expected)).tolist()
    assert_close(call_delta, expected)


def test_surface() -> None:
    surface = FIXTURE["surface"]
    for session in range(surface["sessions"]):
        inputs = [case for case in surface["inputs"] if case["session"] == session]
        fitted = ve.options.fit_surface(
            KernelInputs(
                days=column(inputs, "days"),
                call_delta=column(inputs, "call_delta"),
                vol=column(inputs, "vol"),
                vega=column(inputs, "vega"),
                expiry=np.array([case["expiry"] for case in inputs], dtype=np.int64),
            )
        )
        points = [case for case in surface["points"] if case["session"] == session]
        rows = [case["tenor"] for case in points]
        columns = [case["delta"] for case in points]
        assert_close(fitted.vol[rows, columns], column(points, "vol"))
        assert_close(fitted.coverage[rows, columns], column(points, "coverage"))
        assert fitted.option_counts[rows, columns].tolist() == [case["options"] for case in points]
        assert fitted.expiry_counts[rows, columns].tolist() == [case["expiries"] for case in points]
        tenors = [case for case in surface["tenors"] if case["session"] == session]
        for name in ("atm", "rr25", "bf25"):
            assert_close(getattr(fitted, name)[[case["tenor"] for case in tenors]], column(tenors, name))
