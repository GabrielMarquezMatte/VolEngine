"""European options on Black-76 with two clocks (t for the vol, tau for the discount, both in years and both the
caller's convention) and the volatility surface of one session (the IvyDB Gaussian kernel). Each function takes a batch
as columns and makes one native call; the calls are pure and release the GIL, so batches can run in threads."""

from ._pricing import Contracts, Greeks, ImpliedVols, IvReason, Side, greeks, implied_vol, price
from ._surface import KernelInputs, Quotes, Surface, SurfaceOptions, admit, fit_surface

__all__ = [
    "Contracts",
    "Greeks",
    "ImpliedVols",
    "IvReason",
    "KernelInputs",
    "Quotes",
    "Side",
    "Surface",
    "SurfaceOptions",
    "admit",
    "fit_surface",
    "greeks",
    "implied_vol",
    "price",
]
