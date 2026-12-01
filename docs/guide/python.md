# Python quick guide

`pip install volengine` (Python 3.11 or newer, no compiler). Every block below runs as written, one after another.

## Fit a model

One `Context` owns the thread pool; a `Spec` says which model. Every convention is an explicit option (see
[validation.md](validation.md)).

```python
import numpy as np
import volengine as ve

ctx = ve.Context()

# Data to fit: a GARCH(1,1) with Student-t shocks, simulated by the library itself.
truth = ve.Spec(dist="std", fixed={"mu": 0.0003, "omega": 2e-6, "alpha1": 0.08, "beta1": 0.9, "shape": 8.0})
returns = ctx.simulate(truth, horizon=3000, paths=1, seed=1).returns[0]

fit = ctx.fit(ve.Spec(model="gjrgarch", dist="std"), returns)
print(fit.status)                       # "converged"; a fit that does not converge is a status, not an exception
print(fit.coef("robust"))               # names, estimate, std_error, t_value, p_value
print(fit.loglik, fit.aic(), fit.bic(per_obs=False))
print(fit.sigma[:3], fit.std_residuals[:3])   # read-only views of the native results
```

A `(T, N)` array fits one series per column, and a list of specs fits the whole grid in one call on the thread pool;
the numbers do not depend on the thread count:

```python
panel = ctx.simulate(truth, horizon=3000, paths=3, seed=2).returns.T   # (T, N): one column per series
specs = [ve.Spec(model=model, dist=dist) for model in ("sgarch", "egarch") for dist in ("norm", "std")]
grid = ctx.fit(specs, panel)            # one row per spec, one column per series
print(grid.shape)
best = min(grid[:, 0], key=lambda candidate: candidate.bic())   # the best model for the first series
print(best.names)
```

## Diagnostics

```python
print(fit.ljung_box(10, squared=True))  # weighted Ljung-Box of the squared standardized residuals
print(fit.arch_lm(5, fitdf=2))
print(fit.nyblom())                      # individual and joint statistics with critical values
print(fit.sign_bias(), fit.gof(20))
```

## Forecast and simulation

```python
forecast = fit.forecast(10)             # sigma and mean for the next 10 steps
print(forecast.sigma)
sims = ctx.simulate(fit, horizon=60, paths=2000, seed=7)   # the same seed gives the same paths on any thread count
print(np.percentile(sims.returns.sum(axis=1), [5, 50, 95]))
```

The forecast follows `rugarch`, so it is not the mean of the simulated paths for a gjrGARCH with a skewed distribution
(P(z < 0) stands in for E[1{z < 0} z²]) and for a csGARCH from h = 2 (the closed form leaves out the last shock); see
[validation](validation.md).

## Cumulative forecast

For the return over the next h days, `cumulative_mean` and `cumulative_sigma` give the mean and standard deviation of
R_h = r_{T+1} + ... + r_{T+h} for every h = 1..horizon (a DCC forecast has `cumulative_mean` and `cumulative_covariance`,
of shape (horizon, N) and (horizon, N, N), the covariance exactly symmetric). The mean is the left-to-right sum of
`mean`. The variance is sum_k a(h - k)^2 sigma[k]^2, with a(n) = psi_0 + ... + psi_n the sums of the MA(inf) weights
of the ARMA/ARFIMA mean (psi_j = theta_j + sum_i phi_i psi_(j-i), convolved with the coefficients of (1 - L)^(-d) for
an ARFIMA); without one a(n) = 1 and it is the plain sum of sigma^2. A DCC covariance is sum_k a_i(h - k) a_j(h - k)
H[k] with the weights of each series.

```python
ar = ctx.fit(ve.Spec(arma=(1, 0)), returns).forecast(10)
print(ar.cumulative_mean)
print(ar.cumulative_sigma)              # above sqrt(cumsum(sigma^2)) for h > 1 when phi > 0
```

The approximations: sigma[k] is the sigma the forecast returns, so models whose sigma is not the root of E[sigma^2]
(eGARCH, apARCH, fGARCH with a free power) carry that approximation; with GARCH-in-mean the randomness of the future
sigma inside the mean is ignored, as the forecast mean does; and in a DCC H[k] for k >= 2 is the forecast of H.

## Cumulative simulation

For a risk number over several horizons, `checkpoints=` keeps only the sum of the returns up to each checkpoint instead
of every step, so memory is paths x checkpoints and not paths x horizon. The last checkpoint must be the horizon.

```python
risk = ctx.simulate(fit, horizon=10, paths=2000, seed=7, checkpoints=[1, 5, 10])
print(risk.checkpoints)                                    # (1, 5, 10)
var = -np.percentile(risk.cumulative, 1, axis=0)           # 99% VaR at 1, 5 and 10 days, from the same paths
print(var)
```

`risk.cumulative` has shape (paths, K) (paths, K, N for a `DccFit`), and each value is the left-to-right sum of the
`returns` of the full simulation with the same seed. In this mode `returns` and `sigma` raise `VolEngineError`, and a
simulation with `correlations=True` cannot have checkpoints.

The engine is scale invariant, so returns can be passed as fractions (0.01 for 1%) without multiplying by 100.

## DCC and Copula-DCC

A DCC takes univariate fits, one per series, and fits the correlation model on their standardized residuals:

```python
fits = ctx.fit(ve.Spec(dist="std"), panel)
dcc = ctx.fit_dcc(ve.DccSpec("dcc", dist="mvt"), fits)
print(dcc.coef("robust"))               # the DCC parameters: dcca1, dccb1, mshape
print(dcc.bic(), dcc.R.shape)           # R: (T, 3, 3), a read-only view
print(dcc.forecast(5).H[-1])            # the covariance matrix 5 steps ahead
paths = ctx.simulate(dcc, horizon=20, paths=100, seed=3, correlations=True)
print(paths.returns.shape)              # (100, 20, 3)
```

For a model grid chosen by a criterion, skip the standard errors and add them to the winner:

```python
specs = [ve.DccSpec(model, dist="mvnorm") for model in ("dcc", "adcc")]
candidates = ctx.fit_dcc(specs, fits, standard_errors=False)
winner = min(candidates, key=lambda candidate: candidate.bic())
print(winner.estimate)                  # without standard errors `coef()` raises: call `standard_errors`
print(ctx.standard_errors(winner, fits).coef("robust"))  # on ctx's threads
copula = ctx.fit_dcc(ve.DccSpec("dcc", dist="mvt", copula="parametric"), fits)
print(copula.status)
```

The `mvlaplace` density is singular where every standardized residual of a date is exactly 0 (a common holiday with `mu`
fixed at 0): the log-likelihood is then not finite and the fit ends `failed`, with no message besides the status.
Drop such dates before the univariate fits.

## Covariance estimators

`ve.cov` holds the estimators that need no model, over a (T, N) array with the series in columns: `sample` is
`numpy.cov(returns, rowvar=False)` and `ledoit_wolf` is `sklearn.covariance.ledoit_wolf(returns)`, the shrinkage of
Z'Z / T towards mu * I (mu the mean variance), with its intensity in [0, 1]. Both remove each series' mean, return an
exactly symmetric (N, N) array and raise `VolEngineError` for fewer than 2 rows or a value that is not finite.

```python
rng = np.random.default_rng(4)
returns = 0.01 * rng.standard_normal((60, 40))   # 40 series, 60 dates: the sample covariance is singular
shrunk, intensity = ve.cov.ledoit_wolf(returns)
print(np.linalg.eigvalsh(ve.cov.sample(returns))[0], np.linalg.eigvalsh(shrunk)[0], intensity)
```

## Risk measures

`ve.risk` gives the VaR and ES at a confidence in (0, 1) (0.99 is the 1% tail), both positive as losses, in units of
the return. `empirical(returns, weights, kind="log", confidence=...)` takes a (T, N) array with dates or simulated paths
in rows: each row becomes the portfolio's simple return sum_j w_j (exp(r_j) - 1) (`kind="simple"` takes simple
returns), the VaR is minus its `numpy.quantile` at 1 - confidence and the ES minus the mean of the returns at or below
it; the weights are not normalized. `parametric(mean, sigma, confidence=..., dist=..., skew=..., shape=...,
ghlambda=...)` takes the return mean + sigma * z with z any of the eight standardized densities, so the VaR can use the
distribution a fit estimated; the ES has a closed form for norm, std and jsu and is a quadrature for the others.

```python
# One day ahead from the gjrGARCH-std fit: its own Student-t, at the forecast's mean and sigma.
shape = dict(zip(fit.names, fit.estimate))["shape"]
print(ve.risk.parametric(forecast.mean[0], forecast.sigma[0], confidence=0.99, dist="std", shape=shape))
# Ten days ahead from DCC paths: the cumulative log returns at the last checkpoint, read in place.
paths = ctx.simulate(dcc, horizon=10, paths=2000, seed=5, checkpoints=[1, 10])
print(ve.risk.empirical(paths.cumulative[:, 1, :], [0.5, 0.3, 0.2], confidence=0.99))
```

## Options and volatility surface

`ve.options` prices European options on Black-76 with two clocks: `t` runs the vol and `tau` the discount, both in
years and both your convention (the library assumes no calendar; below, sessions / 252 and calendar days / 365.25).
`Contracts(side, spot, strike, t, tau, rate)` holds a batch as columns, scalars repeating; `price`, `greeks` and
`implied_vol` each make one native call for the whole batch. Theta is quoted over the step you pass, `dt` of `t` and
`dtau` of `tau`. `implied_vol` returns the vol, its vega per unit of vol and an `IvReason` per premium (`OK`, or why
there is no vol: `EXPIRED`, `BELOW_INTRINSIC`, `ABOVE_BOUND`, `NO_CONVERGENCE`), never a meaningless number. An invalid
input raises `VolEngineError` naming the first bad option ("option 12: ...").

```python
from volengine.options import Contracts, KernelInputs, Quotes, Side

spot, rate = 30.0, 0.1375
days = np.repeat([30.0, 60.0, 120.0], 9)                      # calendar days to three expiries
t, tau = np.round(days * 252 / 365.25) / 252, days / 365.25    # your clocks: sessions / 252, days / 365.25
forward = spot * np.exp(rate * tau)
strike = forward * np.tile(np.linspace(0.8, 1.2, 9), 3)
side = np.where(strike >= forward, Side.CALL, Side.PUT)        # out of the money against the forward
chain = Contracts(side=side, spot=spot, strike=strike, t=t, tau=tau, rate=rate)
mid = np.round(ve.options.price(chain, 0.3 + 0.2 * np.log(strike / forward) ** 2), 2)   # quotes in cents
greeks = ve.options.greeks(chain, 0.3, dt=1 / 252, dtau=1 / 365.25)
solved = ve.options.implied_vol(chain, mid)
print(solved.reason[:3], greeks.theta[:3])
```

The surface of a session takes three calls: invert the mids, admit the quotes, fit the kernel (OptionMetrics IvyDB,
on ln(calendar days) by the call delta on the forward). `admit` keeps the quotes with a mid of at least 0.01, a spread
(ask - bid) of at most half the mid, 7 days or more, a vol in [0.001, 5], a positive vega, and out of the money against
the forward; it returns the mask and each quote's call delta. `fit_surface` returns the grid (8 tenors by 17 deltas
by default, NaN where coverage is short) with the atm, rr25 and bf25 of each tenor. `SurfaceOptions` changes the limits,
the grid and the bandwidths (variances). Form the mid and the spread from the quoted decimals or ticks: an `ask - bid`
in floating point can land just over the limit where the decimal one is on it.

```python
spread = np.full(mid.size, 0.02)
quotes = Quotes(side=side, strike=strike, forward=forward, t=t, days=days, mid=mid, spread=spread,
                vol=solved.vol, vega=solved.vega_unit)
admitted, call_delta = ve.options.admit(quotes)
surface = ve.options.fit_surface(KernelInputs(days=days[admitted], call_delta=call_delta[admitted],
                                              vol=solved.vol[admitted], vega=solved.vega_unit[admitted],
                                              expiry=days[admitted].astype(np.int64)))
print(surface.tenor_days[:2], surface.atm[:2])
```

The calls are pure and release the GIL, so many sessions fit in parallel threads:

```python
from concurrent.futures import ThreadPoolExecutor

sessions = [KernelInputs(days=days[admitted], call_delta=call_delta[admitted], vol=solved.vol[admitted] * scale,
                         vega=solved.vega_unit[admitted], expiry=days[admitted].astype(np.int64))
            for scale in (0.9, 1.0, 1.1)]
with ThreadPoolExecutor() as pool:
    atm = [s.atm[0] for s in pool.map(ve.options.fit_surface, sessions)]
print(atm)
```

## Cancellation

`fit`, `fit_dcc`, `standard_errors` and `simulate` take a keyword-only `cancel=`, a `Cancel`. Its `cancel()` can be
called from any thread, also while the call runs, and the call raises `Cancelled` (a `VolEngineError` with status 6)
within one optimizer iteration, one block of the standard errors or one step of a simulated path; no result is
returned. On a `Context` that other calls keep busy, a cancelled call waits for its turn in the context's queue before
it stops, so give each caller that needs a deadline its own `Context`. The call releases the GIL, so a
`threading.Timer` gives a deadline:

```python
import threading

models = [ve.Spec(model=model, dist="std") for model in ("sgarch", "egarch", "gjrgarch", "aparch")]
c = ve.Cancel()
timer = threading.Timer(0.05, c.cancel)   # the deadline, in seconds
timer.start()
try:
    ctx.fit(models * 10, np.tile(panel, (1, 20)), cancel=c)
except ve.Cancelled:
    print("stopped at the deadline")
finally:
    timer.cancel()
```

A `Cancel` stays requested: make a new one for the next call. One `Cancel` can go to several calls and a request stops
all of them. A request that arrives after the call's last check does not stop it, so the call returns its result.

The README has the long examples: ARMA means, every distribution, fixed parameters, regressors, ARFIMA and variance
targeting.
