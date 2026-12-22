# C# quick guide

The `VolEngine` package binds the C API for .NET 10. Results are immutable classes that own their native memory
(dispose them with `using`), specs and options are records compared by value, every array returned is a managed copy,
and errors are exceptions: `VolEngineException` (with the native `Status` and message) for what the library rejects,
`ArgumentException` and its subclasses for what the binding checks first, `ObjectDisposedException` for a result used
after `Dispose`. The public API is stable from 1.1.0 and follows semantic versioning.

## Install

```sh
dotnet add package VolEngine
```

The package carries the native library for Windows x64, macOS arm64 and x64, and Linux glibc and musl on x64 and
arm64; .NET finds it in `runtimes/<rid>/native/` with no setting. To use a library you built yourself, set the
environment variable `VOLENGINE_LIB` to its path before the first call: the binding loads that file instead, and
checks that its ABI version (`NativeAbi.Version`) is the one it was built for.

## Fit, forecast, simulate

```csharp
using var context = new Context();

// Data to fit: a GARCH(1,1) with Student-t shocks, simulated by the library itself.
var truth = new Spec
{
    Distribution = Distribution.Std,
    Fixed = new Dictionary<string, double>(StringComparer.Ordinal)
    {
        ["mu"] = 0.0003, ["omega"] = 2e-6, ["alpha1"] = 0.08, ["beta1"] = 0.9, ["shape"] = 8,
    },
};
double[] returns = context.Simulate(truth, new SimulationOptions(Horizon: 3000, Paths: 1, Seed: 1)).Returns[0];

using var fit = context.Fit(new Spec { Model = Model.GjrGarch, Distribution = Distribution.Std }, returns);
if (fit.Status != FitStatus.Converged)
{
    throw new InvalidOperationException("the fit did not converge");
}
CoefTable table = fit.Coef(StandardErrorKind.Robust);
Forecast forecast = fit.Forecast(10);
Console.WriteLine($"loglik {fit.Loglik:F3}, BIC {fit.Bic():F4}, sigma in 10 steps {forecast.Sigma[^1]:F5}");
Console.WriteLine($"{table.Names[1]} = {table.Estimate[1]:F6} ({table.StdError[1]:F6})");
```

The engine is scale invariant, so returns can be passed as fractions (0.01 for 1%), with no x100 needed. A fit that
does not converge is a status, not an exception. The information criteria are per observation by default, as in
rugarch (`Bic(perObs: false)` gives arch's total). `Spec` has the orders (`P`, `Q`, `Arma`), the mean (`IncludeMean`,
`Archm`, `Arfima`), `Fixed` and `Start` values, `VarianceTargeting`, and the regressor counts `Mxreg` and `Vxreg`; the
regressors themselves are T x k arrays given to `Fit`, and their horizon values to `Forecast` and `SimulationOptions`.
`Context.Simulate` also takes a spec with every parameter fixed. The forecast follows `rugarch`, so it is not the mean
of the simulated paths for a gjrGARCH with a skewed distribution (P(z < 0) stands in for E[1{z < 0} z²]) and for a
csGARCH from h = 2 (the closed form leaves out the last shock); see [validation](validation.md).

## Many series and specs

```csharp
// Three specs on every column of a T x N array, in one native batch on the context's threads.
Spec[] specs =
[
    new Spec(),
    new Spec { Model = Model.GjrGarch },
    new Spec { Model = Model.EGarch, Distribution = Distribution.Std },
];
using FitGrid grid = context.Fit(specs, Panel.FromColumns(panel), new FitOptions { StandardErrors = false });
for (var j = 0; j < grid.SeriesCount; j++)
{
    var best = Enumerable.Range(0, grid.SpecCount).MinBy(i => grid[i, j].Bic());
    Console.WriteLine($"series {j}: spec {best}, BIC {grid[best, j].Bic():F4}");
}
```

`grid[i, j]` is spec i on series j; the grid owns its fits, so dispose the grid, not them. `Panel.FromSeries` takes
series of different lengths (one range per series), `Panel.FromColumns` takes T x N x k regressors and `Panel.FromSeries` one length x k array per series.

## Cumulative forecast

```csharp
// `fit` as in "Fit, forecast, simulate": the mean and the standard deviation of the 1..10 step return.
Forecast ahead = fit.Forecast(10);
Console.WriteLine($"10-step return: mean {ahead.CumulativeMean[^1]:F5}, sigma {ahead.CumulativeSigma[^1]:F5}");
```

`Forecast.CumulativeMean` and `CumulativeSigma` (and `DccForecast.CumulativeMean`, Horizon x m, and
`CumulativeCovariance`, Horizon x m x m, exactly symmetric) describe the return R_h = r(T+1) + ... + r(T+h) for
h = 1..Horizon. The mean is the left-to-right sum of `Mean`. The variance is the sum over k of a(h - k)^2 sigma(T+k)^2
(a_i(h - k) a_j(h - k) H(T+k) in the DCC), with a(n) = psi_0 + ... + psi_n and psi the MA(inf) weights of the ARMA/ARFIMA
mean (psi_0 = 1; ARFIMA convolves them with those of (1 - L)^(-d)). Without ARMA and ARFIMA, a = 1 and it is the plain
sum of the variances. Approximations: sigma(T+k) is the `Sigma` the forecast already returns, so eGARCH, apARCH and
fGARCH with a free power inherit its approximation; with GARCH-in-mean the randomness of the future sigma in the mean
is ignored; in the DCC, H(T+k) for k >= 2 is the forecast of H.

## Covariance estimators

```csharp
// `returns` is a T x N double[,]: dates in rows, series in columns.
LedoitWolfResult shrunk = Covariances.LedoitWolf(returns);
Console.WriteLine($"intensity {shrunk.Shrinkage:F3}, first variance {shrunk.Covariance[0][0]:E3}");
```

`Covariances.Sample` is `numpy.cov(returns, rowvar=False)` and `Covariances.LedoitWolf` is
`sklearn.covariance.ledoit_wolf(returns)`, the shrinkage of Z'Z / T towards mu * I (mu the mean variance), with its
intensity in [0, 1]. Both remove each series' mean and return N rows of N, exactly symmetric; fewer than 2 rows or a
value that is not finite throws a `VolEngineException` with `Status.InvalidArgument`.

## Risk measures

```csharp
// `returns` as above, log returns; equal weights, the 1% tail.
double[] weights = Enumerable.Repeat(1.0 / returns.GetLength(1), returns.GetLength(1)).ToArray();
RiskMeasure historical = Risk.Empirical(returns, weights, ReturnKind.Log, 0.99);
RiskMeasure studentT = Risk.Parametric(new ShockDistribution(Distribution.Std, Shape: 6.0), 0.0, 0.012, 0.99);
Console.WriteLine($"historical VaR {historical.Var:F4} ES {historical.Es:F4}, Student t VaR {studentT.Var:F4}");
```

`Risk.Empirical` takes a T x N array with dates or simulated paths in rows (copy a checkpoint of
`DccSimulation.Cumulative` into one) and one weight per column, not normalized: each row becomes the portfolio's simple
return sum_j w_j (exp(r_j) - 1) (`ReturnKind.Simple` takes simple returns), the VaR is minus its `numpy.quantile` at
1 - confidence and the ES minus the mean at or below it. `Risk.Parametric` takes the return mean + sigma * z with z any
of the eight standardized densities and the fit's skew, shape and ghlambda in a `ShockDistribution`; the ES is a
closed form for the normal, the Student t and the Johnson SU and a quadrature for the others. Both are positive as losses, at a
confidence in (0, 1); anything out of range throws a `VolEngineException` with `Status.InvalidArgument`.

## Options and volatility surface

```csharp
// One session: three expiries, nine strikes each; your clocks (sessions / 252, calendar days / 365.25).
const double spot = 30.0, rate = 0.1375;
double[] days = [.. Enumerable.Repeat(30.0, 9), .. Enumerable.Repeat(60.0, 9), .. Enumerable.Repeat(120.0, 9)];
double[] t = [.. days.Select(d => Math.Round(d * 252 / 365.25) / 252)];
double[] tau = [.. days.Select(d => d / 365.25)];
double[] forward = [.. tau.Select(years => spot * Math.Exp(rate * years))];
double[] strike = [.. forward.Select((f, i) => f * (0.8 + (0.05 * (i % 9))))];
OptionSide[] side = [.. strike.Select((k, i) => k >= forward[i] ? OptionSide.Call : OptionSide.Put)];
var chain = new OptionContracts
{
    Side = side, Spot = [.. days.Select(_ => spot)], Strike = strike, T = t, Tau = tau,
    Rate = [.. days.Select(_ => rate)],
};
double[] smile = [.. strike.Select((k, i) => 0.3 + (0.2 * Math.Pow(Math.Log(k / forward[i]), 2)))];
double[] mid = [.. OptionPricing.Price(chain, smile).Select(p => Math.Round(p, 2))];
ImpliedVols solved = OptionPricing.ImpliedVol(chain, mid);
SurfaceAdmission admission = VolatilitySurface.Admit(new SurfaceQuotes
{
    Side = side, Strike = strike, Forward = forward, T = t, Days = days, Mid = mid,
    Spread = [.. mid.Select(_ => 0.02)], Vol = solved.Vol, Vega = solved.VegaUnit,
});
int[] kept = [.. Enumerable.Range(0, days.Length).Where(i => admission.Admitted[i])];
SurfaceGrid grid = VolatilitySurface.Fit(new SurfaceInputs
{
    Days = [.. kept.Select(i => days[i])], CallDelta = [.. kept.Select(i => admission.CallDelta[i])],
    Vol = [.. kept.Select(i => solved.Vol[i])], Vega = [.. kept.Select(i => solved.VegaUnit[i])],
    Expiry = [.. kept.Select(i => (long)days[i])],
});
Console.WriteLine($"30-day atm {grid.Atm[0]:F4}, rr25 {grid.Rr25[0]:F4}");
```

`OptionPricing` prices European options on Black-76 with two clocks: `T` runs the vol and `Tau` the discount, both in
years and both your convention (no calendar is assumed). `Price`, `Greeks` (theta over the step `dt` of t and `dtau` of
tau that you pass) and `ImpliedVol` take an `OptionContracts` of equal-length columns and make one native call for the
batch; `ImpliedVol` gives the vol, its vega per unit of vol and an `ImpliedVolReason` (Ok, or Expired, BelowIntrinsic,
AboveBound, NoConvergence), with NaN where there is no vol. An invalid option, or a premium or greek that
overflows, throws a `VolEngineException` whose message starts with its index.

`VolatilitySurface` builds one session's surface (the OptionMetrics IvyDB kernel on ln(calendar days) by the call delta
on the forward): `Admit` keeps the quotes with a mid of at least 0.01, a spread (ask − bid) of at most half the mid, 7
days or more, a vol in [0.001, 5], a positive vega and out of the money against the forward; `Fit` returns a
`SurfaceGrid` of 8 tenors by 17 deltas by default (NaN where coverage is short) with the atm, rr25 and bf25 of each
tenor. `SurfaceOptions` changes the limits, the grid and the bandwidths (variances). Form the mid and the spread from
the quoted decimals or ticks (a `decimal`, not an `ask - bid` in `double`, which can land just over the limit). Every
call is pure, so sessions can be fitted with `Parallel.For`.

## Diagnostics

```csharp
DiagnosticResult ljungBox = fit.LjungBox(lag: 5, squared: true);
DiagnosticResult archLm = fit.ArchLm(lag: 5, fitdf: 2);
SignBiasResult signBias = fit.SignBias();
NyblomResult nyblom = fit.Nyblom();
Console.WriteLine($"Ljung-Box p {ljungBox.PValue:F3}, ARCH-LM p {archLm.PValue:F3}, sign bias p {signBias.Joint.PValue:F3}");
Console.WriteLine($"Nyblom joint {nyblom.Joint:F3}, 5% critical value {nyblom.JointCritical?.FivePercent:F3}");
```

`Gof(groups)` is the adjusted Pearson test. The defaults rugarch's `show()` uses are in each method's documentation.

## DCC

```csharp
// `fits` holds one univariate Fit per series, all of one length (at least 100).
using DccFitBatch candidates = context.FitDcc(
    [new DccSpec(), new DccSpec { Model = DccModel.Adcc }, new DccSpec { Distribution = DccDistribution.MvT }],
    fits, standardErrors: false);
DccFit chosen = Enumerable.Range(0, candidates.Count).Select(i => candidates[i]).MinBy(candidate => candidate.Bic())!;
using DccFit withErrors = context.StandardErrors(chosen, fits);
CoefTable dccTable = withErrors.Coef();
double[][][] correlation = withErrors.Correlation();      // T x m x m
DccForecast dccForecast = withErrors.Forecast(5);        // R, H, sigma and mean for 5 steps
DccSimulation paths = context.Simulate(withErrors, new DccSimulationOptions(Horizon: 20, Paths: 100, Seed: 7));
Console.WriteLine($"{dccTable.Names[0]} = {dccTable.Estimate[0]:F4}, R12 in 5 steps {dccForecast.Correlation[^1][0][1]:F3}");
```

Fitting without standard errors and adding them to the chosen fit is the cheap way to select among many specs. The
FDCC takes `Groups`, one label per series from 1; `Copula` makes a Copula-DCC, and `DccModel.Static` with a copula a
constant correlation. A `DccFit` keeps what it needs to forecast and simulate, so the univariate fits may be disposed
after `FitDcc`; `StandardErrors` needs them. `DccSimulationOptions { Correlations = true }` keeps R and H of every path
and step, and `Mxreg`/`Vxreg` take one entry per series (null for a series without regressors).

The `MvLaplace` density is singular where every standardized residual of a date is exactly 0 (a common holiday with
`mu` fixed at 0): the log-likelihood is then not finite and the fit ends `Failed`, with no message besides the status.
Drop such dates before the univariate fits.

## Cumulative simulation

```csharp
// `fit` as in "Fit, forecast, simulate". The paths keep only their sum at 1, 5 and 10 steps.
var options = new SimulationOptions(Horizon: 10, Paths: 10_000, Seed: 1) { Checkpoints = [1, 5, 10] };
Simulation sums = context.Simulate(fit, options);
for (var k = 0; k < sums.Checkpoints.Count; k++)
{
    double[] sorted = sums.Cumulative!.Select(path => path[k]).Order().ToArray();
    Console.WriteLine($"1% VaR at {sums.Checkpoints[k]} steps: {-sorted[sorted.Length / 100]:F4}");
}
```

`Checkpoints` (also on `DccSimulationOptions`) lists the steps at which to keep the running sum of each path: strictly
increasing from 1, the last one equal to `Horizon`. `Cumulative` is then Paths x K (Paths x K x m for a DCC), and each
value is exactly the left-to-right sum of the first k steps of the full simulation with the same seed. The memory is
Paths x K whatever the horizon, so `Returns` and `Sigma` are empty arrays. The sums are in the scale of the series: for
log-returns, `Math.Exp(sum) - 1` is the simple return. A DCC simulation with checkpoints cannot keep `Correlations`.
Without `Checkpoints`, `Cumulative` is null and `Checkpoints` is empty.

## Cancellation

`Fit`, `FitDcc`, `StandardErrors` and `Simulate` take an optional `CancellationToken` as their last argument. A token
cancelled before or during the call makes it throw `OperationCanceledException` soon after (within one optimizer
iteration, one block of the standard errors or one step of a simulated path) and no result is made; a call that
finishes first returns its result. Without a token, or with one that can never be cancelled, nothing changes. On a
`Context` that other calls keep busy, a cancelled call waits for its turn in the context's queue before it stops: give
each caller that needs a deadline its own `Context`. A token that is already cancelled throws before the native call,
so it hides an argument error that only the native library would report.

```csharp
// `specs` and `data` as in "Many series and specs": stop the grid if it takes more than two seconds.
using var deadline = new CancellationTokenSource(TimeSpan.FromSeconds(2));
try
{
    using FitGrid grid = context.Fit(specs, data, cancellationToken: deadline.Token);
    Console.WriteLine($"{grid.SpecCount} specs on {grid.SeriesCount} series");
}
catch (OperationCanceledException error) when (deadline.IsCancellationRequested)
{
    throw new TimeoutException("the grid took more than two seconds", error);
}
```

One token may go to several calls at once, on any threads, and cancelling it stops all of them.

## Threads and Dispose

A `Context` is a native thread pool; `new Context(threads)` sizes it (0 means the hardware concurrency). Results do
not depend on the thread count, and the same seed gives the same paths for any number of threads. Several threads may
fit on one context at the same time; the native library promises nothing more for one context, so any other call on
a shared context (simulations of either kind, DCC fits and DCC standard errors) needs the caller's coordination. A result may be read from
several threads at once.

`Status`, `Nobs`, `Names` and `Loglik` (and `Series` of a `DccFit`) stay readable after `Dispose`; every other member
then throws `ObjectDisposedException`. Forecasts and simulations are managed copies and need no `Dispose`.

## Native AOT

The library is trimming and AOT compatible: `dotnet publish -p:PublishAot=true -r <rid>` gives an executable that
loads the package's native library from beside it, with no warning.
