using VolEngine.Tests.Support;

namespace VolEngine.Tests;

// The code blocks of docs/guide/csharp.md, copied verbatim between the BEGIN and END lines, so the guide compiles and
// runs. A change to the guide's code goes here too.
public sealed class GuideSnippetsTests
{
    [Fact]
    public void Fit_forecast_simulate()
    {
        // BEGIN guide: Fit, forecast, simulate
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
        // END guide
        Assert.Equal(10, forecast.Sigma.Length);
    }

    [Fact]
    public void Many_series_and_specs()
    {
        using var context = new Context();
        var columns = ReferenceData.Columns("dcc3.csv");
        var panel = new double[columns[0].Length, columns.Length];
        for (var t = 0; t < columns[0].Length; t++)
        {
            for (var j = 0; j < columns.Length; j++)
            {
                panel[t, j] = columns[j][t];
            }
        }
        // BEGIN guide: Many series and specs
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
        // END guide
        Assert.Equal((3, 3), (grid.SpecCount, grid.SeriesCount));
    }

    [Fact]
    public void Cumulative_simulation()
    {
        using var context = new Context();
        using var fit = context.Fit(new Spec(), ReferenceData.Series("sgarch11_norm.csv", "t1500"));
        // BEGIN guide: Cumulative simulation
        // `fit` as in "Fit, forecast, simulate". The paths keep only their sum at 1, 5 and 10 steps.
        var options = new SimulationOptions(Horizon: 10, Paths: 10_000, Seed: 1) { Checkpoints = [1, 5, 10] };
        Simulation sums = context.Simulate(fit, options);
        for (var k = 0; k < sums.Checkpoints.Count; k++)
        {
            double[] sorted = sums.Cumulative!.Select(path => path[k]).Order().ToArray();
            Console.WriteLine($"1% VaR at {sums.Checkpoints[k]} steps: {-sorted[sorted.Length / 100]:F4}");
        }
        // END guide
        Assert.Equal(3, sums.Checkpoints.Count);
    }

    [Fact]
    public void Cumulative_forecast()
    {
        using var context = new Context();
        using var fit = context.Fit(new Spec(), ReferenceData.Series("sgarch11_norm.csv", "t1500"));
        // BEGIN guide: Cumulative forecast
        // `fit` as in "Fit, forecast, simulate": the mean and the standard deviation of the 1..10 step return.
        Forecast ahead = fit.Forecast(10);
        Console.WriteLine($"10-step return: mean {ahead.CumulativeMean[^1]:F5}, sigma {ahead.CumulativeSigma[^1]:F5}");
        // END guide
        Assert.Equal(10, ahead.CumulativeSigma.Length);
    }

    [Fact]
    public void Covariance_estimators()
    {
        var columns = ReferenceData.Columns("copula3.csv");
        var returns = new double[columns[0].Length, columns.Length];
        for (var row = 0; row < columns[0].Length; row++)
        {
            for (var column = 0; column < columns.Length; column++)
            {
                returns[row, column] = columns[column][row];
            }
        }
        // BEGIN guide: Covariance estimators
        // `returns` is a T x N double[,]: dates in rows, series in columns.
        LedoitWolfResult shrunk = Covariances.LedoitWolf(returns);
        Console.WriteLine($"intensity {shrunk.Shrinkage:F3}, first variance {shrunk.Covariance[0][0]:E3}");
        // END guide
        Assert.InRange(shrunk.Shrinkage, 0.0, 1.0);
    }

    [Fact]
    public void Risk_measures()
    {
        var columns = ReferenceData.Columns("copula3.csv");
        var returns = new double[columns[0].Length, columns.Length];
        for (var row = 0; row < columns[0].Length; row++)
        {
            for (var column = 0; column < columns.Length; column++)
            {
                returns[row, column] = 0.01 * columns[column][row];
            }
        }
        // BEGIN guide: Risk measures
        // `returns` as above, log returns; equal weights, the 1% tail.
        double[] weights = Enumerable.Repeat(1.0 / returns.GetLength(1), returns.GetLength(1)).ToArray();
        RiskMeasure historical = Risk.Empirical(returns, weights, ReturnKind.Log, 0.99);
        RiskMeasure studentT = Risk.Parametric(new ShockDistribution(Distribution.Std, Shape: 6.0), 0.0, 0.012, 0.99);
        Console.WriteLine($"historical VaR {historical.Var:F4} ES {historical.Es:F4}, Student t VaR {studentT.Var:F4}");
        // END guide
        Assert.True(historical.Es > historical.Var);
        Assert.True(studentT.Es > studentT.Var);
    }

    [Fact]
    public void Options_and_volatility_surface()
    {
        // BEGIN guide: Options and volatility surface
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
        // END guide
        Assert.InRange(grid.Atm[0], 0.29, 0.31);
    }

    [Fact]
    public void Diagnostics()
    {
        using var context = new Context();
        using var fit = context.Fit(new Spec(), ReferenceData.Series("sgarch11_norm.csv", "t1500"));
        // BEGIN guide: Diagnostics
        DiagnosticResult ljungBox = fit.LjungBox(lag: 5, squared: true);
        DiagnosticResult archLm = fit.ArchLm(lag: 5, fitdf: 2);
        SignBiasResult signBias = fit.SignBias();
        NyblomResult nyblom = fit.Nyblom();
        Console.WriteLine($"Ljung-Box p {ljungBox.PValue:F3}, ARCH-LM p {archLm.PValue:F3}, sign bias p {signBias.Joint.PValue:F3}");
        Console.WriteLine($"Nyblom joint {nyblom.Joint:F3}, 5% critical value {nyblom.JointCritical?.FivePercent:F3}");
        // END guide
        Assert.InRange(ljungBox.PValue, 0, 1);
    }

    [Fact]
    public void Dcc()
    {
        using var univariate = Univariate.Dcc3();
        var context = univariate.Context;
        var fits = univariate.Fits;
        // BEGIN guide: DCC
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
        // END guide
        Assert.Equal(1500, correlation.Length);
        Assert.Equal(100, paths.Paths);
    }

    [Fact]
    public void Cancellation()
    {
        using var context = new Context();
        var data = Panel.FromSeries(ReferenceData.Columns("dcc3.csv"));
        Spec[] specs = [new Spec(), new Spec { Model = Model.GjrGarch }];
        // BEGIN guide: Cancellation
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
        // END guide
        Assert.False(deadline.IsCancellationRequested);
    }
}
