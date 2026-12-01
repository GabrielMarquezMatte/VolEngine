using System.Text.Json;
using VolEngine.Tests.Support;

namespace VolEngine.Tests;

public sealed class OptionTests
{
    private const double Tolerance = 1e-12;

    // Hull: S = 42, K = 40, r = 0.10, t = tau = 0.5; a call and a put.
    private static OptionContracts Hull()
    {
        return new OptionContracts
        {
            Side = [OptionSide.Call, OptionSide.Put],
            Spot = [42.0, 42.0],
            Strike = [40.0, 40.0],
            T = [0.5, 0.5],
            Tau = [0.5, 0.5],
            Rate = [0.1, 0.1],
        };
    }

    // DataPanel's null is NaN.
    internal static double Value(JsonElement item, string name)
    {
        var value = item.GetProperty(name);
        if (value.ValueKind == JsonValueKind.Null)
        {
            return double.NaN;
        }
        return value.GetDouble();
    }

    internal static double[] Column(JsonElement cases, string name)
    {
        return cases.EnumerateArray().Select(item => Value(item, name)).ToArray();
    }

    internal static OptionSide[] Sides(JsonElement cases)
    {
        return cases.EnumerateArray().Select(item => (OptionSide)item.GetProperty("side").GetInt32()).ToArray();
    }

    private static OptionContracts ContractsOf(JsonElement cases)
    {
        return new OptionContracts
        {
            Side = Sides(cases),
            Spot = Column(cases, "spot"),
            Strike = Column(cases, "strike"),
            T = Column(cases, "t"),
            Tau = Column(cases, "tau"),
            Rate = Column(cases, "rate"),
        };
    }

    internal static void AssertClose(double[] expected, double[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (var i = 0; i < expected.Length; i++)
        {
            if (double.IsNaN(expected[i]))
            {
                Assert.True(double.IsNaN(actual[i]), $"entry {i}: {actual[i]} is not NaN");
                continue;
            }
            var error = Math.Abs(actual[i] - expected[i]);
            Assert.True(error <= Tolerance * Math.Max(1.0, Math.Abs(expected[i])), $"entry {i}: {actual[i]} vs {expected[i]}");
        }
    }

    [Fact]
    public void Price_matches_Hull()
    {
        var prices = OptionPricing.Price(Hull(), [0.2, 0.2]);
        Assert.Equal(4.76, prices[0], 0.005);
        Assert.Equal(0.81, prices[1], 0.005);
    }

    [Fact]
    public void Greeks_are_unpacked()
    {
        var greeks = OptionPricing.Greeks(Hull(), [0.2, 0.2], [1.0 / 252, 1.0 / 252], [1.0 / 365, 1.0 / 365]);
        Assert.True(greeks.Delta[0] > 0.0 && greeks.Delta[1] < 0.0);
        Assert.Equal(greeks.Gamma[0], greeks.Gamma[1]);
        Assert.Equal(100.0 * greeks.Vega[0], greeks.VegaUnit[0], 1e-12);
    }

    [Fact]
    public void Implied_vol_round_trips_and_gives_reasons()
    {
        var prices = OptionPricing.Price(Hull(), [0.25, 0.35]);
        var solved = OptionPricing.ImpliedVol(Hull(), prices);
        Assert.Equal([ImpliedVolReason.Ok, ImpliedVolReason.Ok], solved.Reason);
        Assert.Equal(0.25, solved.Vol[0], 1e-10);
        var refused = OptionPricing.ImpliedVol(Hull(), [42.0, -1.0]);
        Assert.Equal([ImpliedVolReason.AboveBound, ImpliedVolReason.BelowIntrinsic], refused.Reason);
        Assert.True(double.IsNaN(refused.Vol[0]) && double.IsNaN(refused.VegaUnit[1]));
    }

    [Fact]
    public void Error_names_the_option()
    {
        var contracts = Hull() with { Spot = [42.0, 0.0] };
        var error = Assert.Throws<VolEngineException>(() => OptionPricing.Price(contracts, [0.2, 0.2]));
        Assert.Equal(Status.InvalidArgument, error.Status);
        Assert.StartsWith("option 1:", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Mismatched_lengths_throw()
    {
        var contracts = Hull() with { Rate = [0.1] };
        Assert.Throws<ArgumentException>(() => OptionPricing.Price(contracts, [0.2, 0.2]));
        Assert.Throws<ArgumentException>(() => OptionPricing.Price(Hull(), [0.2]));
    }

    [Fact]
    public void Empty_batch()
    {
        var empty = new OptionContracts { Side = [], Spot = [], Strike = [], T = [], Tau = [], Rate = [] };
        Assert.Empty(OptionPricing.Price(empty, []));
        Assert.Empty(OptionPricing.Greeks(empty, [], [], []).Delta);
        Assert.Empty(OptionPricing.ImpliedVol(empty, []).Reason);
    }

    [Fact]
    public void Price_matches_DataPanel()
    {
        var cases = ReferenceData.Fixture("datapanel_options.json").GetProperty("price");
        AssertClose(Column(cases, "price"), OptionPricing.Price(ContractsOf(cases), Column(cases, "vol")));
    }

    [Fact]
    public void Greeks_match_DataPanel()
    {
        var cases = ReferenceData.Fixture("datapanel_options.json").GetProperty("greeks");
        var greeks = OptionPricing.Greeks(ContractsOf(cases), Column(cases, "vol"), Column(cases, "dt"), Column(cases, "dtau"));
        AssertClose(Column(cases, "delta"), greeks.Delta);
        AssertClose(Column(cases, "gamma"), greeks.Gamma);
        AssertClose(Column(cases, "vega"), greeks.Vega);
        AssertClose(Column(cases, "theta"), greeks.Theta);
        AssertClose(Column(cases, "rho"), greeks.Rho);
    }

    [Fact]
    public void Implied_vol_matches_DataPanel()
    {
        var cases = ReferenceData.Fixture("datapanel_options.json").GetProperty("implied_vol");
        var premium = Column(cases, "premium");
        var expected = Column(cases, "vol");
        var contracts = ContractsOf(cases);
        var solved = OptionPricing.ImpliedVol(contracts, premium);
        var conditioned = cases.EnumerateArray().Select(item => item.GetProperty("conditioned").GetBoolean()).ToArray();
        var reasons = cases.EnumerateArray().Select(item => (ImpliedVolReason)item.GetProperty("reason").GetInt32());
        Assert.Equal(reasons, solved.Reason);
        var repriced = OptionPricing.Price(contracts, solved.Vol.Select(vol => double.IsNaN(vol) ? 0.2 : vol).ToArray());
        for (var i = 0; i < premium.Length; i++)
        {
            if (solved.Reason[i] != ImpliedVolReason.Ok)
            {
                continue;
            }
            if (conditioned[i])
            {
                AssertClose([expected[i]], [solved.Vol[i]]);
                continue;
            }
            Assert.True(Math.Abs(repriced[i] - premium[i]) <= Tolerance * premium[i], $"case {i}");
        }
    }
}
