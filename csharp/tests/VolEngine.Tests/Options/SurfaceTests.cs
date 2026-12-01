using System.Text.Json;
using VolEngine.Tests.Support;

namespace VolEngine.Tests;

public sealed class SurfaceTests
{
    private static readonly double[] Tenors = [30, 60, 91, 122, 152, 182, 273, 365];

    private static SurfaceInputs Empty()
    {
        return new SurfaceInputs { Days = [], CallDelta = [], Vol = [], Vega = [], Expiry = [] };
    }

    // DataPanel's SurfaceKernelTests rows: forward 30, t = 0.25, 91 days, mid 1.25, spread 0.10, vol 0.30, vega 0.06.
    private static SurfaceQuotes DataPanelRows()
    {
        return new SurfaceQuotes
        {
            Side = [OptionSide.Call, OptionSide.Call, OptionSide.Put],
            Strike = [32.0, 28.0, 28.0],
            Forward = [30.0, 30.0, 30.0],
            T = [0.25, 0.25, 0.25],
            Days = [91.0, 91.0, 91.0],
            Mid = [1.25, 1.25, 1.25],
            Spread = [0.10, 0.10, 0.10],
            Vol = [0.30, 0.30, 0.30],
            Vega = [0.06, 0.06, 0.06],
        };
    }

    [Fact]
    public void Defaults_give_a_null_grid()
    {
        var grid = VolatilitySurface.Fit(Empty());
        Assert.Equal(Tenors, grid.TenorDays);
        Assert.Equal(Enumerable.Range(2, 17).Select(step => step / 20.0), grid.Deltas);
        Assert.Equal(8, grid.Vol.GetLength(0));
        Assert.Equal(17, grid.Vol.GetLength(1));
        Assert.All(grid.Vol.Cast<double>(), vol => Assert.True(double.IsNaN(vol)));
        Assert.All(grid.OptionCounts.Cast<int>(), count => Assert.Equal(0, count));
        Assert.All(grid.Atm, atm => Assert.True(double.IsNaN(atm)));
    }

    [Fact]
    public void Bad_options_throw()
    {
        var error = Assert.Throws<VolEngineException>(() => VolatilitySurface.Fit(Empty(), new SurfaceOptions { Low = 0.0 }));
        Assert.Equal(Status.InvalidArgument, error.Status);
    }

    [Fact]
    public void Admit_the_DataPanel_rows()
    {
        var admission = VolatilitySurface.Admit(DataPanelRows());
        Assert.Equal([true, false, true], admission.Admitted);
        Assert.Equal(0.3612, admission.CallDelta[0], 1e-4);
        Assert.True(double.IsNaN(admission.CallDelta[1]));
    }

    [Fact]
    public void Mismatched_lengths_throw()
    {
        Assert.Throws<ArgumentException>(() => VolatilitySurface.Admit(DataPanelRows() with { Vega = [0.06] }));
        Assert.Throws<ArgumentException>(() => VolatilitySurface.Fit(Empty() with { Expiry = [1] }));
    }

    [Fact]
    public void Admission_matches_DataPanel()
    {
        var cases = ReferenceData.Fixture("datapanel_options.json").GetProperty("admission");
        var quotes = new SurfaceQuotes
        {
            Side = OptionTests.Sides(cases),
            Strike = OptionTests.Column(cases, "strike"),
            Forward = OptionTests.Column(cases, "forward"),
            T = OptionTests.Column(cases, "t"),
            Days = OptionTests.Column(cases, "days"),
            Mid = OptionTests.Column(cases, "mid"),
            Spread = OptionTests.Column(cases, "spread"),
            Vol = OptionTests.Column(cases, "vol"),
            Vega = OptionTests.Column(cases, "vega"),
        };
        var expected = OptionTests.Column(cases, "call_delta");
        var admission = VolatilitySurface.Admit(quotes);
        Assert.Equal(expected.Select(delta => !double.IsNaN(delta)), admission.Admitted);
        OptionTests.AssertClose(expected, admission.CallDelta);
    }

    private static SurfaceInputs SessionOf(JsonElement surface, int session)
    {
        var inputs = surface.GetProperty("inputs").EnumerateArray()
            .Where(item => item.GetProperty("session").GetInt32() == session).ToArray();
        double[] Doubles(string name)
        {
            return inputs.Select(item => item.GetProperty(name).GetDouble()).ToArray();
        }
        return new SurfaceInputs
        {
            Days = Doubles("days"),
            CallDelta = Doubles("call_delta"),
            Vol = Doubles("vol"),
            Vega = Doubles("vega"),
            Expiry = inputs.Select(item => item.GetProperty("expiry").GetInt64()).ToArray(),
        };
    }

    [Fact]
    public void Surface_matches_DataPanel()
    {
        var surface = ReferenceData.Fixture("datapanel_options.json").GetProperty("surface");
        for (var session = 0; session < surface.GetProperty("sessions").GetInt32(); session++)
        {
            var grid = VolatilitySurface.Fit(SessionOf(surface, session));
            var points = surface.GetProperty("points").EnumerateArray()
                .Where(item => item.GetProperty("session").GetInt32() == session).ToArray();
            foreach (var point in points)
            {
                var (tenor, delta) = (point.GetProperty("tenor").GetInt32(), point.GetProperty("delta").GetInt32());
                OptionTests.AssertClose([OptionTests.Value(point, "vol")], [grid.Vol[tenor, delta]]);
                OptionTests.AssertClose([point.GetProperty("coverage").GetDouble()], [grid.Coverage[tenor, delta]]);
                Assert.Equal(point.GetProperty("options").GetInt32(), grid.OptionCounts[tenor, delta]);
                Assert.Equal(point.GetProperty("expiries").GetInt32(), grid.ExpiryCounts[tenor, delta]);
            }
            var tenors = surface.GetProperty("tenors").EnumerateArray()
                .Where(item => item.GetProperty("session").GetInt32() == session).ToArray();
            var rows = JsonSerializer.SerializeToElement(tenors);
            OptionTests.AssertClose(OptionTests.Column(rows, "atm"), grid.Atm);
            OptionTests.AssertClose(OptionTests.Column(rows, "rr25"), grid.Rr25);
            OptionTests.AssertClose(OptionTests.Column(rows, "bf25"), grid.Bf25);
        }
    }

    [Fact]
    public void Parallel_sessions_match_the_serial_fits()
    {
        var surface = ReferenceData.Fixture("datapanel_options.json").GetProperty("surface");
        var sessions = Enumerable.Range(0, 6).Select(session => SessionOf(surface, session)).ToArray();
        var serial = sessions.Select(inputs => VolatilitySurface.Fit(inputs)).ToArray();
        var parallel = new SurfaceGrid[sessions.Length];
        Parallel.For(0, sessions.Length, index => parallel[index] = VolatilitySurface.Fit(sessions[index]));
        for (var index = 0; index < sessions.Length; index++)
        {
            Assert.Equal(serial[index].Vol.Cast<double>(), parallel[index].Vol.Cast<double>());
        }
    }
}
