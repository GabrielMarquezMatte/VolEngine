namespace VolEngine;

/// <summary>
/// The admission limits, the vol bracket, the grid (calendar days to expiry by call delta on the forward) and the
/// kernel of a volatility surface; the defaults are the library's.
/// </summary>
public sealed record SurfaceOptions
{
    /// <summary>The least mid a quote needs.</summary>
    public double MinPremium { get; init; } = 0.01;

    /// <summary>The largest spread (ask − bid) a quote may have, as a fraction of its mid.</summary>
    public double MaxRelativeSpread { get; init; } = 0.5;

    /// <summary>The fewest calendar days to expiry a quote needs.</summary>
    public double MinDays { get; init; } = 7.0;

    /// <summary>The lowest vol a quote may have.</summary>
    public double Low { get; init; } = 0.001;

    /// <summary>The highest vol a quote may have.</summary>
    public double High { get; init; } = 5.0;

    /// <summary>The tenors of the grid, in calendar days.</summary>
    public IReadOnlyList<double> TenorDays { get; init; } = [30.0, 60.0, 91.0, 122.0, 152.0, 182.0, 273.0, 365.0];

    /// <summary>The call deltas of the grid, in [0, 1].</summary>
    public IReadOnlyList<double> Deltas { get; init; } = [.. Enumerable.Range(2, 17).Select(step => step / 20.0)];

    /// <summary>The kernel's bandwidth on ln(days), a variance.</summary>
    public double TenorBandwidth { get; init; } = 0.1;

    /// <summary>The kernel's bandwidth on the call delta, a variance.</summary>
    public double DeltaBandwidth { get; init; } = 0.01;

    /// <summary>The least coverage (sum of the weights) a point needs to have a vol.</summary>
    public double MinCoverage { get; init; } = 0.5;
}

/// <summary>
/// One session's quotes as columns of one length. Form <see cref="Mid"/> and <see cref="Spread"/> from the quoted
/// decimals or ticks: an ask − bid computed in floating point may land just over the spread limit.
/// </summary>
public sealed record SurfaceQuotes
{
    /// <summary>The side of each quote.</summary>
    public required OptionSide[] Side { get; init; }

    /// <summary>The strike K.</summary>
    public required double[] Strike { get; init; }

    /// <summary>The forward F = S / D, finite and positive.</summary>
    public required double[] Forward { get; init; }

    /// <summary>The years on the vol clock to expiry.</summary>
    public required double[] T { get; init; }

    /// <summary>The calendar days to expiry.</summary>
    public required double[] Days { get; init; }

    /// <summary>The mid of the offers.</summary>
    public required double[] Mid { get; init; }

    /// <summary>Ask − bid; NaN without both offers.</summary>
    public required double[] Spread { get; init; }

    /// <summary>The implied vol at the mid (NaN where it has none).</summary>
    public required double[] Vol { get; init; }

    /// <summary>The vega at that vol, in any positive scale.</summary>
    public required double[] Vega { get; init; }
}

/// <summary>Whether each quote enters the surface, and its call delta N(d1) on the forward (NaN where refused).</summary>
/// <param name="Admitted">One flag per quote.</param>
/// <param name="CallDelta">The call delta at the quote's own vol.</param>
public sealed record SurfaceAdmission(bool[] Admitted, double[] CallDelta);

/// <summary>The admitted options of one session as columns of one length.</summary>
public sealed record SurfaceInputs
{
    /// <summary>The calendar days to expiry, positive.</summary>
    public required double[] Days { get; init; }

    /// <summary>The call delta on the forward, in [0, 1].</summary>
    public required double[] CallDelta { get; init; }

    /// <summary>The implied vol, positive.</summary>
    public required double[] Vol { get; init; }

    /// <summary>The vega, not negative.</summary>
    public required double[] Vega { get; init; }

    /// <summary>An id per expiry, used only to count expiries.</summary>
    public required long[] Expiry { get; init; }
}

/// <summary>
/// A surface on a grid of tenors (rows) by call deltas (columns); a point below the coverage floor or without vega is
/// NaN. Per tenor, Atm = vol(0.50), Rr25 = vol(0.25) − vol(0.75) and Bf25 = (vol(0.25) + vol(0.75)) / 2 − Atm, NaN when
/// a point they need is.
/// </summary>
/// <param name="TenorDays">The tenors, in calendar days.</param>
/// <param name="Deltas">The call deltas.</param>
/// <param name="Vol">The vol of each point.</param>
/// <param name="Coverage">The sum of the weights at each point.</param>
/// <param name="OptionCounts">The options of weight ≥ 0.01 at each point.</param>
/// <param name="ExpiryCounts">The expiries of those options.</param>
/// <param name="Atm">The at-the-money vol of each tenor.</param>
/// <param name="Rr25">The 25-delta risk reversal of each tenor.</param>
/// <param name="Bf25">The 25-delta butterfly of each tenor.</param>
public sealed record SurfaceGrid(double[] TenorDays, double[] Deltas, double[,] Vol, double[,] Coverage, int[,] OptionCounts,
                                 int[,] ExpiryCounts, double[] Atm, double[] Rr25, double[] Bf25);
