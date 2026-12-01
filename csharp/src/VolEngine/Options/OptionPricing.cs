using VolEngine.Interop;

namespace VolEngine;

/// <summary>
/// Black-76 on two clocks: call = D [F N(d1) − K N(d2)], put = D [K N(−d2) − F N(−d1)], F = S / D, D = exp(−r tau),
/// d1 = [ln(F/K) + vol² t / 2] / (vol √t). Each method makes one native call for the whole batch; an invalid option
/// throws a <see cref="VolEngineException"/> whose message starts with its index ("option 12: ...").
/// </summary>
public static class OptionPricing
{
    /// <summary>The premiums at <paramref name="vol"/> (one per option); at t ≤ 0 the discounted payoff.</summary>
    public static unsafe double[] Price(OptionContracts contracts, double[] vol)
    {
        ArgumentNullException.ThrowIfNull(contracts);
        ArgumentNullException.ThrowIfNull(vol);
        var n = Length(contracts, vol.Length);
        Library.EnsureLoaded();
        var side = contracts.SideCodes();
        var result = new double[n];
        fixed (int* sides = side)
        fixed (double* spot = contracts.Spot, strike = contracts.Strike, t = contracts.T, tau = contracts.Tau,
               rate = contracts.Rate, vols = vol, output = result)
        {
            Calls.Check(NativeMethods.ve_option_price((nuint)n, sides, spot, strike, t, tau, rate, vols, output));
        }
        return result;
    }

    /// <summary>
    /// The greeks at <paramref name="vol"/>, theta over the step <paramref name="dt"/> of t and <paramref name="dtau"/>
    /// of tau (one per option, not negative). Needs t &gt; 0.
    /// </summary>
    public static unsafe OptionGreeks Greeks(OptionContracts contracts, double[] vol, double[] dt, double[] dtau)
    {
        ArgumentNullException.ThrowIfNull(contracts);
        ArgumentNullException.ThrowIfNull(vol);
        ArgumentNullException.ThrowIfNull(dt);
        ArgumentNullException.ThrowIfNull(dtau);
        var n = Length(contracts, vol.Length, dt.Length, dtau.Length);
        Library.EnsureLoaded();
        var side = contracts.SideCodes();
        var result = new double[6 * n];
        fixed (int* sides = side)
        fixed (double* spot = contracts.Spot, strike = contracts.Strike, t = contracts.T, tau = contracts.Tau,
               rate = contracts.Rate, vols = vol, dts = dt, dtaus = dtau, output = result)
        {
            Calls.Check(NativeMethods.ve_option_greeks((nuint)n, sides, spot, strike, t, tau, rate, vols, dts, dtaus,
                output));
        }
        double[] Column(Greek greek)
        {
            return result.AsSpan((int)greek * n, n).ToArray();
        }
        return new OptionGreeks(Column(Greek.Delta), Column(Greek.Gamma), Column(Greek.Vega), Column(Greek.VegaUnit),
            Column(Greek.Theta), Column(Greek.Rho));
    }

    /// <summary>
    /// The vol in [<paramref name="low"/>, <paramref name="high"/>] whose premium is each of
    /// <paramref name="premium"/>, or NaN and the reason it has none.
    /// </summary>
    public static unsafe ImpliedVols ImpliedVol(OptionContracts contracts, double[] premium, double low = 0.001,
                                                double high = 5.0)
    {
        ArgumentNullException.ThrowIfNull(contracts);
        ArgumentNullException.ThrowIfNull(premium);
        var n = Length(contracts, premium.Length);
        Library.EnsureLoaded();
        var side = contracts.SideCodes();
        var vol = new double[n];
        var vega = new double[n];
        var reason = new int[n];
        fixed (int* sides = side, reasons = reason)
        fixed (double* spot = contracts.Spot, strike = contracts.Strike, t = contracts.T, tau = contracts.Tau,
               rate = contracts.Rate, premiums = premium, vols = vol, vegas = vega)
        {
            Calls.Check(NativeMethods.ve_option_implied_vol((nuint)n, sides, spot, strike, t, tau, rate, premiums, low,
                high, vols, vegas, reasons));
        }
        return new ImpliedVols(vol, vega, Array.ConvertAll(reason, code => (ImpliedVolReason)code));
    }

    // The number of options, checked against every column and against the per-option arrays of the call.
    private static int Length(OptionContracts contracts, params int[] others)
    {
        if (contracts.Side is null || contracts.Spot is null || contracts.Strike is null || contracts.T is null
            || contracts.Tau is null || contracts.Rate is null)
        {
            throw new ArgumentException("every column must be set", nameof(contracts));
        }
        int[] lengths = [contracts.Spot.Length, contracts.Strike.Length, contracts.T.Length, contracts.Tau.Length,
                         contracts.Rate.Length, .. others];
        if (lengths.Any(length => length != contracts.Side.Length))
        {
            throw new ArgumentException("every column needs one value per option", nameof(contracts));
        }
        return contracts.Side.Length;
    }
}
