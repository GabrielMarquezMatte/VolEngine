namespace VolEngine;

/// <summary>The side of a European option.</summary>
public enum OptionSide
{
    /// <summary>A call.</summary>
    Call,
    /// <summary>A put.</summary>
    Put,
}

/// <summary>Why a premium has no implied vol, or <see cref="Ok"/>.</summary>
public enum ImpliedVolReason
{
    /// <summary>The vol was found.</summary>
    Ok,
    /// <summary>t is zero or negative.</summary>
    Expired,
    /// <summary>The premium is under the floor D max(±(F − K), 0) less 1e-12.</summary>
    BelowIntrinsic,
    /// <summary>The premium is at or over the ceiling (S for a call, D K for a put).</summary>
    AboveBound,
    /// <summary>
    /// The time value is under 1e-9 max(S, D K), the premium is outside the premiums at the ends of the bracket, or
    /// neither Newton nor Brent closes.
    /// </summary>
    NoConvergence,
}

// The order of the greeks in ve_option_greeks's greek-major output.
internal enum Greek
{
    Delta,
    Gamma,
    Vega,
    VegaUnit,
    Theta,
    Rho,
}

/// <summary>
/// European options as columns of one length: the side, the spot S, the strike K, the vol clock t and the discount
/// clock tau in years (both the caller's convention: no calendar is assumed) and the continuous zero rate to expiry.
/// </summary>
public sealed record OptionContracts
{
    /// <summary>The side of each option.</summary>
    public required OptionSide[] Side { get; init; }

    /// <summary>The spot S, finite and positive.</summary>
    public required double[] Spot { get; init; }

    /// <summary>The strike K, finite and positive.</summary>
    public required double[] Strike { get; init; }

    /// <summary>The years on the vol clock to expiry; zero or negative is expired.</summary>
    public required double[] T { get; init; }

    /// <summary>The years on the discount clock to expiry, not negative.</summary>
    public required double[] Tau { get; init; }

    /// <summary>The continuous zero rate to expiry, a fraction per year.</summary>
    public required double[] Rate { get; init; }

    internal int[] SideCodes()
    {
        return Array.ConvertAll(Side, side => (int)side);
    }
}

/// <summary>
/// The greeks of each option with the spot S as the state variable: delta and gamma per unit of S, vega and rho per
/// percentage point, vega per unit of vol, theta over the step of the clocks.
/// </summary>
/// <param name="Delta">dV/dS.</param>
/// <param name="Gamma">d2V/dS2.</param>
/// <param name="Vega">dV/dvol per percentage point.</param>
/// <param name="VegaUnit">dV/dvol per unit of vol.</param>
/// <param name="Theta">-(dV/dt) dt - (dV/dtau) dtau.</param>
/// <param name="Rho">dV/dr per percentage point.</param>
public sealed record OptionGreeks(double[] Delta, double[] Gamma, double[] Vega, double[] VegaUnit, double[] Theta,
                                  double[] Rho);

/// <summary>The implied vols of a batch, with their vega per unit of vol; both NaN where the reason is not Ok.</summary>
/// <param name="Vol">The vol, a fraction per year.</param>
/// <param name="VegaUnit">The vega per unit of vol at it.</param>
/// <param name="Reason">Why there is no vol, or <see cref="ImpliedVolReason.Ok"/>.</param>
public sealed record ImpliedVols(double[] Vol, double[] VegaUnit, ImpliedVolReason[] Reason);
