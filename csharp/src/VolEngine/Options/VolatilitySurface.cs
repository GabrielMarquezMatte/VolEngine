using VolEngine.Interop;

namespace VolEngine;

/// <summary>
/// The volatility surface of one session by a Gaussian kernel (OptionMetrics IvyDB) on ln(calendar days) and the call
/// delta on the forward; the bandwidths are variances. Each call is pure and makes one native call, so sessions can be
/// fitted in parallel (for example with <c>Parallel.For</c>).
/// </summary>
public static class VolatilitySurface
{
    /// <summary>
    /// Whether each quote enters the surface: a mid of at least the minimum premium, a spread within the limit of it,
    /// enough days, t &gt; 0, a vol in the bracket and a positive vega, out of the money against the forward (a call
    /// with K ≥ F, a put with K &lt; F). A forward that is not finite and positive throws; any other bad field only
    /// refuses its quote.
    /// </summary>
    public static unsafe SurfaceAdmission Admit(SurfaceQuotes quotes, SurfaceOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(quotes);
        var n = Count(nameof(quotes), quotes.Side?.Length, quotes.Strike?.Length, quotes.Forward?.Length, quotes.T?.Length,
            quotes.Days?.Length, quotes.Mid?.Length, quotes.Spread?.Length, quotes.Vol?.Length, quotes.Vega?.Length);
        Library.EnsureLoaded();
        var side = Array.ConvertAll(quotes.Side!, code => (int)code);
        var admitted = new int[n];
        var delta = new double[n];
        using var handle = Open(options ?? new SurfaceOptions());
        fixed (int* sides = side, flags = admitted)
        fixed (double* strike = quotes.Strike, forward = quotes.Forward, t = quotes.T, days = quotes.Days,
               mid = quotes.Mid, spread = quotes.Spread, vol = quotes.Vol, vega = quotes.Vega, deltas = delta)
        {
            Calls.Check(NativeMethods.ve_surface_admit(handle, (nuint)n, sides, strike, forward, t, days, mid, spread, vol,
                vega, flags, deltas));
        }
        return new SurfaceAdmission(Array.ConvertAll(admitted, flag => flag != 0), delta);
    }

    /// <summary>The surface of one session's admitted options.</summary>
    public static unsafe SurfaceGrid Fit(SurfaceInputs inputs, SurfaceOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(inputs);
        var n = Count(nameof(inputs), inputs.Days?.Length, inputs.CallDelta?.Length, inputs.Vol?.Length, inputs.Vega?.Length,
            inputs.Expiry?.Length);
        Library.EnsureLoaded();
        using var handle = Open(options ?? new SurfaceOptions());
        SurfaceHandle surface;
        fixed (double* days = inputs.Days, delta = inputs.CallDelta, vol = inputs.Vol, vega = inputs.Vega)
        fixed (long* expiry = inputs.Expiry)
        {
            Calls.Check(NativeMethods.ve_surface_fit(handle, (nuint)n, days, delta, vol, vega, expiry, out surface));
        }
        using (surface)
        {
            return Read(surface);
        }
    }

    private static int Count(string name, params int?[] lengths)
    {
        if (lengths.Any(length => length is null))
        {
            throw new ArgumentException("every column must be set", name);
        }
        if (lengths.Distinct().Count() > 1)
        {
            throw new ArgumentException("every column needs one value per entry", name);
        }
        return lengths[0]!.Value;
    }

    private static unsafe SurfaceOptionsHandle Open(SurfaceOptions options)
    {
        Calls.Check(NativeMethods.ve_surface_options_create(out var handle));
        var tenors = options.TenorDays.ToArray();
        var deltas = options.Deltas.ToArray();
        try
        {
            Calls.Check(NativeMethods.ve_surface_options_set_admission(handle, options.MinPremium,
                options.MaxRelativeSpread, options.MinDays));
            Calls.Check(NativeMethods.ve_surface_options_set_vol_bracket(handle, options.Low, options.High));
            fixed (double* tenor = tenors, delta = deltas)
            {
                Calls.Check(NativeMethods.ve_surface_options_set_grid(handle, tenor, (nuint)tenors.Length, delta,
                    (nuint)deltas.Length));
            }
            Calls.Check(NativeMethods.ve_surface_options_set_kernel(handle, options.TenorBandwidth,
                options.DeltaBandwidth, options.MinCoverage));
            return handle;
        }
        catch
        {
            handle.Dispose();
            throw;
        }
    }

    private static unsafe SurfaceGrid Read(SurfaceHandle surface)
    {
        var tenors = NativeReads.View(surface, NativeMethods.ve_surface_tenor_days);
        var deltas = NativeReads.View(surface, NativeMethods.ve_surface_deltas);
        T[,] Grid<T>(T[] flat)
        {
            var grid = new T[tenors.Length, deltas.Length];
            for (var row = 0; row < tenors.Length; row++)
            {
                for (var column = 0; column < deltas.Length; column++)
                {
                    grid[row, column] = flat[(row * deltas.Length) + column];
                }
            }
            return grid;
        }
        return new SurfaceGrid(tenors, deltas,
            Grid(NativeReads.View(surface, NativeMethods.ve_surface_vol)),
            Grid(NativeReads.View(surface, NativeMethods.ve_surface_coverage)),
            Grid(NativeReads.Sizes(surface, NativeMethods.ve_surface_option_counts)),
            Grid(NativeReads.Sizes(surface, NativeMethods.ve_surface_expiry_counts)),
            NativeReads.View(surface, NativeMethods.ve_surface_atm),
            NativeReads.View(surface, NativeMethods.ve_surface_rr25),
            NativeReads.View(surface, NativeMethods.ve_surface_bf25));
    }
}
