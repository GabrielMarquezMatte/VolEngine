using System.Runtime.InteropServices;

namespace VolEngine.Interop;

internal static unsafe partial class NativeMethods
{
    [LibraryImport(LibraryName)]
    internal static partial int ve_option_price(nuint n, int* side, double* spot, double* strike, double* t, double* tau,
                                                double* rate, double* vol, double* @out);

    [LibraryImport(LibraryName)]
    internal static partial int ve_option_greeks(nuint n, int* side, double* spot, double* strike, double* t, double* tau,
                                                 double* rate, double* vol, double* dt, double* dtau, double* @out);

    [LibraryImport(LibraryName)]
    internal static partial int ve_option_implied_vol(nuint n, int* side, double* spot, double* strike, double* t,
                                                      double* tau, double* rate, double* premium, double low, double high,
                                                      double* vol, double* vega_unit, int* reason);

    [LibraryImport(LibraryName)]
    internal static partial int ve_surface_options_create(out SurfaceOptionsHandle options);

    [LibraryImport(LibraryName)]
    internal static partial int ve_surface_options_set_admission(SurfaceOptionsHandle o, double min_premium,
                                                                 double max_relative_spread, double min_days);

    [LibraryImport(LibraryName)]
    internal static partial int ve_surface_options_set_vol_bracket(SurfaceOptionsHandle o, double low, double high);

    [LibraryImport(LibraryName)]
    internal static partial int ve_surface_options_set_grid(SurfaceOptionsHandle o, double* tenor_days, nuint tenors,
                                                            double* deltas, nuint delta_count);

    [LibraryImport(LibraryName)]
    internal static partial int ve_surface_options_set_kernel(SurfaceOptionsHandle o, double tenor_bandwidth,
                                                              double delta_bandwidth, double min_coverage);

    [LibraryImport(LibraryName)] internal static partial void ve_surface_options_free(nint o);

    [LibraryImport(LibraryName)]
    internal static partial int ve_surface_admit(SurfaceOptionsHandle options, nuint n, int* side, double* strike,
                                                 double* forward, double* t, double* days, double* mid, double* spread,
                                                 double* vol, double* vega, int* admitted, double* call_delta);

    [LibraryImport(LibraryName)]
    internal static partial int ve_surface_fit(SurfaceOptionsHandle options, nuint n, double* days, double* call_delta,
                                               double* vol, double* vega, long* expiry, out SurfaceHandle surface);

    [LibraryImport(LibraryName)]
    internal static partial int ve_surface_vol(SurfaceHandle s, out double* data, out nuint len);

    [LibraryImport(LibraryName)]
    internal static partial int ve_surface_coverage(SurfaceHandle s, out double* data, out nuint len);

    [LibraryImport(LibraryName)]
    internal static partial int ve_surface_option_counts(SurfaceHandle s, out nuint* data, out nuint len);

    [LibraryImport(LibraryName)]
    internal static partial int ve_surface_expiry_counts(SurfaceHandle s, out nuint* data, out nuint len);

    [LibraryImport(LibraryName)]
    internal static partial int ve_surface_atm(SurfaceHandle s, out double* data, out nuint len);

    [LibraryImport(LibraryName)]
    internal static partial int ve_surface_rr25(SurfaceHandle s, out double* data, out nuint len);

    [LibraryImport(LibraryName)]
    internal static partial int ve_surface_bf25(SurfaceHandle s, out double* data, out nuint len);

    [LibraryImport(LibraryName)]
    internal static partial int ve_surface_tenor_days(SurfaceHandle s, out double* data, out nuint len);

    [LibraryImport(LibraryName)]
    internal static partial int ve_surface_deltas(SurfaceHandle s, out double* data, out nuint len);

    [LibraryImport(LibraryName)] internal static partial void ve_surface_free(nint s);
}
