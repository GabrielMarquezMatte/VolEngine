#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// The volatility surface of one session by a Gaussian kernel, after the OptionMetrics IvyDB standardized surface, on
// x = ln(calendar days to expiry) and y = the call delta on the forward. At a grid point (x0, y0) each input weighs
// phi = exp(-(x - x0)^2 / (2 hT)) exp(-(y - y0)^2 / (2 hD)), the bandwidths hT and hD being variances, not standard
// deviations; the point's vol is sum(vega phi vol) / sum(vega phi) and its coverage sum(phi).
namespace ve::options
{

std::vector<double> default_deltas();

struct KernelSettings
{
    std::vector<double> tenor_days{30.0, 60.0, 91.0, 122.0, 152.0, 182.0, 273.0, 365.0};
    std::vector<double> deltas = default_deltas();
    double tenor_bandwidth = 0.1;
    double delta_bandwidth = 0.01;
    double min_coverage = 0.5;
};

// One entry per input, all of the same length; expiry only tells expiries apart.
struct KernelColumns
{
    std::span<const double> days;
    std::span<const double> call_delta;
    std::span<const double> vol;
    std::span<const double> vega;
    std::span<const std::int64_t> expiry;
};

// Grids of tenors x deltas, a row per tenor; options and expiries are those with phi >= 0.01. A null point (coverage
// below the floor, no vega, or a vol not finite) is NaN, and so is a summary of a tenor when a point it needs is null
// or not on the grid: atm = vol(0.50), rr25 = vol(0.25) - vol(0.75), bf25 = (vol(0.25) + vol(0.75)) / 2 - atm.
struct Surface
{
    std::vector<double> vol;
    std::vector<double> coverage;
    std::vector<std::int32_t> options;
    std::vector<std::int32_t> expiries;
    std::vector<double> atm;
    std::vector<double> rr25;
    std::vector<double> bf25;
};

// Requires kernel_input_error and kernel_settings_error to return nullptr.
Surface fit_surface(const KernelColumns& inputs, const KernelSettings& settings);

// nullptr, or the reason with index set to the first input that is not: days finite and > 0, call delta in [0, 1],
// vol finite and > 0, vega finite and >= 0.
const char* kernel_input_error(const KernelColumns& inputs, std::size_t& index);

// nullptr when both grids are non-empty, tenors finite and > 0, deltas in [0, 1], bandwidths finite and > 0 and the
// coverage floor finite and >= 0.
const char* kernel_settings_error(const KernelSettings& settings);

}
