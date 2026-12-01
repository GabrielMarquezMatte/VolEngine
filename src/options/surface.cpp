#include "options/surface.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <tuple>

namespace ve::options
{

namespace
{

constexpr double relevant_weight = 0.01;
constexpr double grid_tolerance = 1e-9;
constexpr double nan = std::numeric_limits<double>::quiet_NaN();

// An input on the kernel axes.
struct Observation
{
    double log_days;
    double call_delta;
    double vol;
    double vega;
    std::int64_t expiry;
};

struct KernelSums
{
    double coverage = 0.0;
    double weighted_vol = 0.0;
    double weight = 0.0;
    std::size_t options = 0;
    std::size_t expiries = 0;
};

// The inputs on the kernel axes, sorted by expiry so the inputs of one expiry are contiguous, and then by every other
// field, so the order of the sums, and the surface to the last bit, does not depend on the order of the inputs.
std::vector<Observation> observe(const KernelColumns& inputs)
{
    std::vector<Observation> observations(inputs.days.size());
    for (std::size_t i = 0; i < observations.size(); ++i)
    {
        observations[i] = Observation{.log_days = std::log(inputs.days[i]), .call_delta = inputs.call_delta[i],
                                      .vol = inputs.vol[i], .vega = inputs.vega[i], .expiry = inputs.expiry[i]};
    }
    std::ranges::sort(observations,
                      [](const Observation& a, const Observation& b)
                      {
                          return std::tie(a.expiry, a.call_delta, a.log_days, a.vol, a.vega)
                               < std::tie(b.expiry, b.call_delta, b.log_days, b.vol, b.vega);
                      });
    return observations;
}

double gaussian(double distance, double bandwidth)
{
    return std::exp(-(distance * distance) / (2.0 * bandwidth));
}

// exp(-(y - y0)^2 / (2 hD)) of every input at every grid delta, delta-major.
std::vector<double> delta_weights(const std::vector<Observation>& observations, const KernelSettings& settings)
{
    std::vector<double> weights(settings.deltas.size() * observations.size());
    std::size_t at = 0;
    for (const double delta : settings.deltas)
    {
        for (const Observation& observation : observations)
        {
            weights[at++] = gaussian(observation.call_delta - delta, settings.delta_bandwidth);
        }
    }
    return weights;
}

void tenor_weights(const std::vector<Observation>& observations, double tenor_days, double bandwidth,
                   std::vector<double>& weights)
{
    const double log_tenor = std::log(tenor_days);
    for (std::size_t i = 0; i < observations.size(); ++i)
    {
        weights[i] = gaussian(observations[i].log_days - log_tenor, bandwidth);
    }
}

// The sums of the kernel at one grid point; the observations are sorted by expiry, so a change of expiry among the
// relevant inputs is a new expiry.
KernelSums accumulate(const std::vector<Observation>& observations, std::span<const double> tenor,
                      std::span<const double> delta)
{
    KernelSums sums;
    std::optional<std::int64_t> last_expiry;
    for (std::size_t i = 0; i < observations.size(); ++i)
    {
        const double phi = tenor[i] * delta[i];
        const double vega_weight = observations[i].vega * phi;
        sums.coverage += phi;
        sums.weighted_vol += vega_weight * observations[i].vol;
        sums.weight += vega_weight;
        if (phi < relevant_weight)
        {
            continue;
        }
        ++sums.options;
        if (last_expiry != observations[i].expiry)
        {
            ++sums.expiries;
            last_expiry = observations[i].expiry;
        }
    }
    return sums;
}

double mean_vol(const KernelSums& sums, double min_coverage)
{
    if (sums.coverage < min_coverage || sums.weight <= 0.0)
    {
        return nan;
    }
    const double vol = sums.weighted_vol / sums.weight;
    if (!std::isfinite(vol))
    {
        return nan;
    }
    return vol;
}

std::optional<std::size_t> index_of_delta(const std::vector<double>& deltas, double delta)
{
    const auto found = std::ranges::find_if(deltas, [&](double d) { return std::abs(d - delta) < grid_tolerance; });
    if (found == deltas.end())
    {
        return std::nullopt;
    }
    return static_cast<std::size_t>(found - deltas.begin());
}

double vol_at(std::span<const double> row, std::optional<std::size_t> column)
{
    if (!column)
    {
        return nan;
    }
    return row[*column];
}

// atm, rr25 and bf25 of one tenor's row; NaN propagates from any point they need.
void summarize(Surface& surface, std::size_t tenor, std::span<const double> row, const std::vector<double>& deltas)
{
    const double call25 = vol_at(row, index_of_delta(deltas, 0.25));
    const double atm = vol_at(row, index_of_delta(deltas, 0.50));
    const double put25 = vol_at(row, index_of_delta(deltas, 0.75));
    surface.atm[tenor] = atm;
    surface.rr25[tenor] = call25 - put25;
    surface.bf25[tenor] = ((call25 + put25) / 2.0) - atm;
}

}

std::vector<double> default_deltas()
{
    std::vector<double> deltas;
    for (int step = 2; step <= 18; ++step)
    {
        deltas.push_back(step / 20.0);
    }
    return deltas;
}

Surface fit_surface(const KernelColumns& inputs, const KernelSettings& settings)
{
    const std::vector<Observation> observations = observe(inputs);
    const std::size_t count = observations.size();
    const std::size_t columns = settings.deltas.size();
    const std::vector<double> by_delta = delta_weights(observations, settings);
    std::vector<double> by_tenor(count);
    const std::size_t points = settings.tenor_days.size() * columns;
    Surface surface{.vol = std::vector<double>(points), .coverage = std::vector<double>(points),
                    .options = std::vector<std::size_t>(points), .expiries = std::vector<std::size_t>(points),
                    .atm = std::vector<double>(settings.tenor_days.size()),
                    .rr25 = std::vector<double>(settings.tenor_days.size()),
                    .bf25 = std::vector<double>(settings.tenor_days.size())};
    for (std::size_t tenor = 0; tenor < settings.tenor_days.size(); ++tenor)
    {
        tenor_weights(observations, settings.tenor_days[tenor], settings.tenor_bandwidth, by_tenor);
        for (std::size_t column = 0; column < columns; ++column)
        {
            const KernelSums sums = accumulate(observations, by_tenor,
                                               std::span(by_delta).subspan(column * count, count));
            const std::size_t point = tenor * columns + column;
            surface.vol[point] = mean_vol(sums, settings.min_coverage);
            surface.coverage[point] = sums.coverage;
            surface.options[point] = sums.options;
            surface.expiries[point] = sums.expiries;
        }
        summarize(surface, tenor, std::span(surface.vol).subspan(tenor * columns, columns), settings.deltas);
    }
    return surface;
}

const char* kernel_input_error(const KernelColumns& inputs, std::size_t& index)
{
    const std::size_t count = inputs.days.size();
    index = 0;
    if (inputs.call_delta.size() != count || inputs.vol.size() != count || inputs.vega.size() != count
        || inputs.expiry.size() != count)
    {
        return "the surface input columns must have the same length";
    }
    for (index = 0; index < count; ++index)
    {
        const bool valid = std::isfinite(inputs.days[index]) && inputs.days[index] > 0.0
                        && inputs.call_delta[index] >= 0.0 && inputs.call_delta[index] <= 1.0
                        && std::isfinite(inputs.vol[index]) && inputs.vol[index] > 0.0
                        && std::isfinite(inputs.vega[index]) && inputs.vega[index] >= 0.0;
        if (!valid)
        {
            return "a surface input needs days finite and > 0, a call delta in [0, 1], a vol finite and > 0 and a vega "
                   "finite and >= 0";
        }
    }
    return nullptr;
}

const char* kernel_settings_error(const KernelSettings& settings)
{
    const bool tenors = std::ranges::all_of(settings.tenor_days, [](double v) { return std::isfinite(v) && v > 0.0; });
    if (settings.tenor_days.empty() || settings.deltas.empty() || !tenors)
    {
        return "the surface grid needs at least one tenor and one delta, every tenor finite and > 0";
    }
    if (!std::ranges::all_of(settings.deltas, [](double d) { return d >= 0.0 && d <= 1.0; }))
    {
        return "every delta of the surface grid must be in [0, 1]";
    }
    const bool bandwidths = std::isfinite(settings.tenor_bandwidth) && settings.tenor_bandwidth > 0.0
                         && std::isfinite(settings.delta_bandwidth) && settings.delta_bandwidth > 0.0;
    if (!bandwidths || !std::isfinite(settings.min_coverage) || settings.min_coverage < 0.0)
    {
        return "the bandwidths must be finite and > 0 and the minimum coverage finite and >= 0";
    }
    return nullptr;
}

}
