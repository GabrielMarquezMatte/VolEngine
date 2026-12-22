// The parameter maps: to_natural takes any unconstrained point to one that is_valid accepts and
// to_unconstrained can read back, or to one the likelihood refuses as well.
//
// Entries stay within +-700. Beyond that exp overflows or vanishes by definition (a delta of exactly 0), and
// a point is_valid refuses can have a finite likelihood without a fault in either. For the same reason only
// the specs that are valid at u = 0 count: a parameter fixed outside its domain is refused before any search.

#include "dcc/likelihood.hpp"
#include "dcc/panel.hpp"
#include "dcc/parameter_map.hpp"
#include "input.hpp"
#include "model/likelihood.hpp"
#include "model/parameter_map.hpp"
#include "properties.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace
{

using ve::fuzz::fail;
using ve::fuzz::Input;
using Column = std::vector<double>;

constexpr double kReach = 700.0;
constexpr std::size_t kRows = 24;
constexpr std::size_t kSeries = 3;
constexpr ve::model::Standardization kStandardization{0.01, 1.3};

// Repeatable values in [-1.1, 1.1] with no pattern the models would meet as a special case.
Column fixed_series(std::size_t count)
{
    Column values(count);
    for (std::size_t i = 0; i < count; ++i)
    {
        values[i] = 0.1 * (static_cast<double>(i * 7919 % 23) - 11.0);
    }
    return values;
}

double unconstrained_entry(Input& input)
{
    // Where logistic reaches 1e-8 of its ends, where it rounds to them, and the reach itself.
    constexpr std::array<double, 6> edges{18.42, -18.42, 37.0, -37.0, kReach, -kReach};
    switch (input.pick(4))
    {
        case 0:
            return input.bounded();
        case 1:
            return 8.0 * input.bounded();
        case 2:
            return std::clamp(100.0 * input.bounded(), -kReach, kReach);
        default:
            return edges[static_cast<std::size_t>(input.pick(static_cast<int>(edges.size())))];
    }
}

Column unconstrained_point(Input& input, std::size_t count)
{
    Column u(count);
    std::ranges::generate(u,
                          [&]
                          {
                              return unconstrained_entry(input);
                          });
    return u;
}

std::string text(std::span<const double> values)
{
    std::string out;
    for (double value : values)
    {
        out += std::format("{} ", value);
    }
    return out;
}

ve::Spec read_spec(Input& input)
{
    constexpr std::array<const char*, 8> names{"alpha1", "beta1", "gamma1", "shape",
                                               "skew",   "eta11", "eta21",  "delta"};
    ve::Spec spec;
    spec.model = static_cast<ve::Model>(input.pick(15));
    const bool ewma = spec.model == ve::Model::Ewma;
    spec.p = ewma ? 1 : 1 + input.pick(3);
    spec.q = ewma ? 1 : 1 + input.pick(3);
    spec.ar = input.pick(3);
    spec.ma = input.pick(3);
    spec.dist = static_cast<ve::Dist>(input.pick(8));
    spec.include_mean = input.pick(2) == 1;
    spec.arfima = input.pick(4) == 1;
    spec.archm = spec.arfima ? 0 : input.pick(3);
    spec.variance_targeting = input.pick(4) == 1;
    if (input.pick(3) == 1)
    {
        const char* name = names[static_cast<std::size_t>(input.pick(static_cast<int>(names.size())))];
        spec.fixed.push_back({name, std::abs(input.bounded())});
    }
    return spec;
}

void fuzz_univariate_map(Input& input)
{
    static const Column returns = fixed_series(kRows);
    const ve::Spec spec = read_spec(input);
    if (ve::model::spec_problem(spec))
    {
        return;
    }
    const ve::model::Layout layout = ve::model::layout_of(spec);
    Column theta(layout.count());
    ve::model::to_natural<double>(Column(layout.count()), theta, layout, kStandardization);
    if (!ve::model::is_valid(theta, layout))
    {
        return;
    }
    const Column u = unconstrained_point(input, layout.count());
    ve::model::to_natural<double>(u, theta, layout, kStandardization);
    const std::string where =
        std::format("model {} dist {} orders ({}, {}) u {}| theta {}", static_cast<int>(spec.model),
                    static_cast<int>(spec.dist), spec.p, spec.q, text(u), text(theta));
    if (ve::model::is_valid(theta, layout))
    {
        Column back(layout.count());
        ve::model::to_unconstrained(theta, back, layout, kStandardization);
        if (!ve::fuzz::all_finite(back))
        {
            fail("a valid point has no finite inverse: {}| back {}", where, text(back));
        }
        return;
    }
    const double loglik = ve::model::loglik<double>(
        std::span<const double>(returns), std::span<const double>(theta), layout, ve::VarInit::Sample, {});
    if (std::isfinite(loglik))
    {
        fail("is_valid refuses a point with log-likelihood {}: {}", loglik, where);
    }
}

ve::dcc::StandardizedPanel fixed_panel()
{
    ve::dcc::StandardizedPanel panel;
    panel.t = kRows;
    panel.m = kSeries;
    panel.z = fixed_series(kRows * kSeries);
    panel.sigma.assign(kRows * kSeries, 1.0);
    ve::dcc::refresh_moments(panel);
    return panel;
}

ve::dcc::DccSpec read_dcc_spec(Input& input)
{
    ve::dcc::DccSpec spec;
    spec.model = static_cast<ve::dcc::DccModel>(input.pick(3));
    spec.dist = static_cast<ve::dcc::DccDist>(input.pick(3));
    if (spec.model == ve::dcc::DccModel::FDcc)
    {
        spec.groups = {1, 2, 1};
        return spec;
    }
    spec.p = 1 + input.pick(3);
    spec.q = 1 + input.pick(3);
    return spec;
}

// The DCC is_valid takes the open domain, and only gates the start of a fit; the map also reaches its ends,
// where logistic rounds to 0 or 1, and the objective is defined there. So a refused point may be finite on
// the closure, and nowhere else.
bool on_closure(std::span<const double> theta, const ve::dcc::DccLayout& layout, double delta)
{
    const double rounding =
        1.0 + static_cast<double>(layout.count()) * std::numeric_limits<double>::epsilon();
    const std::size_t weights = layout.c_begin();
    if (std::ranges::any_of(theta.first(weights),
                            [](double value)
                            {
                                return !(value >= 0.0);
                            }))
    {
        return false;
    }
    if (layout.has_shape &&
        !(theta[layout.shape()] >= ve::dcc::kShapeFloor && theta[layout.shape()] <= ve::dcc::kShapeCeiling))
    {
        return false;
    }
    if (layout.model != ve::dcc::DccModel::FDcc)
    {
        double sum = 0.0;
        for (std::size_t i = 0; i < weights; ++i)
        {
            sum += i < layout.g_begin() ? theta[i] : delta * theta[i];
        }
        return sum <= ve::dcc::kPersistenceCeiling * rounding;
    }
    for (std::size_t group = 0; group < layout.a_count; ++group)
    {
        if (!(std::hypot(theta[group], theta[layout.b_begin() + group]) <=
              ve::dcc::kPersistenceCeiling * rounding))
        {
            return false;
        }
    }
    return true;
}

void fuzz_dcc_map(Input& input)
{
    static const ve::dcc::StandardizedPanel panel = fixed_panel();
    const ve::dcc::DccSpec spec = read_dcc_spec(input);
    if (ve::dcc::spec_problem(spec, kSeries))
    {
        fail("the DCC spec of the target is refused");
    }
    const ve::dcc::DccLayout layout = ve::dcc::layout_of(spec, kSeries);
    const double delta = ve::dcc::constraint_delta(panel, spec);
    const Column u = unconstrained_point(input, layout.count());
    Column theta(layout.count());
    ve::dcc::to_natural<double>(u, theta, layout, delta);
    const std::string where =
        std::format("DCC model {} orders ({}, {}) delta {} u {}| theta {}", static_cast<int>(spec.model),
                    spec.p, spec.q, delta, text(u), text(theta));
    if (ve::dcc::is_valid(theta, layout, delta))
    {
        Column back(layout.count());
        ve::dcc::to_unconstrained(theta, back, layout, delta);
        if (!ve::fuzz::all_finite(back))
        {
            fail("a valid point has no finite inverse: {}| back {}", where, text(back));
        }
        return;
    }
    const double objective = ve::dcc::objective<double>(panel, spec, theta);
    if (std::isfinite(objective) && !on_closure(theta, layout, delta))
    {
        fail("is_valid refuses a point with objective {}: {}", objective, where);
    }
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size)
{
    Input input(data, size);
    if (input.pick(3) == 2)
    {
        fuzz_dcc_map(input);
        return 0;
    }
    fuzz_univariate_map(input);
    return 0;
}
