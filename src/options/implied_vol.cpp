#include "options/implied_vol.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

namespace ve::options
{

namespace
{

constexpr double floor_slack = 1e-12;
constexpr double time_value_resolution = 1e-9;
constexpr double vol_tolerance = 1e-12;
constexpr int max_newton_iterations = 50;
constexpr double brent_accuracy = 1e-14;
constexpr int max_brent_iterations = 200;
constexpr double double_precision = 2.220446049250313e-16;

constexpr double nan = std::numeric_limits<double>::quiet_NaN();

ImpliedVol refused(IvReason reason)
{
    return ImpliedVol{.vol = nan, .vega_unit = nan, .reason = reason};
}

ImpliedVol solved(const Contract& contract, double vol)
{
    return ImpliedVol{.vol = vol, .vega_unit = vega_unit(contract, vol), .reason = IvReason::ok};
}

// The root of Newton, if any, and the bracket the premium gaps narrowed to.
struct NewtonSearch
{
    std::optional<double> vol;
    double low;
    double high;
};

NewtonSearch newton(const Contract& contract, double premium, double vol, Bracket bracket)
{
    double low = bracket.low;
    double high = bracket.high;
    const VolFreeTerms terms = vol_free_terms(contract);
    for (int iteration = 0; iteration < max_newton_iterations; ++iteration)
    {
        const PriceAndVega at = price_and_vega(contract, terms, vol);
        const double gap = at.price - premium;
        if (gap == 0.0)
        {
            return NewtonSearch{.vol = vol, .low = vol, .high = vol};
        }
        if (gap > 0.0)
        {
            high = vol;
        }
        if (gap < 0.0)
        {
            low = vol;
        }
        const double next = vol - (gap / at.vega_unit);
        if (std::abs(next - vol) <= vol_tolerance)
        {
            return NewtonSearch{.vol = next, .low = low, .high = high};
        }
        if (!(next > low && next < high))
        {
            return NewtonSearch{.vol = std::nullopt, .low = low, .high = high};
        }
        vol = next;
    }
    return NewtonSearch{.vol = std::nullopt, .low = low, .high = high};
}

// The state of Brent's method: root b with f(b), the previous iterate a with f(a), the counterpoint c with f(c)
// (f(b) and f(c) of opposite signs), and the last two steps d and e.
struct BrentState
{
    double a;
    double fa;
    double b;
    double fb;
    double c;
    double fc;
    double d;
    double e;
};

int sign(double value)
{
    return static_cast<int>(value > 0.0) - static_cast<int>(value < 0.0);
}

// a and c equal to about 1e-15 relative, where interpolation through three points degenerates to the secant.
bool nearly_equal(double a, double c)
{
    constexpr double relative = 10.0 * 1.1102230246251565e-16;
    return a == c || std::abs(a - c) < relative * std::max(std::abs(a), std::abs(c));
}

// Keeps the root bracketed between b and c, with b the end of smaller |f|.
void rebracket(BrentState& s)
{
    if (sign(s.fb) == sign(s.fc))
    {
        s.c = s.a;
        s.fc = s.fa;
        s.d = s.b - s.a;
        s.e = s.d;
    }
    if (std::abs(s.fc) < std::abs(s.fb))
    {
        s.a = s.b;
        s.b = s.c;
        s.c = s.a;
        s.fa = s.fb;
        s.fb = s.fc;
        s.fc = s.fa;
    }
}

// The step of inverse quadratic (or secant) interpolation when it stays well inside the bracket, else bisection.
void choose_step(BrentState& s, double tolerance, double half)
{
    if (std::abs(s.e) < tolerance || std::abs(s.fa) <= std::abs(s.fb))
    {
        s.d = half;
        s.e = half;
        return;
    }
    const double ratio_b = s.fb / s.fa;
    double p = 2.0 * half * ratio_b;
    double q = 1.0 - ratio_b;
    if (!nearly_equal(s.a, s.c))
    {
        const double ratio_a = s.fa / s.fc;
        const double ratio_c = s.fb / s.fc;
        p = ratio_b * ((2.0 * half * ratio_a * (ratio_a - ratio_c)) - ((s.b - s.a) * (ratio_c - 1.0)));
        q = (ratio_a - 1.0) * (ratio_c - 1.0) * (ratio_b - 1.0);
    }
    if (p > 0.0)
    {
        q = -q;
    }
    p = std::abs(p);
    if (2.0 * p < std::min((3.0 * half * q) - std::abs(tolerance * q), std::abs(s.e * q)))
    {
        s.e = s.d;
        s.d = p / q;
        return;
    }
    s.d = half;
    s.e = half;
}

// Brent's method for f on [low, high], f(low) and f(high) of opposite signs: stops when the half bracket is within
// 2.2e-16 |b| + accuracy / 2 or |f(b)| < accuracy; fails when the half bracket stops changing or the iterations run
// out.
template <typename F>
std::optional<double> brent(F f, double low, double high)
{
    const double f_low = f(low);
    const double f_high = f(high);
    if (sign(f_low) == sign(f_high))
    {
        return std::nullopt;
    }
    BrentState s{.a = low, .fa = f_low, .b = high, .fb = f_high, .c = high, .fc = f_high, .d = 0.0, .e = 0.0};
    double half = nan;
    for (int iteration = 0; iteration <= max_brent_iterations; ++iteration)
    {
        rebracket(s);
        const double tolerance = (double_precision * std::abs(s.b)) + (0.5 * brent_accuracy);
        const double previous_half = half;
        half = (s.c - s.b) / 2.0;
        if (std::abs(half) <= tolerance || std::abs(s.fb) < brent_accuracy)
        {
            return s.b;
        }
        if (half == previous_half)
        {
            return std::nullopt;
        }
        choose_step(s, tolerance, half);
        s.a = s.b;
        s.fa = s.fb;
        s.b += std::abs(s.d) > tolerance ? s.d : std::copysign(tolerance, half);
        s.fb = f(s.b);
    }
    return std::nullopt;
}

// The refusals that need no root search, in order, or nullopt when the premium may hold a vol.
std::optional<IvReason> screen(const Contract& contract, double premium, Bracket bracket)
{
    if (contract.t <= 0.0)
    {
        return IvReason::expired;
    }
    const double d = discount(contract);
    const double floor = d * payoff(contract.side, contract.spot / d, contract.strike);
    const double ceiling = contract.side == Side::call ? contract.spot : d * contract.strike;
    if (premium < floor - floor_slack)
    {
        return IvReason::below_intrinsic;
    }
    if (premium >= ceiling)
    {
        return IvReason::above_bound;
    }
    if (premium - floor < time_value_resolution * std::max(contract.spot, d * contract.strike))
    {
        return IvReason::no_convergence;
    }
    if (price_unchecked(contract, bracket.low) - premium >= -floor_slack
        || price_unchecked(contract, bracket.high) - premium < 0.0)
    {
        return IvReason::no_convergence;
    }
    return std::nullopt;
}

double inflection_vol(const Contract& contract, Bracket bracket)
{
    const double log_moneyness = std::log(contract.spot / discount(contract) / contract.strike);
    return std::clamp(std::sqrt(2.0 * std::abs(log_moneyness) / contract.t), bracket.low, bracket.high);
}

}

ImpliedVol implied_vol(const Contract& contract, double premium, Bracket bracket)
{
    if (const auto reason = screen(contract, premium, bracket))
    {
        return refused(*reason);
    }
    const NewtonSearch search = newton(contract, premium, inflection_vol(contract, bracket), bracket);
    if (search.vol)
    {
        return solved(contract, *search.vol);
    }
    const auto relative_gap = [&](double vol) { return (price_unchecked(contract, vol) - premium) / premium; };
    if (const auto root = brent(relative_gap, search.low, search.high))
    {
        return solved(contract, *root);
    }
    return refused(IvReason::no_convergence);
}

const char* premium_error(double premium)
{
    if (!std::isfinite(premium))
    {
        return "premium must be a finite number";
    }
    return nullptr;
}

const char* bracket_error(Bracket bracket)
{
    if (!std::isfinite(bracket.low) || !std::isfinite(bracket.high) || bracket.low <= 0.0
        || bracket.low >= bracket.high)
    {
        return "the vol bracket must be finite with 0 < low < high";
    }
    return nullptr;
}

}
