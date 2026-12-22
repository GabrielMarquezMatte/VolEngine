#include "options/admission.hpp"

#include <cmath>
#include <numbers>

namespace ve::options
{

namespace
{

// Written so that a NaN in any field fails the comparison and refuses the quote.
bool is_tight(const Quote& quote, const AdmissionLimits& limits)
{
    return std::isfinite(quote.mid) && quote.mid >= limits.min_premium && quote.spread >= 0.0
        && quote.spread <= limits.max_relative_spread * quote.mid;
}

bool is_priced(const Quote& quote, const AdmissionRules& rules)
{
    return std::isfinite(quote.days) && quote.days >= rules.limits.min_days && quote.t > 0.0 && std::isfinite(quote.t)
        && quote.strike > 0.0
        && std::isfinite(quote.strike) && quote.vol >= rules.bracket.low && quote.vol <= rules.bracket.high
        && quote.vega > 0.0 && std::isfinite(quote.vega);
}

bool is_out_of_the_money(const Quote& quote)
{
    if (quote.side == Side::call)
    {
        return quote.strike >= quote.forward;
    }
    if (quote.side == Side::put)
    {
        return quote.strike < quote.forward;
    }
    return false;
}

}

std::optional<double> admit(const Quote& quote, const AdmissionRules& rules)
{
    if (!is_tight(quote, rules.limits) || !is_priced(quote, rules) || !is_out_of_the_money(quote))
    {
        return std::nullopt;
    }
    const double d1 = d1_of(quote.forward, quote.strike, quote.vol * std::sqrt(quote.t));
    if (std::isnan(d1))
    {
        return std::nullopt;
    }
    return 0.5 * std::erfc(-d1 / std::numbers::sqrt2);
}

const char* forward_error(double forward)
{
    if (!std::isfinite(forward) || forward <= 0.0)
    {
        return "the forward must be a finite positive number";
    }
    return nullptr;
}

const char* admission_limits_error(const AdmissionLimits& limits)
{
    for (const double limit : {limits.min_premium, limits.max_relative_spread, limits.min_days})
    {
        if (!std::isfinite(limit) || limit < 0.0)
        {
            return "the admission limits must be finite numbers, not negative";
        }
    }
    return nullptr;
}

}
