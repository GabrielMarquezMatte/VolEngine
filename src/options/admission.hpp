#pragma once

#include "options/black76.hpp"
#include "options/implied_vol.hpp"

#include <optional>

// Whether one option of a session enters the volatility surface, and where: the filter decides the surface's numbers,
// so every caller must apply the same one.
namespace ve::options
{

struct AdmissionLimits
{
    double min_premium = 0.01;
    double max_relative_spread = 0.5;
    double min_days = 7.0;
};

struct AdmissionRules
{
    AdmissionLimits limits;
    Bracket bracket;
};

// One quote of a session: the mid of its offers, the spread (ask - bid), its calendar days and vol-clock years to
// expiry, its implied vol and vega (in any positive scale).
struct Quote
{
    Side side = Side::call;
    double strike = 0.0;
    double forward = 0.0;
    double t = 0.0;
    double days = 0.0;
    double mid = 0.0;
    double spread = 0.0;
    double vol = 0.0;
    double vega = 0.0;
};

// The call delta on the forward, N(d1) at the quote's own vol, when the quote is admitted: mid >= min_premium,
// 0 <= spread <= max_relative_spread * mid, days >= min_days, t > 0, strike > 0, vol in the bracket, vega finite and
// positive, and out of the money against the forward (a call with K >= F, a put with K < F; an unknown side never). A
// field that is not finite refuses the quote, and so does a d1 that is 0 / 0 (K = F, vol sqrt(t) underflowing). Requires
// forward_error(quote.forward) == nullptr and bracket_error(rules.bracket) == nullptr.
std::optional<double> admit(const Quote& quote, const AdmissionRules& rules);

// nullptr when the forward is finite and positive.
const char* forward_error(double forward);

// nullptr when every limit is finite and not negative.
const char* admission_limits_error(const AdmissionLimits& limits);

}
