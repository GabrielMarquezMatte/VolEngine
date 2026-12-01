#pragma once

#include "options/black76.hpp"

#include <cstdint>

// The Black-76 vol of one premium, or the reason it has none. Newton on the vega from the inflection point
// sqrt(2 |ln(F/K)| / t), where it converges monotonically, and Brent on the bracket Newton narrowed when a step
// leaves it.
namespace ve::options
{

enum class IvReason : std::int32_t
{
    ok = 0,
    expired = 1,
    below_intrinsic = 2,
    above_bound = 3,
    no_convergence = 4,
};

struct Bracket
{
    double low = 0.001;
    double high = 5.0;
};

// vol and vega_unit (at vol) are NaN unless reason is ok.
struct ImpliedVol
{
    double vol = 0.0;
    double vega_unit = 0.0;
    IvReason reason = IvReason::ok;
};

// expired at t <= 0; below_intrinsic under the floor less 1e-12; above_bound at or over the ceiling; no_convergence
// when the time value over the floor is under 1e-9 max(S, D K), the premium does not clear price(low) by more than
// 1e-12 or is above price(high), or neither Newton nor Brent closes. The floor is D max(F - K, 0) for a call and
// D max(K - F, 0) for a put, the ceiling S for a call and D K for a put. Requires a valid contract, a finite premium
// and a valid bracket.
ImpliedVol implied_vol(const Contract& contract, double premium, Bracket bracket);

// nullptr when the premium is finite (a negative one is refused as below_intrinsic, not an error).
const char* premium_error(double premium);

// nullptr when 0 < low < high, both finite.
const char* bracket_error(Bracket bracket);

}
