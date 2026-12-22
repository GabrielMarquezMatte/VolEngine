#include "capi/error.hpp"
#include "options/black76.hpp"
#include "options/implied_vol.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

using ve::capi::guard;
using ve::capi::set_error;

namespace
{

constexpr std::size_t kGreekCount = VE_GREEK_RHO + 1;

// The columns every option function takes.
struct Columns
{
    const int32_t* side;
    const double* spot;
    const double* strike;
    const double* t;
    const double* tau;
    const double* rate;
};

bool any_null(const Columns& c)
{
    return c.side == nullptr || c.spot == nullptr || c.strike == nullptr || c.t == nullptr || c.tau == nullptr
        || c.rate == nullptr;
}

ve::options::Contract contract_at(const Columns& c, std::size_t i)
{
    return ve::options::Contract{.side = static_cast<ve::options::Side>(c.side[i]), .spot = c.spot[i],
                                 .strike = c.strike[i], .t = c.t[i], .tau = c.tau[i], .rate = c.rate[i]};
}

ve_status null_arrays()
{
    return set_error(VE_INVALID_ARGUMENT, "with n > 0 no array may be null");
}

// Runs check on every option before anything is written: VE_OK, or the first reason with the option's index.
template <typename Check>
ve_status validate(std::size_t n, Check check)
{
    for (std::size_t i = 0; i < n; ++i)
    {
        if (const char* reason = check(i))
        {
            return set_error(VE_INVALID_ARGUMENT, "option " + std::to_string(i) + ": " + reason);
        }
    }
    return VE_OK;
}

ve_status overflowed(std::size_t i)
{
    return set_error(VE_INVALID_ARGUMENT,
                     "option " + std::to_string(i) + ": the result is not finite (an input overflows)");
}

bool finite(const ve::options::Greeks& g)
{
    return std::isfinite(g.delta) && std::isfinite(g.gamma) && std::isfinite(g.vega) && std::isfinite(g.vega_unit)
        && std::isfinite(g.theta) && std::isfinite(g.rho);
}

// The first reason the contract or the value next to it is refused, or nullptr.
const char* either(const char* first, const char* second)
{
    if (first != nullptr)
    {
        return first;
    }
    return second;
}

}

// NOLINTNEXTLINE(readability-function-size): the C ABI fixes this signature
extern "C" ve_status ve_option_price(size_t n, const int32_t* side, const double* spot, const double* strike,
                                     const double* t, const double* tau, const double* rate, const double* vol,
                                     double* out)
{
    return guard(
        [&]
        {
            const Columns columns{.side = side, .spot = spot, .strike = strike, .t = t, .tau = tau, .rate = rate};
            if (n == 0)
            {
                return VE_OK;
            }
            if (any_null(columns) || vol == nullptr || out == nullptr)
            {
                return null_arrays();
            }
            const auto check = [&](std::size_t i)
            { return either(ve::options::contract_error(contract_at(columns, i)), ve::options::vol_error(vol[i])); };
            if (const ve_status status = validate(n, check); status != VE_OK)
            {
                return status;
            }
            std::vector<double> prices(n);
            for (std::size_t i = 0; i < n; ++i)
            {
                prices[i] = ve::options::price(contract_at(columns, i), vol[i]);
                if (!std::isfinite(prices[i]))
                {
                    return overflowed(i);
                }
            }
            std::ranges::copy(prices, out);
            return VE_OK;
        });
}

// NOLINTNEXTLINE(readability-function-size): the C ABI fixes this signature
extern "C" ve_status ve_option_greeks(size_t n, const int32_t* side, const double* spot, const double* strike,
                                      const double* t, const double* tau, const double* rate, const double* vol,
                                      const double* dt, const double* dtau, double* out)
{
    return guard(
        [&]
        {
            const Columns columns{.side = side, .spot = spot, .strike = strike, .t = t, .tau = tau, .rate = rate};
            if (n == 0)
            {
                return VE_OK;
            }
            if (any_null(columns) || vol == nullptr || dt == nullptr || dtau == nullptr || out == nullptr)
            {
                return null_arrays();
            }
            const auto check = [&](std::size_t i)
            {
                return either(either(ve::options::greeks_error(contract_at(columns, i)), ve::options::vol_error(vol[i])),
                              ve::options::step_error(ve::options::Step{.dt = dt[i], .dtau = dtau[i]}));
            };
            if (const ve_status status = validate(n, check); status != VE_OK)
            {
                return status;
            }
            std::vector<double> results(kGreekCount * n);
            for (std::size_t i = 0; i < n; ++i)
            {
                const auto g = ve::options::greeks(contract_at(columns, i), vol[i],
                                                   ve::options::Step{.dt = dt[i], .dtau = dtau[i]});
                if (!finite(g))
                {
                    return overflowed(i);
                }
                results[(VE_GREEK_DELTA * n) + i] = g.delta;
                results[(VE_GREEK_GAMMA * n) + i] = g.gamma;
                results[(VE_GREEK_VEGA * n) + i] = g.vega;
                results[(VE_GREEK_VEGA_UNIT * n) + i] = g.vega_unit;
                results[(VE_GREEK_THETA * n) + i] = g.theta;
                results[(VE_GREEK_RHO * n) + i] = g.rho;
            }
            std::ranges::copy(results, out);
            return VE_OK;
        });
}

// NOLINTNEXTLINE(readability-function-size): the C ABI fixes this signature
extern "C" ve_status ve_option_implied_vol(size_t n, const int32_t* side, const double* spot, const double* strike,
                                           const double* t, const double* tau, const double* rate,
                                           const double* premium, double low, double high, double* vol,
                                           double* vega_unit, int32_t* reason)
{
    return guard(
        [&]
        {
            const Columns columns{.side = side, .spot = spot, .strike = strike, .t = t, .tau = tau, .rate = rate};
            const ve::options::Bracket bracket{.low = low, .high = high};
            if (const char* error = ve::options::bracket_error(bracket))
            {
                return set_error(VE_INVALID_ARGUMENT, error);
            }
            if (n == 0)
            {
                return VE_OK;
            }
            if (any_null(columns) || premium == nullptr || vol == nullptr || vega_unit == nullptr || reason == nullptr)
            {
                return null_arrays();
            }
            const auto check = [&](std::size_t i)
            {
                return either(ve::options::contract_error(contract_at(columns, i)),
                              ve::options::premium_error(premium[i]));
            };
            if (const ve_status status = validate(n, check); status != VE_OK)
            {
                return status;
            }
            for (std::size_t i = 0; i < n; ++i)
            {
                const auto solved = ve::options::implied_vol(contract_at(columns, i), premium[i], bracket);
                vol[i] = solved.vol;
                vega_unit[i] = solved.vega_unit;
                reason[i] = static_cast<int32_t>(solved.reason);
            }
            return VE_OK;
        });
}
