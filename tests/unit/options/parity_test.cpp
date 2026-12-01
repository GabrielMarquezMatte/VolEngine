#include "options/admission.hpp"
#include "options/black76.hpp"
#include "options/implied_vol.hpp"
#include "options/surface.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <vector>

// The parity of the options module with DataPanel's C# implementation, on the cases that
// tests/reference/oracle_datapanel_options.cs wrote (docs/guide/validation.md, "Options").
namespace
{

using ve::options::Bracket;
using ve::options::Contract;
using ve::options::IvReason;
using ve::options::Side;

constexpr double nan = std::numeric_limits<double>::quiet_NaN();

struct PriceCase
{
    int side;
    double spot, strike, t, tau, rate, vol, price;
};

struct GreeksCase
{
    int side;
    double spot, strike, t, tau, rate, vol, dt, dtau, delta, gamma, vega, theta, rho;
};

struct VolCase
{
    int side;
    double spot, strike, t, tau, rate, premium, vol;
    int reason;
    bool conditioned;
};

struct AdmissionCase
{
    int side;
    double strike, forward, t, days, mid, spread, vol, vega, call_delta;
};

struct SurfaceInputCase
{
    int session;
    double days, call_delta, vol, vega;
    std::int64_t expiry;
};

struct SurfacePointCase
{
    int session, tenor, delta;
    double vol, coverage;
    int options, expiries;
};

struct SurfaceTenorCase
{
    int session, tenor;
    double atm, rr25, bf25;
};

#include "options/datapanel_cases.inc"

constexpr double tolerance = 1e-12;

// |a - b| <= 1e-12 max(1, |b|): relative for magnitudes of 1 and above, absolute below.
bool close(double actual, double expected)
{
    return std::abs(actual - expected) <= tolerance * std::max(1.0, std::abs(expected));
}

// NaN where DataPanel has null, else close.
bool same_or_null(double actual, double expected)
{
    if (std::isnan(expected))
    {
        return std::isnan(actual);
    }
    return close(actual, expected);
}

template <typename Case>
Contract contract_of(const Case& c)
{
    return Contract{.side = static_cast<Side>(c.side), .spot = c.spot, .strike = c.strike, .t = c.t, .tau = c.tau,
                    .rate = c.rate};
}

TEST(ParityTest, Price)
{
    for (const PriceCase& c : price_cases)
    {
        EXPECT_TRUE(close(ve::options::price(contract_of(c), c.vol), c.price))
            << c.side << " K=" << c.strike << " t=" << c.t << " r=" << c.rate << " vol=" << c.vol;
    }
}

TEST(ParityTest, Greeks)
{
    for (const GreeksCase& c : greeks_cases)
    {
        const auto greeks = ve::options::greeks(contract_of(c), c.vol, ve::options::Step{.dt = c.dt, .dtau = c.dtau});
        const bool same = close(greeks.delta, c.delta) && close(greeks.gamma, c.gamma) && close(greeks.vega, c.vega)
                       && close(greeks.theta, c.theta) && close(greeks.rho, c.rho)
                       && std::abs(greeks.vega_unit - (100.0 * greeks.vega)) <= tolerance * greeks.vega_unit;
        EXPECT_TRUE(same) << c.side << " K=" << c.strike << " t=" << c.t << " r=" << c.rate << " vol=" << c.vol;
    }
}

TEST(ParityTest, ImpliedVol)
{
    for (const VolCase& c : vol_cases)
    {
        const Contract contract = contract_of(c);
        const auto solved = ve::options::implied_vol(contract, c.premium, Bracket{});
        ASSERT_EQ(static_cast<int>(solved.reason), c.reason)
            << c.side << " K=" << c.strike << " t=" << c.t << " P=" << c.premium;
        if (solved.reason != IvReason::ok)
        {
            continue;
        }
        if (c.conditioned)
        {
            EXPECT_TRUE(close(solved.vol, c.vol)) << solved.vol << " vs " << c.vol << " K=" << c.strike << " t=" << c.t;
            continue;
        }
        EXPECT_LE(std::abs(ve::options::price(contract, solved.vol) - c.premium), tolerance * c.premium);
    }
}

TEST(ParityTest, Admission)
{
    for (const AdmissionCase& c : admission_cases)
    {
        const ve::options::Quote quote{.side = static_cast<Side>(c.side), .strike = c.strike, .forward = c.forward,
                                       .t = c.t, .days = c.days, .mid = c.mid, .spread = c.spread, .vol = c.vol,
                                       .vega = c.vega};
        const auto admitted = ve::options::admit(quote, ve::options::AdmissionRules{});
        ASSERT_EQ(admitted.has_value(), !std::isnan(c.call_delta)) << c.side << " K=" << c.strike << " mid=" << c.mid;
        if (admitted)
        {
            EXPECT_TRUE(close(*admitted, c.call_delta));
        }
    }
}

TEST(ParityTest, Surface)
{
    const ve::options::KernelSettings settings;
    const std::size_t columns = settings.deltas.size();
    for (int session = 0; session < surface_sessions; ++session)
    {
        std::vector<double> days, call_delta, vol, vega;
        std::vector<std::int64_t> expiry;
        for (const SurfaceInputCase& input : surface_inputs)
        {
            if (input.session != session)
            {
                continue;
            }
            days.push_back(input.days);
            call_delta.push_back(input.call_delta);
            vol.push_back(input.vol);
            vega.push_back(input.vega);
            expiry.push_back(input.expiry);
        }
        const auto surface = ve::options::fit_surface(
            ve::options::KernelColumns{
                .days = days, .call_delta = call_delta, .vol = vol, .vega = vega, .expiry = expiry},
            settings);
        for (const SurfacePointCase& p : surface_points)
        {
            if (p.session != session)
            {
                continue;
            }
            const auto at = static_cast<std::size_t>(p.tenor) * columns + static_cast<std::size_t>(p.delta);
            EXPECT_TRUE(same_or_null(surface.vol[at], p.vol)) << session << " " << p.tenor << " " << p.delta;
            EXPECT_TRUE(close(surface.coverage[at], p.coverage));
            EXPECT_EQ(surface.options[at], static_cast<std::size_t>(p.options));
            EXPECT_EQ(surface.expiries[at], static_cast<std::size_t>(p.expiries));
        }
        for (const SurfaceTenorCase& s : surface_tenors)
        {
            if (s.session != session)
            {
                continue;
            }
            const auto at = static_cast<std::size_t>(s.tenor);
            EXPECT_TRUE(same_or_null(surface.atm[at], s.atm) && same_or_null(surface.rr25[at], s.rr25)
                        && same_or_null(surface.bf25[at], s.bf25))
                << session << " " << s.tenor;
        }
    }
}

}
