#include "options/black76.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>

namespace
{

using ve::options::Contract;
using ve::options::Side;
using ve::options::Step;

constexpr double one_day = 1.0 / 365.25;

Contract hull(Side side, double spot, double strike, double rate, double years)
{
    return Contract{.side = side, .spot = spot, .strike = strike, .t = years, .tau = years, .rate = rate};
}

// tau = 1.45 t: the calendar-to-session ratio of a Brazilian year, so the two clocks differ.
Contract two_clocks(Side side, double strike, double t, double rate)
{
    return Contract{.side = side, .spot = 30.0, .strike = strike, .t = t, .tau = 1.45 * t, .rate = rate};
}

void expect_relative(double expected, double actual, double tolerance)
{
    const double error = std::abs(actual - expected) / std::max(std::abs(expected), 1e-12);
    EXPECT_LE(error, tolerance) << "expected " << expected << ", got " << actual;
}

TEST(Black76Test, CallAndPutMatchHull)
{
    EXPECT_NEAR(ve::options::price(hull(Side::call, 42.0, 40.0, 0.10, 0.5), 0.20), 4.76, 0.005);
    EXPECT_NEAR(ve::options::price(hull(Side::put, 42.0, 40.0, 0.10, 0.5), 0.20), 0.81, 0.005);
}

TEST(Black76Test, GreeksMatchHull)
{
    const auto greeks = ve::options::greeks(hull(Side::call, 49.0, 50.0, 0.05, 0.3846), 0.20,
                                            Step{.dt = 1.0 / 252.0, .dtau = 1.0 / 365.0});
    EXPECT_NEAR(greeks.delta, 0.522, 0.001);
    EXPECT_NEAR(greeks.gamma, 0.066, 0.001);
    EXPECT_NEAR(greeks.vega, 0.121, 0.001);
    EXPECT_NEAR(greeks.rho, 0.0891, 0.0005);
    expect_relative(100.0 * greeks.vega, greeks.vega_unit, 1e-12);
}

TEST(Black76Test, PutCallParityOnTheForward)
{
    for (const double strike : {20.0, 30.0, 45.0})
    {
        const Contract call{.side = Side::call, .spot = 30.0, .strike = strike, .t = 0.5, .tau = 0.725, .rate = 0.1375};
        Contract put = call;
        put.side = Side::put;
        const double discount = ve::options::discount(call);
        const double parity = ve::options::price(call, 0.35) - ve::options::price(put, 0.35);
        EXPECT_NEAR(parity, discount * (ve::options::forward(call) - strike), 1e-10);
    }
}

TEST(Black76Test, GreeksMatchFiniteDifferences)
{
    const Step step{.dt = 1.0 / 252.0, .dtau = 3.0 * one_day};
    for (const Side side : {Side::call, Side::put})
    {
        for (const double strike : {24.0, 30.0, 36.0})
        {
            const Contract contract = two_clocks(side, strike, 0.5, 0.1375);
            const double vol = 0.35;
            const auto greeks = ve::options::greeks(contract, vol, step);
            const double h = 1e-4 * contract.spot;
            auto bumped = [&](double spot)
            {
                Contract moved = contract;
                moved.spot = spot;
                return ve::options::price(moved, vol);
            };
            const double up = bumped(contract.spot + h);
            const double down = bumped(contract.spot - h);
            const double mid = ve::options::price(contract, vol);
            expect_relative((up - down) / (2.0 * h), greeks.delta, 1e-5);
            expect_relative((up - 2.0 * mid + down) / (h * h), greeks.gamma, 1e-5);
            const double vol_step = 1e-6;
            const double vega_fd = (ve::options::price(contract, vol + vol_step)
                                    - ve::options::price(contract, vol - vol_step)) / (2.0 * vol_step);
            expect_relative(vega_fd, greeks.vega_unit, 1e-5);
            Contract rate_up = contract;
            rate_up.rate += 1e-6;
            Contract rate_down = contract;
            rate_down.rate -= 1e-6;
            const double rho_fd
                = (ve::options::price(rate_up, vol) - ve::options::price(rate_down, vol)) / 2e-6 / 100.0;
            expect_relative(rho_fd, greeks.rho, 1e-5);
            // theta is linear in the step: a small one makes the central difference exact to O(step^2).
            const Step small{.dt = 1e-5, .dtau = 1.45e-5};
            Contract later = contract;
            later.t -= small.dt;
            later.tau -= small.dtau;
            Contract earlier = contract;
            earlier.t += small.dt;
            earlier.tau += small.dtau;
            const double theta_fd = (ve::options::price(later, vol) - ve::options::price(earlier, vol)) / 2.0;
            expect_relative(theta_fd, ve::options::greeks(contract, vol, small).theta, 1e-5);
            const double scale = step.dt / small.dt;
            expect_relative(ve::options::greeks(contract, vol, Step{.dt = step.dt, .dtau = 1.45 * step.dt}).theta,
                            scale * ve::options::greeks(contract, vol, small).theta, 1e-12);
        }
    }
}

TEST(Black76Test, PriceAndVegaFromVolFreeTermsMatchTheSeparateCalls)
{
    for (const Side side : {Side::call, Side::put})
    {
        for (const double strike : {15.0, 29.0, 30.0, 31.0, 60.0})
        {
            for (const double rate : {-0.02, 0.0, 0.1375})
            {
                const Contract contract = two_clocks(side, strike, 0.3, rate);
                const auto terms = ve::options::vol_free_terms(contract);
                for (const double vol : {0.001, 0.3, 5.0})
                {
                    const auto both = ve::options::price_and_vega(contract, terms, vol);
                    EXPECT_EQ(both.price, ve::options::price(contract, vol));
                    EXPECT_EQ(both.vega_unit, ve::options::vega_unit(contract, vol));
                }
            }
        }
    }
}

TEST(Black76Test, GreeksNeedAPositiveVolTime)
{
    const Contract valid{.side = Side::call, .spot = 30.0, .strike = 30.0, .t = 0.5, .tau = 0.7, .rate = 0.1};
    EXPECT_EQ(ve::options::greeks_error(valid), nullptr);
    Contract expired = valid;
    expired.t = 0.0;
    EXPECT_NE(ve::options::greeks_error(expired), nullptr);
    expired.t = -1.0;
    EXPECT_NE(ve::options::greeks_error(expired), nullptr);
    Contract bad_spot = valid;
    bad_spot.spot = 0.0;
    EXPECT_NE(ve::options::greeks_error(bad_spot), nullptr);
}

TEST(Black76Test, ExpiredPriceIsTheDiscountedPayoff)
{
    for (const double t : {0.0, -0.1})
    {
        const Contract call{.side = Side::call, .spot = 30.0, .strike = 25.0, .t = t, .tau = 0.2, .rate = 0.1};
        Contract put = call;
        put.side = Side::put;
        put.strike = 35.0;
        const double discount = std::exp(-0.1 * 0.2);
        EXPECT_EQ(ve::options::price(call, 0.3), discount * (30.0 / discount - 25.0));
        EXPECT_EQ(ve::options::price(put, 0.3), discount * (35.0 - 30.0 / discount));
    }
}

TEST(Black76Test, ClocksMismatch)
{
    const Contract expired{.side = Side::call, .spot = 30.0, .strike = 20.0, .t = 0.0, .tau = 1.0, .rate = 0.1};
    const double discount = std::exp(-0.1);
    EXPECT_EQ(ve::options::price(expired, 0.3), discount * (30.0 / discount - 20.0));

    const Contract undiscounted{.side = Side::call, .spot = 30.0, .strike = 30.0, .t = 0.5, .tau = 0.0, .rate = 0.1};
    EXPECT_EQ(ve::options::discount(undiscounted), 1.0);
    EXPECT_EQ(ve::options::forward(undiscounted), 30.0);
    const double spread = 0.3 * std::sqrt(0.5);
    const double d1 = spread / 2.0;
    auto normal_cdf = [](double x) { return 0.5 * std::erfc(-x / std::numbers::sqrt2); };
    EXPECT_NEAR(ve::options::price(undiscounted, 0.3), 30.0 * (normal_cdf(d1) - normal_cdf(d1 - spread)), 1e-12);
}

TEST(Black76Test, VanishingSpreadPricesAtTheLimit)
{
    const auto at = [](Side side, double strike)
    {
        const Contract contract{.side = side, .spot = 30.0, .strike = strike, .t = 1e-300, .tau = 0.0, .rate = 0.0};
        return ve::options::price(contract, 1e-300);
    };
    EXPECT_EQ(at(Side::call, 30.0), 0.0);
    EXPECT_EQ(at(Side::put, 30.0), 0.0);
    EXPECT_EQ(at(Side::call, 24.0), 6.0);
    EXPECT_EQ(at(Side::put, 24.0), 0.0);
    EXPECT_EQ(at(Side::call, 36.0), 0.0);
    EXPECT_EQ(at(Side::put, 36.0), 6.0);
}

struct Overflow
{
    const char* cause;
    Contract contract;
    double vol;
};

TEST(Black76Test, OverflowIsNanNeverAWrongNumber)
{
    const std::array<Overflow, 4> cases{{
        {"vol^2 t", {.spot = 1.0, .strike = 1.0, .t = 1.0, .tau = 0.0, .rate = 0.0}, 1e200},
        {"discount infinite", {.spot = 30.0, .strike = 30.0, .t = 1.0, .tau = 50.0, .rate = -1000.0}, 0.3},
        {"discount zero", {.spot = 30.0, .strike = 30.0, .t = 1.0, .tau = 50.0, .rate = 1000.0}, 0.3},
        {"F / K zero", {.spot = 1e-300, .strike = 1e300, .t = 1.0, .tau = 0.0, .rate = 0.0}, 100.0},
    }};
    for (const Overflow& c : cases)
    {
        for (const Side side : {Side::call, Side::put})
        {
            Contract contract = c.contract;
            contract.side = side;
            EXPECT_TRUE(std::isnan(ve::options::price(contract, c.vol))) << c.cause;
            const auto g = ve::options::greeks(contract, c.vol, Step{.dt = one_day, .dtau = one_day});
            for (const double greek : {g.delta, g.gamma, g.vega, g.vega_unit, g.theta, g.rho})
            {
                EXPECT_TRUE(std::isnan(greek)) << c.cause;
            }
        }
    }
}

// Out of or in the money a moment before expiry: d1 is huge but the premium is its limit.
TEST(Black76Test, TinySpreadIsNotRefused)
{
    const auto at = [](Side side, double strike)
    {
        const Contract contract{.side = side, .spot = 30.0, .strike = strike, .t = 1e-8, .tau = 0.0, .rate = 0.0};
        return ve::options::price(contract, 1e-3);
    };
    EXPECT_DOUBLE_EQ(at(Side::call, 36.0), 0.0);
    EXPECT_DOUBLE_EQ(at(Side::put, 36.0), 6.0);
    EXPECT_DOUBLE_EQ(at(Side::call, 24.0), 6.0);
    EXPECT_DOUBLE_EQ(at(Side::put, 24.0), 0.0);
}

TEST(Black76Test, ValidationNamesTheBadField)
{
    const Contract valid{.side = Side::call, .spot = 30.0, .strike = 30.0, .t = 0.5, .tau = 0.7, .rate = 0.1};
    EXPECT_EQ(ve::options::contract_error(valid), nullptr);

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    auto with = [&](auto change)
    {
        Contract contract = valid;
        change(contract);
        return ve::options::contract_error(contract);
    };
    EXPECT_NE(with([](Contract& c) { c.spot = 0.0; }), nullptr);
    EXPECT_NE(with([](Contract& c) { c.strike = -1.0; }), nullptr);
    EXPECT_NE(with([&](Contract& c) { c.t = nan; }), nullptr);
    EXPECT_NE(with([](Contract& c) { c.tau = -1e-300; }), nullptr);
    EXPECT_NE(with([&](Contract& c) { c.rate = inf; }), nullptr);
    EXPECT_NE(with([](Contract& c) { c.side = static_cast<Side>(7); }), nullptr);
    EXPECT_EQ(with([](Contract& c) { c.t = -0.1; }), nullptr);

    EXPECT_NE(ve::options::vol_error(0.0), nullptr);
    EXPECT_NE(ve::options::vol_error(nan), nullptr);
    EXPECT_EQ(ve::options::vol_error(0.2), nullptr);
    EXPECT_NE(ve::options::step_error(Step{.dt = -1.0, .dtau = 0.0}), nullptr);
    EXPECT_NE(ve::options::step_error(Step{.dt = 0.0, .dtau = inf}), nullptr);
    EXPECT_EQ(ve::options::step_error(Step{.dt = 0.0, .dtau = 0.0}), nullptr);
}

}
