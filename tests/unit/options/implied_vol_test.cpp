#include "options/black76.hpp"
#include "options/implied_vol.hpp"

#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>

namespace
{

using ve::options::Bracket;
using ve::options::Contract;
using ve::options::IvReason;
using ve::options::Side;

Contract hull(Side side, double spot, double strike, double rate, double years)
{
    return Contract{.side = side, .spot = spot, .strike = strike, .t = years, .tau = years, .rate = rate};
}

double floor_of(const Contract& contract)
{
    const double d = ve::options::discount(contract);
    return d * ve::options::payoff(contract.side, contract.spot / d, contract.strike);
}

void expect_refused(const ve::options::ImpliedVol& solved, IvReason reason)
{
    EXPECT_EQ(solved.reason, reason);
    EXPECT_TRUE(std::isnan(solved.vol));
    EXPECT_TRUE(std::isnan(solved.vega_unit));
}

TEST(ImpliedVolTest, RoundTrips)
{
    int solved_count = 0;
    for (const Side side : {Side::call, Side::put})
    {
        for (const double strike : {15.0, 24.0, 30.0, 36.0, 60.0})
        {
            for (const double t : {7.0 / 252.0, 0.5, 2.0})
            {
                for (const double vol : {0.05, 0.3, 1.2})
                {
                    const Contract contract{.side = side, .spot = 30.0, .strike = strike, .t = t, .tau = 1.45 * t,
                                            .rate = 0.1375};
                    const double premium = ve::options::price(contract, vol);
                    const double time_value = premium - floor_of(contract);
                    const auto solved = ve::options::implied_vol(contract, premium, Bracket{});
                    const double scale = std::max(contract.spot, ve::options::discount(contract) * strike);
                    const bool well_posed = time_value >= 1e-6 * scale
                                         && ve::options::vega_unit(contract, vol) >= 1e-3 * premium;
                    if (!well_posed)
                    {
                        continue;
                    }
                    ASSERT_EQ(solved.reason, IvReason::ok) << strike << " " << t << " " << vol;
                    ++solved_count;
                    EXPECT_LE(std::abs(ve::options::price(contract, solved.vol) - premium), 1e-12 * premium);
                    EXPECT_NEAR(solved.vol, vol, 1e-9);
                    EXPECT_EQ(solved.vega_unit, ve::options::vega_unit(contract, solved.vol));
                }
            }
        }
    }
    EXPECT_GE(solved_count, 40);
}

TEST(ImpliedVolTest, NegativeRateRoundTrips)
{
    for (const Side side : {Side::call, Side::put})
    {
        const Contract contract = hull(side, 30.0, 29.5, -0.02, 1.0);
        const double premium = ve::options::price(contract, 0.3);
        const auto solved = ve::options::implied_vol(contract, premium, Bracket{});
        ASSERT_EQ(solved.reason, IvReason::ok);
        EXPECT_NEAR(solved.vol, 0.3, 1e-10);
    }
    const Contract put = hull(Side::put, 30.0, 29.5, -0.02, 1.0);
    const double ceiling = ve::options::discount(put) * put.strike;
    ASSERT_GT(ceiling, put.strike);
    const auto above_strike = ve::options::implied_vol(put, put.strike + (ceiling - put.strike) / 2.0, Bracket{});
    EXPECT_NE(above_strike.reason, IvReason::above_bound);
}

TEST(ImpliedVolTest, ReasonsInOrder)
{
    const Contract call = hull(Side::call, 42.0, 40.0, 0.10, 0.5);
    const double floor = floor_of(call);
    Contract expired = call;
    expired.t = 0.0;
    expect_refused(ve::options::implied_vol(expired, 4.0, Bracket{}), IvReason::expired);
    expect_refused(ve::options::implied_vol(call, floor - 1e-9, Bracket{}), IvReason::below_intrinsic);
    expect_refused(ve::options::implied_vol(call, call.spot, Bracket{}), IvReason::above_bound);
    expect_refused(ve::options::implied_vol(call, floor + 1e-12, Bracket{}), IvReason::no_convergence);
}

TEST(ImpliedVolTest, TimeValueLostToRoundingPinsNoVol)
{
    const Contract call = hull(Side::call, 100.0, 1.0, 0.10, 0.01);
    const double premium = floor_of(call) + 0.5e-9 * call.spot;
    expect_refused(ve::options::implied_vol(call, premium, Bracket{}), IvReason::no_convergence);
}

TEST(ImpliedVolTest, PremiumOutsideTheBracketPinsNoVol)
{
    const Contract call = hull(Side::call, 42.0, 50.0, 0.10, 0.5);
    expect_refused(ve::options::implied_vol(call, ve::options::price(call, 6.0), Bracket{}), IvReason::no_convergence);
    const Contract at_the_money = hull(Side::call, 42.0, 42.0, 0.0, 0.5);
    expect_refused(ve::options::implied_vol(at_the_money, ve::options::price(at_the_money, 0.0005), Bracket{}),
                   IvReason::no_convergence);
}

TEST(ImpliedVolTest, CustomBracketIsHonoured)
{
    const Contract call = hull(Side::call, 42.0, 45.0, 0.10, 0.5);
    const Bracket narrow{.low = 0.1, .high = 0.5};
    const auto inside = ve::options::implied_vol(call, ve::options::price(call, 0.3), narrow);
    ASSERT_EQ(inside.reason, IvReason::ok);
    EXPECT_NEAR(inside.vol, 0.3, 1e-10);
    expect_refused(ve::options::implied_vol(call, ve::options::price(call, 0.6), narrow), IvReason::no_convergence);
}

TEST(ImpliedVolTest, PremiumValidation)
{
    EXPECT_NE(ve::options::premium_error(std::numeric_limits<double>::quiet_NaN()), nullptr);
    EXPECT_NE(ve::options::premium_error(std::numeric_limits<double>::infinity()), nullptr);
    EXPECT_NE(ve::options::premium_error(-std::numeric_limits<double>::infinity()), nullptr);
    EXPECT_EQ(ve::options::premium_error(0.0), nullptr);
    EXPECT_EQ(ve::options::premium_error(-1.0), nullptr);
}

TEST(ImpliedVolTest, BracketValidation)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_NE(ve::options::bracket_error(Bracket{.low = 0.0, .high = 1.0}), nullptr);
    EXPECT_NE(ve::options::bracket_error(Bracket{.low = 0.5, .high = 0.5}), nullptr);
    EXPECT_NE(ve::options::bracket_error(Bracket{.low = 1.0, .high = 0.5}), nullptr);
    EXPECT_NE(ve::options::bracket_error(Bracket{.low = nan, .high = 1.0}), nullptr);
    EXPECT_NE(ve::options::bracket_error(Bracket{.low = 0.1, .high = inf}), nullptr);
    EXPECT_EQ(ve::options::bracket_error(Bracket{}), nullptr);
}

}
