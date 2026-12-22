#include "options/admission.hpp"
#include "options/black76.hpp"

#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <optional>

namespace
{

using ve::options::AdmissionRules;
using ve::options::Quote;
using ve::options::Side;

constexpr double forward = 30.0;
constexpr double tight = 0.10;

// DataPanel's SurfaceKernelTests row: 91 calendar days, t = 63 / 252 = 0.25, mid 1.25, vol 0.30, vega 0.06.
Quote row(Side side, double strike)
{
    return Quote{.side = side, .strike = strike, .forward = forward, .t = 0.25, .days = 91.0, .mid = 1.25,
                 .spread = tight, .vol = 0.30, .vega = 0.06};
}

double call_delta(double strike)
{
    const double d1 = (std::log(forward / strike) + (0.15 * 0.15 / 2.0)) / 0.15;
    return 0.5 * std::erfc(-d1 / std::numbers::sqrt2);
}

std::optional<double> admit(const Quote& quote)
{
    return ve::options::admit(quote, AdmissionRules{});
}

TEST(AdmissionTest, AdmitKeepsOnlyOutOfTheMoney)
{
    const auto call = admit(row(Side::call, 32.0));
    ASSERT_TRUE(call.has_value());
    EXPECT_NEAR(*call, call_delta(32.0), 1e-12);
    EXPECT_NEAR(*call, 0.3612, 1e-4);
    const auto at_the_forward = admit(row(Side::call, 30.0));
    ASSERT_TRUE(at_the_forward.has_value());
    EXPECT_NEAR(*at_the_forward, call_delta(30.0), 1e-12);
    const auto put = admit(row(Side::put, 28.0));
    ASSERT_TRUE(put.has_value());
    EXPECT_NEAR(*put, call_delta(28.0), 1e-12);
    EXPECT_GT(*put, 0.5);

    EXPECT_FALSE(admit(row(Side::call, 28.0)).has_value());
    EXPECT_FALSE(admit(row(Side::put, 32.0)).has_value());
    EXPECT_FALSE(admit(row(Side::put, 30.0)).has_value());
}

TEST(AdmissionTest, AdmitDropsShortCheapAndUnpricedRows)
{
    const Quote base = row(Side::call, 32.0);
    auto with = [&](auto change)
    {
        Quote quote = base;
        change(quote);
        return admit(quote).has_value();
    };
    EXPECT_TRUE(with([](Quote& q) { q.days = 7.0; }));
    EXPECT_FALSE(with([](Quote& q) { q.days = 6.0; }));
    EXPECT_TRUE(with([](Quote& q) { q.mid = 0.01; q.spread = 0.005; }));
    EXPECT_FALSE(with([](Quote& q) { q.mid = 0.009; }));
    EXPECT_FALSE(with([](Quote& q) { q.vol = 10.0; }));
    EXPECT_FALSE(with([](Quote& q) { q.vega = std::numeric_limits<double>::infinity(); }));
    EXPECT_FALSE(with([](Quote& q) { q.vega = 0.0; }));
    EXPECT_FALSE(with([](Quote& q) { q.t = 0.0; }));
}

TEST(AdmissionTest, AdmitKeepsOnlyMidsOfTightOffers)
{
    Quote quote = row(Side::call, 32.0);
    quote.spread = 0.625;
    EXPECT_TRUE(admit(quote).has_value());
    quote.spread = 0.626;
    EXPECT_FALSE(admit(quote).has_value());
    quote.spread = 0.0;
    EXPECT_TRUE(admit(quote).has_value());
}

TEST(AdmissionTest, OutOfTheMoneyAgainstForwardNotSpot)
{
    Quote quote = row(Side::call, 30.5);
    quote.forward = 31.0;
    EXPECT_FALSE(admit(quote).has_value());
    quote.strike = 31.0;
    EXPECT_TRUE(admit(quote).has_value());
    quote.side = Side::put;
    quote.strike = 30.5;
    EXPECT_TRUE(admit(quote).has_value());
}

TEST(AdmissionTest, BoundariesAreInclusive)
{
    const Quote base = row(Side::call, 32.0);
    auto with = [&](auto change)
    {
        Quote quote = base;
        change(quote);
        return admit(quote).has_value();
    };
    EXPECT_TRUE(with([](Quote& q) { q.mid = 0.01; q.spread = 0.0; }));
    EXPECT_TRUE(with([](Quote& q) { q.spread = 0.5 * q.mid; }));
    EXPECT_TRUE(with([](Quote& q) { q.days = 7.0; }));
    EXPECT_TRUE(with([](Quote& q) { q.vol = 0.001; }));
    EXPECT_TRUE(with([](Quote& q) { q.vol = 5.0; }));
    EXPECT_FALSE(with([](Quote& q) { q.mid = 0.0099; }));
    EXPECT_FALSE(with([](Quote& q) { q.spread = -1e-15; }));
    EXPECT_FALSE(with([](Quote& q) { q.days = 6.999; }));
    EXPECT_FALSE(with([](Quote& q) { q.t = 0.0; }));
}

TEST(AdmissionTest, NonFiniteFieldsRefuse)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const Quote base = row(Side::call, 32.0);
    auto with = [&](auto change)
    {
        Quote quote = base;
        change(quote);
        return admit(quote).has_value();
    };
    EXPECT_FALSE(with([&](Quote& q) { q.spread = nan; }));
    EXPECT_FALSE(with([&](Quote& q) { q.vol = inf; }));
    EXPECT_FALSE(with([&](Quote& q) { q.vega = nan; }));
    EXPECT_FALSE(with([&](Quote& q) { q.mid = nan; }));
    EXPECT_FALSE(with([&](Quote& q) { q.t = nan; }));
    EXPECT_FALSE(with([&](Quote& q) { q.days = nan; }));
    EXPECT_FALSE(with([](Quote& q) { q.strike = 0.0; }));
    EXPECT_FALSE(with([&](Quote& q) { q.strike = nan; }));
}

TEST(AdmissionTest, DeltaIsTheForwardCallDeltaForBothSides)
{
    const Quote put = row(Side::put, 27.0);
    const auto delta = admit(put);
    ASSERT_TRUE(delta.has_value());
    const double d1 = ve::options::d1_of(put.forward, put.strike, put.vol * std::sqrt(put.t));
    EXPECT_EQ(*delta, 0.5 * std::erfc(-d1 / std::numbers::sqrt2));
    EXPECT_GT(*delta, 0.0);
    EXPECT_LT(*delta, 1.0);
}

// K = F and vol sqrt(t) underflowing to 0: d1 is 0 / 0.
TEST(AdmissionTest, UndefinedDeltaRefusesTheQuote)
{
    AdmissionRules rules;
    rules.bracket.low = 1e-300;
    Quote quote = row(Side::call, forward);
    quote.vol = 1e-300;
    quote.t = 1e-300;
    EXPECT_FALSE(ve::options::admit(quote, rules).has_value());
}

TEST(AdmissionTest, UnknownSideRefuses)
{
    Quote quote = row(Side::put, 28.0);
    ASSERT_TRUE(admit(quote).has_value());
    quote.side = static_cast<Side>(7);
    EXPECT_FALSE(admit(quote).has_value());
    quote.strike = 32.0;
    EXPECT_FALSE(admit(quote).has_value());
}

TEST(AdmissionTest, ForwardValidation)
{
    EXPECT_NE(ve::options::forward_error(0.0), nullptr);
    EXPECT_NE(ve::options::forward_error(-1.0), nullptr);
    EXPECT_NE(ve::options::forward_error(std::numeric_limits<double>::quiet_NaN()), nullptr);
    EXPECT_NE(ve::options::forward_error(std::numeric_limits<double>::infinity()), nullptr);
    EXPECT_EQ(ve::options::forward_error(30.0), nullptr);
}

TEST(AdmissionTest, LimitsValidation)
{
    EXPECT_EQ(ve::options::admission_limits_error(ve::options::AdmissionLimits{}), nullptr);
    EXPECT_NE(ve::options::admission_limits_error(
                  ve::options::AdmissionLimits{.min_premium = std::numeric_limits<double>::quiet_NaN()}),
              nullptr);
    EXPECT_NE(ve::options::admission_limits_error(ve::options::AdmissionLimits{.max_relative_spread = -0.1}), nullptr);
    EXPECT_NE(ve::options::admission_limits_error(ve::options::AdmissionLimits{.min_days = -1.0}), nullptr);
}

}
