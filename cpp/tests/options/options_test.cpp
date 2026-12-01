#include <algorithm>
#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <string>
#include <vector>
#include <volengine/volengine.hpp>

namespace
{

using ve::options::Side;

// Hull: S = 42, K = 40, r = 0.10, t = tau = 0.5; a call and a put.
struct Hull
{
    std::vector<Side> side{Side::call, Side::put};
    std::vector<double> spot{42.0, 42.0};
    std::vector<double> strike{40.0, 40.0};
    std::vector<double> t{0.5, 0.5};
    std::vector<double> tau{0.5, 0.5};
    std::vector<double> rate{0.1, 0.1};

    ve::options::Contracts contracts() const
    {
        return ve::options::Contracts{.side = side, .spot = spot, .strike = strike, .t = t, .tau = tau, .rate = rate};
    }
};

TEST(Options, PriceMatchesHull)
{
    const Hull hull;
    const std::vector<double> vol{0.2, 0.2};
    const auto prices = ve::options::price(hull.contracts(), vol).value();
    EXPECT_NEAR(prices[0], 4.76, 0.005);
    EXPECT_NEAR(prices[1], 0.81, 0.005);
}

TEST(Options, GreeksAreUnpacked)
{
    const Hull hull;
    const std::vector<double> vol{0.2, 0.2};
    const std::vector<double> dt{1.0 / 252.0, 1.0 / 252.0};
    const std::vector<double> dtau{1.0 / 365.0, 1.0 / 365.0};
    const auto greeks = ve::options::greeks(hull.contracts(), vol, dt, dtau).value();
    ASSERT_EQ(greeks.delta.size(), 2U);
    EXPECT_GT(greeks.delta[0], 0.0);
    EXPECT_LT(greeks.delta[1], 0.0);
    EXPECT_NEAR(greeks.vega_unit[0], 100.0 * greeks.vega[0], 1e-12);
    EXPECT_EQ(greeks.gamma[0], greeks.gamma[1]);
}

TEST(Options, ImpliedVolRoundTrips)
{
    const Hull hull;
    const std::vector<double> vol{0.25, 0.35};
    const auto prices = ve::options::price(hull.contracts(), vol).value();
    const auto solved = ve::options::implied_vol(hull.contracts(), prices).value();
    EXPECT_EQ(solved.reason, (std::vector{ve::options::IvReason::ok, ve::options::IvReason::ok}));
    EXPECT_NEAR(solved.vol[0], 0.25, 1e-10);
    EXPECT_NEAR(solved.vol[1], 0.35, 1e-10);
    EXPECT_GT(solved.vega_unit[0], 0.0);
}

TEST(Options, ErrorNamesTheOption)
{
    Hull hull;
    hull.spot[1] = 0.0;
    const std::vector<double> vol{0.2, 0.2};
    const auto prices = ve::options::price(hull.contracts(), vol);
    ASSERT_FALSE(prices.has_value());
    EXPECT_EQ(prices.error().status, ve::Status::invalid_argument);
    EXPECT_EQ(prices.error().message.rfind("option 1:", 0), 0U) << prices.error().message;
}

TEST(Options, MismatchedLengthsAreRefused)
{
    Hull hull;
    hull.rate.pop_back();
    const std::vector<double> vol{0.2, 0.2};
    const auto prices = ve::options::price(hull.contracts(), vol);
    ASSERT_FALSE(prices.has_value());
    EXPECT_EQ(prices.error().status, ve::Status::invalid_argument);
    const std::vector<double> short_vol{0.2};
    EXPECT_FALSE(ve::options::price(Hull{}.contracts(), short_vol).has_value());
}

// DataPanel's SurfaceKernelTests rows: forward 30, t = 0.25, 91 days, mid 1.25, spread 0.10, vol 0.30, vega 0.06.
TEST(Options, AdmitTheDataPanelRows)
{
    const std::vector<Side> side{Side::call, Side::call, Side::put};
    const std::vector<double> strike{32.0, 28.0, 28.0};
    const std::vector<double> forward(3, 30.0), t(3, 0.25), days(3, 91.0), mid(3, 1.25), spread(3, 0.10),
        vol(3, 0.30), vega(3, 0.06);
    const auto admission = ve::options::admit(ve::options::Quotes{.side = side, .strike = strike, .forward = forward,
                                                                  .t = t, .days = days, .mid = mid, .spread = spread,
                                                                  .vol = vol, .vega = vega})
                               .value();
    EXPECT_EQ(admission.admitted, (std::vector<bool>{true, false, true}));
    EXPECT_NEAR(admission.call_delta[0], 0.3612, 1e-4);
    EXPECT_TRUE(std::isnan(admission.call_delta[1]));
}

TEST(Options, EmptySurfaceIsNull)
{
    const auto surface = ve::options::fit_surface(ve::options::KernelInputs{}).value();
    EXPECT_EQ(surface.tenor_days.size(), 8U);
    EXPECT_EQ(surface.deltas.size(), 17U);
    ASSERT_EQ(surface.vol.size(), 8U * 17U);
    EXPECT_TRUE(std::ranges::all_of(surface.vol, [](double v) { return std::isnan(v); }));
    EXPECT_TRUE(std::ranges::all_of(surface.option_counts, [](std::size_t c) { return c == 0; }));
    EXPECT_EQ(surface.atm.size(), 8U);
}

TEST(Options, SurfaceOfThreeInputs)
{
    const std::vector<double> days{30, 30, 60}, delta{0.50, 0.55, 0.50}, vol{0.20, 0.40, 0.60}, vega{1.0, 3.0, 2.0};
    const std::vector<std::int64_t> expiry{30, 30, 60};
    const ve::options::SurfaceOptions options{.tenor_bandwidth = 0.05, .delta_bandwidth = 0.005};
    const auto surface = ve::options::fit_surface(
                             ve::options::KernelInputs{.days = days, .call_delta = delta, .vol = vol, .vega = vega,
                                                       .expiry = expiry},
                             options)
                             .value();
    const std::size_t point = 0 * 17 + 8; // tenor 30, delta 0.50
    const double neighbour = std::exp(-0.25);
    const double far_tenor = std::exp(-std::log(2.0) * std::log(2.0) / 0.1);
    EXPECT_NEAR(surface.coverage[point], 1.0 + neighbour + far_tenor, 1e-12);
    EXPECT_EQ(surface.option_counts[point], 2U);
    EXPECT_EQ(surface.expiry_counts[point], 1U);
}

TEST(Options, BadSurfaceOptionsAreRefused)
{
    const ve::options::SurfaceOptions options{.low = 0.0};
    const auto surface = ve::options::fit_surface(ve::options::KernelInputs{}, options);
    ASSERT_FALSE(surface.has_value());
    EXPECT_EQ(surface.error().status, ve::Status::invalid_argument);
}

}
