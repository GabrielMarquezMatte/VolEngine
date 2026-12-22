#include "options/black76.hpp"
#include "options/implied_vol.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <string>
#include <vector>
#include <volengine/volengine.h>

namespace
{

constexpr double kUntouched = 7.0;
constexpr double kNan = std::numeric_limits<double>::quiet_NaN();

// The columns of a batch of contracts.
struct Batch
{
    std::vector<std::int32_t> side;
    std::vector<double> spot, strike, t, tau, rate;

    void add(std::int32_t s, double k, double years, double r)
    {
        side.push_back(s);
        spot.push_back(30.0);
        strike.push_back(k);
        t.push_back(years);
        tau.push_back(1.45 * years);
        rate.push_back(r);
    }

    std::size_t size() const
    {
        return side.size();
    }

    ve::options::Contract contract(std::size_t i) const
    {
        return ve::options::Contract{.side = static_cast<ve::options::Side>(side[i]), .spot = spot[i],
                                     .strike = strike[i], .t = t[i], .tau = tau[i], .rate = rate[i]};
    }
};

Batch six()
{
    Batch batch;
    for (const std::int32_t side : {VE_OPTION_CALL, VE_OPTION_PUT})
    {
        for (const double strike : {24.0, 30.0, 36.0})
        {
            batch.add(side, strike, 0.5, 0.1375);
        }
    }
    return batch;
}

ve_status price(const Batch& b, const std::vector<double>& vol, std::vector<double>& out)
{
    return ve_option_price(b.size(), b.side.data(), b.spot.data(), b.strike.data(), b.t.data(), b.tau.data(),
                           b.rate.data(), vol.data(), out.data());
}

bool starts_with(const std::string& text, const std::string& prefix)
{
    return text.rfind(prefix, 0) == 0;
}

TEST(CapiOptionPricing, PriceMatchesTheCore)
{
    const Batch batch = six();
    const std::vector<double> vol(batch.size(), 0.35);
    std::vector<double> out(batch.size(), kUntouched);
    ASSERT_EQ(price(batch, vol, out), VE_OK);
    for (std::size_t i = 0; i < batch.size(); ++i)
    {
        EXPECT_EQ(out[i], ve::options::price(batch.contract(i), 0.35));
    }
}

TEST(CapiOptionPricing, GreeksAreGreekMajor)
{
    Batch batch;
    batch.add(VE_OPTION_CALL, 28.0, 0.5, 0.1);
    batch.add(VE_OPTION_PUT, 30.0, 1.0, 0.1);
    batch.add(VE_OPTION_CALL, 33.0, 0.25, 0.1);
    const std::vector<double> vol{0.2, 0.3, 0.4};
    const std::vector<double> dt{1.0 / 252.0, 1.0 / 252.0, 1.0 / 252.0};
    const std::vector<double> dtau{1.0 / 365.25, 3.0 / 365.25, 1.0 / 365.25};
    std::vector<double> out(6 * 3, kUntouched);
    ASSERT_EQ(ve_option_greeks(3, batch.side.data(), batch.spot.data(), batch.strike.data(), batch.t.data(),
                               batch.tau.data(), batch.rate.data(), vol.data(), dt.data(), dtau.data(), out.data()),
              VE_OK);
    for (std::size_t i = 0; i < 3; ++i)
    {
        const auto g = ve::options::greeks(batch.contract(i), vol[i], ve::options::Step{.dt = dt[i], .dtau = dtau[i]});
        EXPECT_EQ(out[VE_GREEK_DELTA * 3 + i], g.delta);
        EXPECT_EQ(out[VE_GREEK_GAMMA * 3 + i], g.gamma);
        EXPECT_EQ(out[VE_GREEK_VEGA * 3 + i], g.vega);
        EXPECT_EQ(out[VE_GREEK_VEGA_UNIT * 3 + i], g.vega_unit);
        EXPECT_EQ(out[VE_GREEK_THETA * 3 + i], g.theta);
        EXPECT_EQ(out[VE_GREEK_RHO * 3 + i], g.rho);
    }
}

TEST(CapiOptionPricing, ImpliedVolReturnsVolVegaAndReason)
{
    Batch batch;
    for (int i = 0; i < 5; ++i)
    {
        batch.add(VE_OPTION_CALL, 28.0, 0.5, 0.1);
    }
    batch.t[1] = 0.0;
    const auto contract = batch.contract(0);
    const double d = ve::options::discount(contract);
    const double floor = d * ve::options::payoff(ve::options::Side::call, 30.0 / d, 28.0);
    const std::vector<double> premium{ve::options::price(contract, 0.3), 1.0, floor - 1e-6, 30.0, floor + 1e-12};
    std::vector<double> vol(5, kUntouched);
    std::vector<double> vega(5, kUntouched);
    std::vector<std::int32_t> reason(5, 99);
    ASSERT_EQ(ve_option_implied_vol(5, batch.side.data(), batch.spot.data(), batch.strike.data(), batch.t.data(),
                                    batch.tau.data(), batch.rate.data(), premium.data(), 0.001, 5.0, vol.data(),
                                    vega.data(), reason.data()),
              VE_OK);
    EXPECT_EQ(reason, (std::vector<std::int32_t>{VE_IV_OK, VE_IV_EXPIRED, VE_IV_BELOW_INTRINSIC, VE_IV_ABOVE_BOUND,
                                                 VE_IV_NO_CONVERGENCE}));
    EXPECT_NEAR(vol[0], 0.3, 1e-10);
    EXPECT_EQ(vega[0], ve::options::vega_unit(contract, vol[0]));
    for (std::size_t i = 1; i < 5; ++i)
    {
        EXPECT_TRUE(std::isnan(vol[i]));
        EXPECT_TRUE(std::isnan(vega[i]));
    }
}

TEST(CapiOptionPricing, ErrorNamesTheIndexAndWritesNothing)
{
    Batch batch;
    for (int i = 0; i < 1000; ++i)
    {
        batch.add(i % 2, 25.0 + (0.01 * i), 0.5, 0.1);
    }
    batch.spot[500] = 0.0;
    const std::vector<double> vol(1000, 0.3);
    std::vector<double> out(1000, kUntouched);
    EXPECT_EQ(price(batch, vol, out), VE_INVALID_ARGUMENT);
    EXPECT_TRUE(starts_with(ve_last_error(), "option 500:")) << ve_last_error();
    EXPECT_TRUE(std::ranges::all_of(out, [](double v) { return v == kUntouched; }));
}

ve_status greeks(const Batch& b, const std::vector<double>& vol, std::vector<double>& out)
{
    const std::vector<double> step(b.size(), 1.0 / 252.0);
    return ve_option_greeks(b.size(), b.side.data(), b.spot.data(), b.strike.data(), b.t.data(), b.tau.data(),
                            b.rate.data(), vol.data(), step.data(), step.data(), out.data());
}

void expect_option_3_refused(ve_status status, const std::vector<double>& out)
{
    EXPECT_EQ(status, VE_INVALID_ARGUMENT);
    EXPECT_EQ(std::string(ve_last_error()), "option 3: the result is not finite (an input overflows)");
    EXPECT_TRUE(std::ranges::all_of(out, [](double v) { return v == kUntouched; }));
}

TEST(CapiOptionPricing, OverflowNamesTheOptionAndWritesNothing)
{
    const std::vector<double> usual(6, 0.35);
    std::vector<double> prices(6, kUntouched);
    std::vector<double> all(6 * 6, kUntouched);

    Batch discount = six();
    discount.rate[3] = -1000.0;
    discount.tau[3] = 50.0;
    expect_option_3_refused(price(discount, usual, prices), prices);
    expect_option_3_refused(greeks(discount, usual, all), all);

    std::vector<double> huge = usual;
    huge[3] = 1e200;
    expect_option_3_refused(price(six(), huge, prices), prices);
    expect_option_3_refused(greeks(six(), huge, all), all);
}

// Only gamma overflows here, so the premium is still a number.
TEST(CapiOptionPricing, OneGreekThatOverflowsRefusesTheCall)
{
    Batch batch = six();
    batch.spot[3] = 1e-300;
    batch.strike[3] = 1e-300;
    batch.t[3] = 1e-20;
    batch.tau[3] = 0.0;
    batch.rate[3] = 0.0;
    const std::vector<double> vol(6, 0.35);
    std::vector<double> all(6 * 6, kUntouched);
    expect_option_3_refused(greeks(batch, vol, all), all);
    std::vector<double> prices(6, kUntouched);
    EXPECT_EQ(price(batch, vol, prices), VE_OK);
}

TEST(CapiOptionPricing, VanishingSpreadPricesButHasNoGreeks)
{
    Batch batch;
    batch.add(VE_OPTION_CALL, 30.0, 1e-300, 0.0);
    const std::vector<double> vol{1e-300};
    std::vector<double> out(1, kUntouched);
    EXPECT_EQ(price(batch, vol, out), VE_OK) << ve_last_error();
    EXPECT_EQ(out[0], 0.0);
    std::vector<double> all(6, kUntouched);
    EXPECT_EQ(greeks(batch, vol, all), VE_INVALID_ARGUMENT);
}

TEST(CapiOptionPricing, ExpiredPutWithAVanishingDiscountIsZero)
{
    Batch batch;
    batch.add(VE_OPTION_PUT, 36.0, 0.0, 1000.0);
    batch.tau[0] = 50.0;
    std::vector<double> out(1, kUntouched);
    EXPECT_EQ(price(batch, {0.35}, out), VE_OK) << ve_last_error();
    EXPECT_EQ(out[0], 0.0);
}

TEST(CapiOptionPricing, ExpiredPutWithAnInfiniteDiscountIsRefused)
{
    Batch batch;
    batch.add(VE_OPTION_PUT, 36.0, 0.0, -1000.0);
    batch.tau[0] = 50.0;
    std::vector<double> out(1, kUntouched);
    EXPECT_EQ(price(batch, {0.35}, out), VE_INVALID_ARGUMENT);
    EXPECT_EQ(out[0], kUntouched);
}

TEST(CapiOptionPricing, ImpliedVolKeepsTheColumnBesideAnOverflow)
{
    Batch batch = six();
    std::vector<double> premium(6, 0.0);
    ASSERT_EQ(price(batch, std::vector<double>(6, 0.35), premium), VE_OK);
    batch.rate[3] = -1000.0;
    batch.tau[3] = 50.0;
    std::vector<double> vol(6, kUntouched);
    std::vector<double> vega(6, kUntouched);
    std::vector<std::int32_t> reason(6, 99);
    ASSERT_EQ(ve_option_implied_vol(6, batch.side.data(), batch.spot.data(), batch.strike.data(), batch.t.data(),
                                    batch.tau.data(), batch.rate.data(), premium.data(), 0.001, 5.0, vol.data(),
                                    vega.data(), reason.data()),
              VE_OK);
    EXPECT_NE(reason[3], VE_IV_OK);
    EXPECT_TRUE(std::isnan(vol[3]));
    for (const std::size_t i : {0, 1, 2, 4, 5})
    {
        EXPECT_EQ(reason[i], VE_IV_OK) << i;
        EXPECT_NEAR(vol[i], 0.35, 1e-9) << i;
    }
}

TEST(CapiOptionPricing, GreeksRefuseExpiredAndNegativeSteps)
{
    Batch batch;
    batch.add(VE_OPTION_CALL, 30.0, 0.0, 0.1);
    const double vol = 0.3;
    double dt = 1.0 / 252.0;
    double dtau = 0.01;
    std::vector<double> out(6, kUntouched);
    EXPECT_EQ(ve_option_greeks(1, batch.side.data(), batch.spot.data(), batch.strike.data(), batch.t.data(),
                               batch.tau.data(), batch.rate.data(), &vol, &dt, &dtau, out.data()),
              VE_INVALID_ARGUMENT);
    EXPECT_TRUE(starts_with(ve_last_error(), "option 0:")) << ve_last_error();
    batch.t[0] = 0.5;
    dtau = -1.0;
    EXPECT_EQ(ve_option_greeks(1, batch.side.data(), batch.spot.data(), batch.strike.data(), batch.t.data(),
                               batch.tau.data(), batch.rate.data(), &vol, &dt, &dtau, out.data()),
              VE_INVALID_ARGUMENT);
    EXPECT_TRUE(std::ranges::all_of(out, [](double v) { return v == kUntouched; }));
}

TEST(CapiOptionPricing, ImpliedVolRefusesBadPremiumOrBracket)
{
    Batch batch;
    batch.add(VE_OPTION_CALL, 30.0, 0.5, 0.1);
    double vol = kUntouched;
    double vega = kUntouched;
    std::int32_t reason = 99;
    auto solve = [&](double premium, double low, double high)
    {
        return ve_option_implied_vol(1, batch.side.data(), batch.spot.data(), batch.strike.data(), batch.t.data(),
                                     batch.tau.data(), batch.rate.data(), &premium, low, high, &vol, &vega, &reason);
    };
    EXPECT_EQ(solve(kNan, 0.001, 5.0), VE_INVALID_ARGUMENT);
    EXPECT_EQ(solve(2.0, 0.0, 5.0), VE_INVALID_ARGUMENT);
    EXPECT_EQ(solve(2.0, 1.0, 0.5), VE_INVALID_ARGUMENT);
    EXPECT_EQ(vol, kUntouched);
    EXPECT_EQ(reason, 99);
}

TEST(CapiOptionPricing, EmptyBatchIsFine)
{
    EXPECT_EQ(ve_option_price(0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr), VE_OK);
    EXPECT_EQ(ve_option_greeks(0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                               nullptr),
              VE_OK);
    EXPECT_EQ(ve_option_implied_vol(0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0.001, 5.0,
                                    nullptr, nullptr, nullptr),
              VE_OK);
}

TEST(CapiOptionPricing, NullArraysAreRefused)
{
    Batch batch;
    batch.add(VE_OPTION_CALL, 30.0, 0.5, 0.1);
    const double vol = 0.3;
    double out = kUntouched;
    EXPECT_EQ(ve_option_price(1, batch.side.data(), batch.spot.data(), nullptr, batch.t.data(), batch.tau.data(),
                              batch.rate.data(), &vol, &out),
              VE_INVALID_ARGUMENT);
    EXPECT_EQ(ve_option_price(1, batch.side.data(), batch.spot.data(), batch.strike.data(), batch.t.data(),
                              batch.tau.data(), batch.rate.data(), &vol, nullptr),
              VE_INVALID_ARGUMENT);
    EXPECT_EQ(out, kUntouched);
}

TEST(CapiOptionPricing, UnknownSideIsRefused)
{
    Batch batch;
    batch.add(2, 30.0, 0.5, 0.1);
    const std::vector<double> vol{0.3};
    std::vector<double> out{kUntouched};
    EXPECT_EQ(price(batch, vol, out), VE_INVALID_ARGUMENT);
    EXPECT_TRUE(starts_with(ve_last_error(), "option 0:")) << ve_last_error();
}

}
