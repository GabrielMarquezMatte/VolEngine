#include "options/surface.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <gtest/gtest.h>
#include <limits>
#include <vector>

namespace
{

using ve::options::KernelColumns;
using ve::options::KernelSettings;
using ve::options::Surface;

// Owned columns of the kernel inputs; expiry ids are the days to expiry, as DataPanel's day numbers from one session.
struct Chain
{
    std::vector<double> days;
    std::vector<double> call_delta;
    std::vector<double> vol;
    std::vector<double> vega;
    std::vector<std::int64_t> expiry;

    void add(double day_count, double delta, double sigma, double weight)
    {
        days.push_back(day_count);
        call_delta.push_back(delta);
        vol.push_back(sigma);
        vega.push_back(weight);
        expiry.push_back(static_cast<std::int64_t>(day_count));
    }

    KernelColumns columns() const
    {
        return KernelColumns{.days = days, .call_delta = call_delta, .vol = vol, .vega = vega, .expiry = expiry};
    }
};

// Inputs at every call delta from 0.10 to 0.90 by 0.05 on each expiry, with vol smile(delta).
Chain chain(const std::vector<int>& expiry_days, const std::function<double(double)>& smile)
{
    Chain inputs;
    for (const int days : expiry_days)
    {
        for (int step = 2; step <= 18; ++step)
        {
            const double delta = step / 20.0;
            const double vega = 0.02 + (0.1 * delta * (1.0 - delta)) + (days / 1000.0);
            inputs.add(days, delta, smile(delta), vega);
        }
    }
    return inputs;
}

// DataPanel's test bandwidths.
KernelSettings narrow(double min_coverage = 0.5)
{
    KernelSettings settings;
    settings.tenor_bandwidth = 0.05;
    settings.delta_bandwidth = 0.005;
    settings.min_coverage = min_coverage;
    return settings;
}

const std::vector<int> expiry_days{25, 55, 95};

std::size_t index_of(const KernelSettings& settings, double tenor, double delta)
{
    const auto row = std::ranges::find(settings.tenor_days, tenor) - settings.tenor_days.begin();
    const auto column = std::ranges::find_if(settings.deltas, [&](double d) { return std::abs(d - delta) < 1e-9; })
                      - settings.deltas.begin();
    return static_cast<std::size_t>(row) * settings.deltas.size() + static_cast<std::size_t>(column);
}

std::size_t tenor_index(const KernelSettings& settings, double tenor)
{
    return static_cast<std::size_t>(std::ranges::find(settings.tenor_days, tenor) - settings.tenor_days.begin());
}

TEST(SurfaceTest, GridIsEveryTenorByEveryDelta)
{
    const KernelSettings settings = narrow();
    const Chain inputs = chain(expiry_days, [](double) { return 0.25; });
    const Surface surface = ve::options::fit_surface(inputs.columns(), settings);
    EXPECT_EQ(settings.tenor_days, (std::vector<double>{30, 60, 91, 122, 152, 182, 273, 365}));
    ASSERT_EQ(settings.deltas.size(), 17U);
    EXPECT_NEAR(settings.deltas.front(), 0.10, 1e-12);
    EXPECT_NEAR(settings.deltas.back(), 0.90, 1e-12);
    EXPECT_EQ(surface.vol.size(), 8U * 17U);
    EXPECT_EQ(surface.coverage.size(), 8U * 17U);
    EXPECT_EQ(surface.options.size(), 8U * 17U);
    EXPECT_EQ(surface.expiries.size(), 8U * 17U);
    EXPECT_EQ(surface.atm.size(), 8U);
}

TEST(SurfaceTest, FlatVolGivesFlatGrid)
{
    const KernelSettings settings = narrow();
    const Chain flat = chain(expiry_days, [](double) { return 0.25; });
    const Surface surface = ve::options::fit_surface(flat.columns(), settings);
    int covered = 0;
    for (const double vol : surface.vol)
    {
        if (std::isnan(vol))
        {
            continue;
        }
        ++covered;
        EXPECT_NEAR(vol, 0.25, 1e-12);
    }
    EXPECT_GT(covered, 0);
    for (const double tenor : {30.0, 60.0, 91.0})
    {
        const std::size_t row = tenor_index(settings, tenor);
        EXPECT_NEAR(surface.atm[row], 0.25, 1e-12);
        EXPECT_NEAR(surface.rr25[row], 0.0, 1e-12);
        EXPECT_NEAR(surface.bf25[row], 0.0, 1e-12);
    }
    EXPECT_EQ(surface.expiries[index_of(settings, 60, 0.50)], 2U);
    EXPECT_EQ(surface.expiries[index_of(settings, 122, 0.50)], 1U);
}

TEST(SurfaceTest, InputOrderDoesNotChangeTheSurface)
{
    const KernelSettings settings = narrow();
    const Chain sorted = chain({25, 25, 55, 95, 95}, [](double delta) { return 0.30 + (0.10 * (delta - 0.5)); });
    std::vector<std::size_t> order(sorted.days.size());
    for (std::size_t i = 0; i < order.size(); ++i)
    {
        order[i] = (i * 37) % order.size();
    }
    Chain shuffled;
    for (const std::size_t i : order)
    {
        shuffled.add(sorted.days[i], sorted.call_delta[i], sorted.vol[i], sorted.vega[i]);
    }
    const Surface first = ve::options::fit_surface(sorted.columns(), settings);
    const Surface again = ve::options::fit_surface(shuffled.columns(), settings);
    EXPECT_EQ(first.options, again.options);
    EXPECT_EQ(first.expiries, again.expiries);
    for (std::size_t i = 0; i < first.vol.size(); ++i)
    {
        EXPECT_NEAR(first.coverage[i], again.coverage[i], 1e-12);
        EXPECT_EQ(std::isnan(first.vol[i]), std::isnan(again.vol[i]));
        if (!std::isnan(first.vol[i]))
        {
            EXPECT_NEAR(first.vol[i], again.vol[i], 1e-15 * first.vol[i]);
        }
    }
}

TEST(SurfaceTest, LinearSkewIsRecovered)
{
    const KernelSettings settings = narrow();
    const Surface falling = ve::options::fit_surface(
        chain(expiry_days, [](double delta) { return 0.30 - (0.10 * (delta - 0.5)); }).columns(), settings);
    const Surface rising = ve::options::fit_surface(
        chain(expiry_days, [](double delta) { return 0.30 + (0.10 * (delta - 0.5)); }).columns(), settings);
    for (const double tenor : {30.0, 60.0})
    {
        const std::size_t row = tenor_index(settings, tenor);
        EXPECT_NEAR(falling.rr25[row], 0.05, 0.005);
        EXPECT_NEAR(rising.rr25[row], -0.05, 0.005);
        EXPECT_NEAR(rising.atm[row], 0.30, 0.005);
        EXPECT_NEAR(rising.bf25[row], 0.0, 0.005);
    }
}

TEST(SurfaceTest, FarTenorIsNull)
{
    const KernelSettings settings = narrow();
    const Chain flat = chain({25, 40, 60}, [](double) { return 0.25; });
    const Surface surface = ve::options::fit_surface(flat.columns(), settings);
    const std::size_t far = tenor_index(settings, 365);
    for (std::size_t column = 0; column < settings.deltas.size(); ++column)
    {
        EXPECT_TRUE(std::isnan(surface.vol[far * settings.deltas.size() + column]));
    }
    EXPECT_TRUE(std::isnan(surface.atm[far]));
    EXPECT_TRUE(std::isnan(surface.rr25[far]));
    EXPECT_TRUE(std::isnan(surface.bf25[far]));
    EXPECT_FALSE(std::isnan(surface.atm[tenor_index(settings, 30)]));
}

TEST(SurfaceTest, CoverageFallsWithData)
{
    const KernelSettings settings = narrow();
    const Chain inputs = chain(expiry_days, [](double) { return 0.25; });
    Chain half;
    for (std::size_t i = 0; i < inputs.days.size(); i += 2)
    {
        half.add(inputs.days[i], inputs.call_delta[i], inputs.vol[i], inputs.vega[i]);
    }
    const std::size_t point = index_of(settings, 30, 0.50);
    const Surface full = ve::options::fit_surface(inputs.columns(), settings);
    const Surface thinned = ve::options::fit_surface(half.columns(), settings);
    EXPECT_LT(thinned.coverage[point], full.coverage[point]);
    EXPECT_LT(thinned.options[point], full.options[point]);
}

TEST(SurfaceTest, CoverageCountsOnlyRelevantWeights)
{
    const KernelSettings settings = narrow();
    Chain inputs;
    inputs.add(30, 0.50, 0.20, 1.0);
    inputs.add(30, 0.55, 0.40, 3.0);
    inputs.add(60, 0.50, 0.60, 2.0);
    const Surface surface = ve::options::fit_surface(inputs.columns(), settings);
    const double neighbour = std::exp(-0.25);
    const double far_tenor = std::exp(-std::log(2.0) * std::log(2.0) / 0.1);
    const std::size_t point = index_of(settings, 30, 0.50);
    EXPECT_NEAR(surface.coverage[point], 1.0 + neighbour + far_tenor, 1e-12);
    const double weighted_vol = (1.0 * 0.20) + (3.0 * neighbour * 0.40) + (2.0 * far_tenor * 0.60);
    const double weight = 1.0 + (3.0 * neighbour) + (2.0 * far_tenor);
    EXPECT_NEAR(surface.vol[point], weighted_vol / weight, 1e-12);
    EXPECT_EQ(surface.options[point], 2U);
    EXPECT_EQ(surface.expiries[point], 1U);
    const std::size_t later = index_of(settings, 60, 0.50);
    EXPECT_EQ(surface.options[later], 1U);
    EXPECT_EQ(surface.expiries[later], 1U);
}

TEST(SurfaceTest, CoverageAgainstTheFloor)
{
    Chain inputs;
    inputs.add(30, 0.50, 0.20, 1.0);
    const KernelSettings above = narrow(1.5);
    const Surface below_floor = ve::options::fit_surface(inputs.columns(), above);
    const std::size_t point = index_of(above, 30, 0.50);
    EXPECT_NEAR(below_floor.coverage[point], 1.0, 1e-12);
    EXPECT_TRUE(std::isnan(below_floor.vol[point]));
    EXPECT_EQ(below_floor.options[point], 1U);

    const Surface at_floor = ve::options::fit_surface(inputs.columns(), narrow(1.0));
    EXPECT_EQ(at_floor.coverage[point], 1.0);
    EXPECT_NEAR(at_floor.vol[point], 0.20, 1e-12);
}

TEST(SurfaceTest, ZeroVegaGivesNullVol)
{
    const KernelSettings settings = narrow();
    Chain inputs = chain(expiry_days, [](double) { return 0.25; });
    std::ranges::fill(inputs.vega, 0.0);
    const Surface surface = ve::options::fit_surface(inputs.columns(), settings);
    EXPECT_GE(surface.coverage[index_of(settings, 30, 0.50)], 0.5);
    EXPECT_TRUE(std::ranges::all_of(surface.vol, [](double v) { return std::isnan(v); }));
    EXPECT_TRUE(std::ranges::all_of(surface.atm, [](double v) { return std::isnan(v); }));
}

TEST(SurfaceTest, EmptyInputGivesNullGrid)
{
    const KernelSettings settings = narrow();
    const Surface surface = ve::options::fit_surface(Chain{}.columns(), settings);
    ASSERT_EQ(surface.vol.size(), 8U * 17U);
    EXPECT_TRUE(std::ranges::all_of(surface.vol, [](double v) { return std::isnan(v); }));
    EXPECT_TRUE(std::ranges::all_of(surface.coverage, [](double c) { return c == 0.0; }));
    EXPECT_TRUE(std::ranges::all_of(surface.options, [](std::size_t n) { return n == 0; }));
    EXPECT_TRUE(std::ranges::all_of(surface.expiries, [](std::size_t n) { return n == 0; }));
    ASSERT_EQ(surface.atm.size(), 8U);
    for (const auto* summary : {&surface.atm, &surface.rr25, &surface.bf25})
    {
        EXPECT_TRUE(std::ranges::all_of(*summary, [](double v) { return std::isnan(v); }));
    }
}

TEST(SurfaceTest, KernelInputValidation)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    auto error_of = [](Chain inputs)
    {
        std::size_t index = 99;
        const char* error = ve::options::kernel_input_error(inputs.columns(), index);
        return std::pair{error, index};
    };
    Chain valid;
    valid.add(30, 0.5, 0.2, 1.0);
    valid.add(30, 0.6, 0.2, 1.0);
    EXPECT_EQ(error_of(valid).first, nullptr);
    auto broken = [&](auto change)
    {
        Chain inputs = valid;
        change(inputs);
        return error_of(inputs);
    };
    EXPECT_EQ(broken([](Chain& c) { c.days[1] = 0.0; }).second, 1U);
    EXPECT_NE(broken([](Chain& c) { c.call_delta[1] = 1.5; }).first, nullptr);
    EXPECT_NE(broken([&](Chain& c) { c.vol[0] = nan; }).first, nullptr);
    EXPECT_EQ(broken([&](Chain& c) { c.vol[0] = nan; }).second, 0U);
    EXPECT_NE(broken([](Chain& c) { c.vega[1] = -1.0; }).first, nullptr);
    EXPECT_NE(broken([&](Chain& c) { c.days[0] = nan; }).first, nullptr);
}

TEST(SurfaceTest, SettingsValidation)
{
    EXPECT_EQ(ve::options::kernel_settings_error(KernelSettings{}), nullptr);
    auto broken = [](auto change)
    {
        KernelSettings settings;
        change(settings);
        return ve::options::kernel_settings_error(settings);
    };
    EXPECT_NE(broken([](KernelSettings& s) { s.tenor_days.clear(); }), nullptr);
    EXPECT_NE(broken([](KernelSettings& s) { s.deltas.clear(); }), nullptr);
    EXPECT_NE(broken([](KernelSettings& s) { s.tenor_days[0] = 0.0; }), nullptr);
    EXPECT_NE(broken([](KernelSettings& s) { s.deltas[0] = 1.1; }), nullptr);
    EXPECT_NE(broken([](KernelSettings& s) { s.tenor_bandwidth = 0.0; }), nullptr);
    EXPECT_NE(broken([](KernelSettings& s) { s.delta_bandwidth = std::numeric_limits<double>::quiet_NaN(); }), nullptr);
    EXPECT_NE(broken([](KernelSettings& s) { s.min_coverage = -1.0; }), nullptr);
}

TEST(SurfaceTest, DefaultSettings)
{
    const KernelSettings settings;
    EXPECT_EQ(settings.tenor_bandwidth, 0.1);
    EXPECT_EQ(settings.delta_bandwidth, 0.01);
    EXPECT_EQ(settings.min_coverage, 0.5);
    for (int k = 2; k <= 18; ++k)
    {
        EXPECT_EQ(settings.deltas[static_cast<std::size_t>(k - 2)], k / 20.0);
    }
}

TEST(SurfaceTest, SummaryWithoutItsDeltasIsNull)
{
    KernelSettings settings = narrow();
    settings.deltas = {0.1, 0.5, 0.9};
    const Chain flat = chain(expiry_days, [](double) { return 0.25; });
    const Surface surface = ve::options::fit_surface(flat.columns(), settings);
    const std::size_t row = tenor_index(settings, 30);
    EXPECT_NEAR(surface.atm[row], 0.25, 1e-12);
    EXPECT_TRUE(std::isnan(surface.rr25[row]));
    EXPECT_TRUE(std::isnan(surface.bf25[row]));
}

TEST(SurfaceTest, UnderflowedCoverageIsNull)
{
    KernelSettings settings;
    settings.tenor_bandwidth = 1e-6;
    Chain inputs;
    inputs.add(7, 0.5, 0.2, 1.0);
    const Surface surface = ve::options::fit_surface(inputs.columns(), settings);
    const std::size_t point = index_of(settings, 365, 0.50);
    EXPECT_EQ(surface.coverage[point], 0.0);
    EXPECT_TRUE(std::isnan(surface.vol[point]));
}

// 12 expiries x 25 deltas, each point twice with the same delta and different vols, so the order within an expiry
// matters to the sums unless the kernel orders its inputs completely.
Chain twin_chain()
{
    Chain inputs;
    for (int expiry = 0; expiry < 12; ++expiry)
    {
        const double days = 20.0 + (30.0 * expiry);
        for (int step = 0; step < 25; ++step)
        {
            const double delta = 0.04 + (0.038 * step);
            inputs.add(days, delta, 0.2 + (0.01 * step) + (0.003 * expiry), 0.1 + (0.001 * step));
            inputs.add(days, delta, 0.21 + (0.01 * step) + (0.003 * expiry), 0.1 + (0.002 * step));
        }
    }
    return inputs;
}

TEST(SurfaceTest, OutputIsBitwiseIndependentOfInputOrder)
{
    const KernelSettings settings;
    const Chain sorted = twin_chain();
    const Surface reference = ve::options::fit_surface(sorted.columns(), settings);
    for (const std::size_t stride : {7U, 37U, 101U, 149U, 299U})
    {
        Chain shuffled;
        for (std::size_t i = 0; i < sorted.days.size(); ++i)
        {
            const std::size_t j = (i * stride) % sorted.days.size();
            shuffled.add(sorted.days[j], sorted.call_delta[j], sorted.vol[j], sorted.vega[j]);
        }
        const Surface again = ve::options::fit_surface(shuffled.columns(), settings);
        for (std::size_t i = 0; i < reference.vol.size(); ++i)
        {
            EXPECT_EQ(std::isnan(reference.vol[i]), std::isnan(again.vol[i]));
            if (!std::isnan(reference.vol[i]))
            {
                EXPECT_EQ(reference.vol[i], again.vol[i]) << "stride " << stride << " point " << i;
            }
            EXPECT_EQ(reference.coverage[i], again.coverage[i]);
        }
        EXPECT_EQ(reference.options, again.options);
        EXPECT_EQ(reference.expiries, again.expiries);
    }
}

TEST(SurfaceTest, ColumnsOfDifferentLengthAreRefused)
{
    Chain inputs;
    inputs.add(30, 0.5, 0.2, 1.0);
    inputs.add(60, 0.5, 0.2, 1.0);
    inputs.vega.pop_back();
    std::size_t index = 99;
    EXPECT_NE(ve::options::kernel_input_error(inputs.columns(), index), nullptr);
    EXPECT_EQ(index, 0U);
}

}
