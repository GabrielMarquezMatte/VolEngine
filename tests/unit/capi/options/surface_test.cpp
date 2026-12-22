#include "options/surface.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <thread>
#include <vector>
#include <volengine/volengine.h>

namespace
{

constexpr double kUntouched = 7.0;
constexpr double kNan = std::numeric_limits<double>::quiet_NaN();

struct OptionsDeleter
{
    void operator()(ve_surface_options* o) const
    {
        ve_surface_options_free(o);
    }
};

struct SurfaceDeleter
{
    void operator()(ve_surface* s) const
    {
        ve_surface_free(s);
    }
};

using Options = std::unique_ptr<ve_surface_options, OptionsDeleter>;
using SurfacePtr = std::unique_ptr<ve_surface, SurfaceDeleter>;

Options make_options()
{
    ve_surface_options* raw = nullptr;
    EXPECT_EQ(ve_surface_options_create(&raw), VE_OK);
    return Options(raw);
}

struct Inputs
{
    std::vector<double> days, call_delta, vol, vega;
    std::vector<std::int64_t> expiry;

    void add(double d, double delta, double sigma, double weight)
    {
        days.push_back(d);
        call_delta.push_back(delta);
        vol.push_back(sigma);
        vega.push_back(weight);
        expiry.push_back(static_cast<std::int64_t>(d));
    }
};

SurfacePtr fit(const ve_surface_options* options, const Inputs& in)
{
    ve_surface* raw = nullptr;
    EXPECT_EQ(ve_surface_fit(options, in.days.size(), in.days.data(), in.call_delta.data(), in.vol.data(),
                             in.vega.data(), in.expiry.data(), &raw),
              VE_OK)
        << ve_last_error();
    return SurfacePtr(raw);
}

template <typename T>
std::span<const T> view(const ve_surface* s, ve_status (*read)(const ve_surface*, const T**, size_t*))
{
    const T* data = nullptr;
    size_t len = 0;
    EXPECT_EQ(read(s, &data, &len), VE_OK);
    return {data, len};
}

bool starts_with(const std::string& text, const std::string& prefix)
{
    return text.rfind(prefix, 0) == 0;
}

bool all_nan(std::span<const double> values)
{
    return std::ranges::all_of(values, [](double v) { return std::isnan(v); });
}

// 12 expiries of 25 deltas.
Inputs many()
{
    Inputs in;
    for (int e = 0; e < 12; ++e)
    {
        for (int k = 0; k < 25; ++k)
        {
            in.add(20.0 + (30.0 * e), 0.04 + (0.038 * k), 0.2 + (0.01 * k), 0.1 + (0.001 * k));
        }
    }
    return in;
}

TEST(CapiSurface, DefaultsMatchTheSpec)
{
    const SurfacePtr surface = fit(nullptr, Inputs{});
    ASSERT_NE(surface, nullptr);
    const auto tenors = view<double>(surface.get(), ve_surface_tenor_days);
    EXPECT_EQ(std::vector<double>(tenors.begin(), tenors.end()),
              (std::vector<double>{30, 60, 91, 122, 152, 182, 273, 365}));
    const auto deltas = view<double>(surface.get(), ve_surface_deltas);
    ASSERT_EQ(deltas.size(), 17U);
    for (std::size_t k = 0; k < 17; ++k)
    {
        EXPECT_EQ(deltas[k], static_cast<double>(k + 2) / 20.0);
    }
    EXPECT_EQ(view<double>(surface.get(), ve_surface_vol).size(), 8U * 17U);
    EXPECT_TRUE(all_nan(view<double>(surface.get(), ve_surface_vol)));
    const auto counts = view<size_t>(surface.get(), ve_surface_option_counts);
    EXPECT_TRUE(std::ranges::all_of(counts, [](size_t c) { return c == 0; }));
    EXPECT_TRUE(std::ranges::all_of(view<size_t>(surface.get(), ve_surface_expiry_counts),
                                    [](size_t c) { return c == 0; }));
    for (const auto read : {ve_surface_atm, ve_surface_rr25, ve_surface_bf25})
    {
        const auto summary = view<double>(surface.get(), read);
        EXPECT_EQ(summary.size(), 8U);
        EXPECT_TRUE(all_nan(summary));
    }
}

TEST(CapiSurface, FitMatchesTheCore)
{
    Inputs in;
    in.add(30, 0.50, 0.20, 1.0);
    in.add(30, 0.55, 0.40, 3.0);
    in.add(60, 0.50, 0.60, 2.0);
    const Options options = make_options();
    ASSERT_EQ(ve_surface_options_set_kernel(options.get(), 0.05, 0.005, 0.5), VE_OK);
    const SurfacePtr surface = fit(options.get(), in);

    ve::options::KernelSettings settings;
    settings.tenor_bandwidth = 0.05;
    settings.delta_bandwidth = 0.005;
    const auto core = ve::options::fit_surface(
        ve::options::KernelColumns{.days = in.days, .call_delta = in.call_delta, .vol = in.vol, .vega = in.vega,
                                   .expiry = in.expiry},
        settings);
    const auto vol = view<double>(surface.get(), ve_surface_vol);
    const auto coverage = view<double>(surface.get(), ve_surface_coverage);
    const auto options_count = view<size_t>(surface.get(), ve_surface_option_counts);
    const auto expiries = view<size_t>(surface.get(), ve_surface_expiry_counts);
    for (std::size_t i = 0; i < core.vol.size(); ++i)
    {
        EXPECT_EQ(std::isnan(vol[i]), std::isnan(core.vol[i]));
        if (!std::isnan(core.vol[i]))
        {
            EXPECT_EQ(vol[i], core.vol[i]);
        }
        EXPECT_EQ(coverage[i], core.coverage[i]);
        EXPECT_EQ(options_count[i], core.options[i]);
        EXPECT_EQ(expiries[i], core.expiries[i]);
    }
}

// DataPanel's SurfaceKernelTests row: forward 30, t = 0.25, 91 days, mid 1.25, spread 0.10, vol 0.30, vega 0.06.
struct Quotes
{
    std::vector<std::int32_t> side{VE_OPTION_CALL, VE_OPTION_CALL, VE_OPTION_PUT};
    std::vector<double> strike{32.0, 28.0, 28.0};
    std::vector<double> forward = std::vector<double>(3, 30.0);
    std::vector<double> t = std::vector<double>(3, 0.25);
    std::vector<double> days = std::vector<double>(3, 91.0);
    std::vector<double> mid = std::vector<double>(3, 1.25);
    std::vector<double> spread = std::vector<double>(3, 0.10);
    std::vector<double> vol = std::vector<double>(3, 0.30);
    std::vector<double> vega = std::vector<double>(3, 0.06);
};

ve_status admit(const ve_surface_options* options, const Quotes& q, std::vector<std::int32_t>& admitted,
                std::vector<double>& delta)
{
    return ve_surface_admit(options, q.side.size(), q.side.data(), q.strike.data(), q.forward.data(), q.t.data(),
                            q.days.data(), q.mid.data(), q.spread.data(), q.vol.data(), q.vega.data(),
                            admitted.data(), delta.data());
}

// K = F and vol sqrt(t) underflowing to 0: the delta is 0 / 0.
TEST(CapiSurface, AdmitRefusesAnUndefinedDelta)
{
    const Options options = make_options();
    ASSERT_EQ(ve_surface_options_set_vol_bracket(options.get(), 1e-300, 5.0), VE_OK);
    Quotes quotes;
    quotes.strike[0] = 30.0;
    quotes.t[0] = 1e-300;
    quotes.vol[0] = 1e-300;
    std::vector<std::int32_t> admitted(3, 9);
    std::vector<double> delta(3, kUntouched);
    ASSERT_EQ(admit(options.get(), quotes, admitted, delta), VE_OK);
    EXPECT_EQ(admitted, (std::vector<std::int32_t>{0, 0, 1}));
}

TEST(CapiSurface, AdmitMatchesTheCore)
{
    const Quotes quotes;
    std::vector<std::int32_t> admitted(3, 9);
    std::vector<double> delta(3, kUntouched);
    ASSERT_EQ(admit(nullptr, quotes, admitted, delta), VE_OK);
    EXPECT_EQ(admitted, (std::vector<std::int32_t>{1, 0, 1}));
    EXPECT_NEAR(delta[0], 0.3612, 1e-4);
    EXPECT_TRUE(std::isnan(delta[1]));
    EXPECT_GT(delta[2], 0.5);

    const Options options = make_options();
    std::vector<std::int32_t> again(3, 9);
    std::vector<double> again_delta(3, kUntouched);
    ASSERT_EQ(admit(options.get(), quotes, again, again_delta), VE_OK);
    EXPECT_EQ(again, admitted);
    EXPECT_EQ(again_delta[0], delta[0]);
    EXPECT_EQ(again_delta[2], delta[2]);
}

TEST(CapiSurface, AdmitRefusesAMalformedForward)
{
    Quotes quotes;
    quotes.forward[1] = 0.0;
    std::vector<std::int32_t> admitted(3, 9);
    std::vector<double> delta(3, kUntouched);
    EXPECT_EQ(admit(nullptr, quotes, admitted, delta), VE_INVALID_ARGUMENT);
    EXPECT_TRUE(starts_with(ve_last_error(), "quote 1:")) << ve_last_error();
    EXPECT_EQ(admitted, (std::vector<std::int32_t>(3, 9)));
    EXPECT_EQ(delta, (std::vector<double>(3, kUntouched)));
}

TEST(CapiSurface, FitRefusesMalformedInputs)
{
    Inputs in;
    in.add(30, 0.5, 0.2, 1.0);
    in.add(30, 0.6, 0.2, 1.0);
    in.add(30, 0.7, 0.2, 1.0);
    in.days[2] = 0.0;
    ve_surface* raw = nullptr;
    EXPECT_EQ(ve_surface_fit(nullptr, 3, in.days.data(), in.call_delta.data(), in.vol.data(), in.vega.data(),
                             in.expiry.data(), &raw),
              VE_INVALID_ARGUMENT);
    EXPECT_TRUE(starts_with(ve_last_error(), "input 2:")) << ve_last_error();
    EXPECT_EQ(raw, nullptr);
    EXPECT_EQ(ve_surface_fit(nullptr, 3, in.days.data(), nullptr, in.vol.data(), in.vega.data(), in.expiry.data(),
                             &raw),
              VE_INVALID_ARGUMENT);
    EXPECT_EQ(ve_surface_fit(nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr), VE_INVALID_ARGUMENT);
}

TEST(CapiSurface, SettersValidateAndKeepTheOldValue)
{
    const Options options = make_options();
    const double tenors[] = {30.0, 90.0};
    const double deltas[] = {0.25, 0.5, 0.75};
    ASSERT_EQ(ve_surface_options_set_grid(options.get(), tenors, 2, deltas, 3), VE_OK);
    EXPECT_EQ(ve_surface_options_set_vol_bracket(options.get(), 0.0, 1.0), VE_INVALID_ARGUMENT);
    EXPECT_EQ(ve_surface_options_set_vol_bracket(options.get(), 1.0, 0.5), VE_INVALID_ARGUMENT);
    const double bad_delta[] = {1.1};
    EXPECT_EQ(ve_surface_options_set_grid(options.get(), tenors, 2, bad_delta, 1), VE_INVALID_ARGUMENT);
    EXPECT_EQ(ve_surface_options_set_grid(options.get(), tenors, 0, deltas, 3), VE_INVALID_ARGUMENT);
    EXPECT_EQ(ve_surface_options_set_grid(options.get(), nullptr, 2, deltas, 3), VE_INVALID_ARGUMENT);
    EXPECT_EQ(ve_surface_options_set_kernel(options.get(), 0.0, 0.01, 0.5), VE_INVALID_ARGUMENT);
    EXPECT_EQ(ve_surface_options_set_admission(options.get(), kNan, 0.5, 7.0), VE_INVALID_ARGUMENT);
    const SurfacePtr surface = fit(options.get(), Inputs{});
    EXPECT_EQ(view<double>(surface.get(), ve_surface_vol).size(), 6U);
    EXPECT_EQ(view<double>(surface.get(), ve_surface_atm).size(), 2U);
}

TEST(CapiSurface, AdmissionSettersShapeTheFilter)
{
    const Options options = make_options();
    Quotes quotes;
    quotes.days = std::vector<double>(3, 8.0);
    ASSERT_EQ(ve_surface_options_set_admission(options.get(), 0.01, 0.5, 10.0), VE_OK);
    std::vector<std::int32_t> admitted(3, 9);
    std::vector<double> delta(3, kUntouched);
    ASSERT_EQ(admit(options.get(), quotes, admitted, delta), VE_OK);
    EXPECT_EQ(admitted, (std::vector<std::int32_t>(3, 0)));
    ASSERT_EQ(ve_surface_options_set_vol_bracket(options.get(), 0.4, 1.0), VE_OK);
    ASSERT_EQ(ve_surface_options_set_admission(options.get(), 0.01, 0.5, 7.0), VE_OK);
    ASSERT_EQ(admit(options.get(), quotes, admitted, delta), VE_OK);
    EXPECT_EQ(admitted, (std::vector<std::int32_t>(3, 0)));
}

TEST(CapiSurface, NullHandlesAndOutputs)
{
    const double* data = nullptr;
    size_t len = 0;
    EXPECT_EQ(ve_surface_vol(nullptr, &data, &len), VE_INVALID_HANDLE);
    const SurfacePtr surface = fit(nullptr, Inputs{});
    EXPECT_EQ(ve_surface_vol(surface.get(), nullptr, &len), VE_INVALID_ARGUMENT);
    EXPECT_EQ(ve_surface_vol(surface.get(), &data, nullptr), VE_INVALID_ARGUMENT);
    const size_t* counts = nullptr;
    EXPECT_EQ(ve_surface_option_counts(nullptr, &counts, &len), VE_INVALID_HANDLE);
    EXPECT_EQ(ve_surface_options_create(nullptr), VE_INVALID_ARGUMENT);
    EXPECT_EQ(ve_surface_options_set_kernel(nullptr, 0.1, 0.01, 0.5), VE_INVALID_HANDLE);
    ve_surface_free(nullptr);
    ve_surface_options_free(nullptr);
}

TEST(CapiSurface, NullOptionsHandleComesBeforeNullArrays)
{
    EXPECT_EQ(ve_surface_options_set_grid(nullptr, nullptr, 2, nullptr, 3), VE_INVALID_HANDLE);
}

TEST(CapiSurface, OptionsAreReadOnlyAcrossThreads)
{
    const Options options = make_options();
    const Inputs in = many();
    const SurfacePtr reference = fit(options.get(), in);
    const auto expected = view<double>(reference.get(), ve_surface_vol);
    std::vector<std::vector<double>> results(8);
    std::vector<std::thread> threads;
    for (std::size_t k = 0; k < results.size(); ++k)
    {
        threads.emplace_back(
            [&, k]
            {
                ve_surface* raw = nullptr;
                if (ve_surface_fit(options.get(), in.days.size(), in.days.data(), in.call_delta.data(),
                                   in.vol.data(), in.vega.data(), in.expiry.data(), &raw)
                    != VE_OK)
                {
                    return;
                }
                const SurfacePtr owned(raw);
                const double* data = nullptr;
                size_t len = 0;
                ve_surface_vol(raw, &data, &len);
                results[k].assign(data, data + len);
            });
    }
    for (std::thread& thread : threads)
    {
        thread.join();
    }
    for (const auto& result : results)
    {
        ASSERT_EQ(result.size(), expected.size());
        for (std::size_t i = 0; i < result.size(); ++i)
        {
            EXPECT_TRUE(result[i] == expected[i] || (std::isnan(result[i]) && std::isnan(expected[i])));
        }
    }
}

}
