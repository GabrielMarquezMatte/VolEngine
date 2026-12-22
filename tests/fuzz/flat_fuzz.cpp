// The flat functions of the C API: options, the volatility surface, risk measures and covariances.

#include "input.hpp"
#include "properties.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>
#include <volengine/volengine.h>

namespace
{

using ve::fuzz::check_output;
using ve::fuzz::check_status;
using ve::fuzz::fail;
using ve::fuzz::Input;
using ve::fuzz::kUntouched;

using Column = std::vector<double>;

Column untouched_column(std::size_t count)
{
    return Column(count, kUntouched);
}

// Mostly positive: most of these inputs are only valid so.
Column column(Input& input, std::size_t count)
{
    Column values(count);
    for (double& value : values)
    {
        value = input.any();
        if (!input.one_in(4))
        {
            value = std::abs(value);
        }
    }
    return values;
}

std::vector<std::int32_t> sides(Input& input, std::size_t count)
{
    std::vector<std::int32_t> values(count);
    for (std::int32_t& value : values)
    {
        value = input.pick(2);
        if (input.pick(16) == 15)
        {
            value = input.pick(5) - 1;
        }
    }
    return values;
}

double confidence_level(Input& input)
{
    if (input.pick(4) == 3)
    {
        return input.any();
    }
    return (1.0 + input.byte()) / 257.0;
}

struct Contracts
{
    std::vector<std::int32_t> side;
    Column spot;
    Column strike;
    Column rate;
    Column t;
    Column tau;
    Column vol;

    Contracts(Input& input, std::size_t count)
        : side(sides(input, count)), spot(column(input, count)), strike(column(input, count)),
          rate(column(input, count)), t(column(input, count)), tau(column(input, count)),
          vol(column(input, count))
    {
    }
};

void check_price(const Contracts& c)
{
    Column price = untouched_column(c.side.size());
    const ve_status status =
        ve_option_price(c.side.size(), c.side.data(), c.spot.data(), c.strike.data(), c.rate.data(),
                        c.t.data(), c.tau.data(), c.vol.data(), price.data());
    check_output("ve_option_price", status, price);
    if (std::ranges::any_of(price,
                            [](double value)
                            {
                                return value < 0.0;
                            }))
    {
        fail("ve_option_price: negative premium");
    }
}

void check_greeks(Input& input, const Contracts& c)
{
    const std::size_t count = c.side.size();
    const Column step_t = column(input, count);
    const Column step_tau = column(input, count);
    Column greeks = untouched_column(6 * count);
    const ve_status status =
        ve_option_greeks(count, c.side.data(), c.spot.data(), c.strike.data(), c.rate.data(), c.t.data(),
                         c.tau.data(), c.vol.data(), step_t.data(), step_tau.data(), greeks.data());
    check_output("ve_option_greeks", status, greeks);
}

struct Bracket
{
    double low;
    double high;
};

Bracket vol_bracket(Input& input)
{
    if (input.pick(4) == 3)
    {
        const double low = input.any();
        return Bracket{low, input.any()};
    }
    return Bracket{0.001, 5.0};
}

void check_implied(const Bracket& bracket, double vol, double vega, std::int32_t reason)
{
    if (reason < VE_IV_OK || reason > 4)
    {
        fail("ve_option_implied_vol: unknown reason {}", reason);
    }
    if (reason != VE_IV_OK && !(std::isnan(vol) && std::isnan(vega)))
    {
        fail("ve_option_implied_vol: reason {} with vol {} and vega {}", reason, vol, vega);
    }
    if (reason == VE_IV_OK && !(vol >= bracket.low && vol <= bracket.high && std::isfinite(vega)))
    {
        fail("ve_option_implied_vol: vol {} outside [{}, {}] or vega {}", vol, bracket.low, bracket.high,
             vega);
    }
}

void check_implied_vol(Input& input, const Contracts& c)
{
    const std::size_t count = c.side.size();
    const Column premium = column(input, count);
    const Bracket bracket = vol_bracket(input);
    Column vol = untouched_column(count);
    Column vega = untouched_column(count);
    std::vector<std::int32_t> reason(count);
    const ve_status status = ve_option_implied_vol(
        count, c.side.data(), c.spot.data(), c.strike.data(), c.rate.data(), c.t.data(), c.tau.data(),
        premium.data(), bracket.low, bracket.high, vol.data(), vega.data(), reason.data());
    if (status != VE_OK)
    {
        check_output("ve_option_implied_vol", status, vol);
        check_output("ve_option_implied_vol", status, vega);
        return;
    }
    for (std::size_t i = 0; i < count; ++i)
    {
        check_implied(bracket, vol[i], vega[i], reason[i]);
    }
}

void fuzz_options(Input& input)
{
    const Contracts contracts(input, static_cast<std::size_t>(input.pick(6)));
    check_price(contracts);
    check_greeks(input, contracts);
    check_implied_vol(input, contracts);
}

// Each setter in half of the inputs, so that the defaults are fuzzed as well.
void set_surface_options(Input& input, ve_surface_options* options)
{
    if (input.pick(2) == 1)
    {
        const Column v = column(input, 3);
        check_status("ve_surface_options_set_admission",
                     ve_surface_options_set_admission(options, v[0], v[1], v[2]));
    }
    if (input.pick(2) == 1)
    {
        const Bracket bracket = vol_bracket(input);
        check_status("ve_surface_options_set_vol_bracket",
                     ve_surface_options_set_vol_bracket(options, bracket.low, bracket.high));
    }
    if (input.pick(2) == 1)
    {
        const Column v = column(input, 3);
        check_status("ve_surface_options_set_kernel",
                     ve_surface_options_set_kernel(options, v[0], v[1], v[2]));
    }
    if (input.pick(2) == 1)
    {
        const Column tenors = column(input, static_cast<std::size_t>(input.pick(4)));
        const Column deltas = column(input, static_cast<std::size_t>(input.pick(4)));
        check_status(
            "ve_surface_options_set_grid",
            ve_surface_options_set_grid(options, tenors.data(), tenors.size(), deltas.data(), deltas.size()));
    }
}

void check_admission(Input& input, const ve_surface_options* options)
{
    const auto count = static_cast<std::size_t>(input.pick(6));
    const std::vector<std::int32_t> side = sides(input, count);
    std::array<Column, 8> c;
    std::ranges::generate(c,
                          [&]
                          {
                              return column(input, count);
                          });
    std::vector<std::int32_t> admitted(count);
    Column delta = untouched_column(count);
    const ve_status status =
        ve_surface_admit(options, count, side.data(), c[0].data(), c[1].data(), c[2].data(), c[3].data(),
                         c[4].data(), c[5].data(), c[6].data(), c[7].data(), admitted.data(), delta.data());
    if (status != VE_OK)
    {
        check_output("ve_surface_admit", status, delta);
        return;
    }
    for (std::size_t i = 0; i < count; ++i)
    {
        const bool in_range = delta[i] >= 0.0 && delta[i] <= 1.0;
        if ((admitted[i] != 0 && !in_range) || (admitted[i] == 0 && !std::isnan(delta[i])))
        {
            fail("ve_surface_admit: admitted {} with delta {}", admitted[i], delta[i]);
        }
    }
}

using SurfaceView = ve_status (*)(const ve_surface*, const double**, std::size_t*);

std::span<const double> view_of(const ve_surface* surface, SurfaceView view)
{
    const double* data = nullptr;
    std::size_t size = 0;
    check_status("surface view", view(surface, &data, &size));
    return {data, size};
}

void check_surface(const ve_surface* surface)
{
    for (const SurfaceView view : {ve_surface_vol, ve_surface_atm, ve_surface_rr25, ve_surface_bf25})
    {
        if (std::ranges::any_of(view_of(surface, view),
                                [](double value)
                                {
                                    return std::isinf(value);
                                }))
        {
            fail("ve_surface: an infinite value");
        }
    }
    if (std::ranges::any_of(view_of(surface, ve_surface_vol),
                            [](double vol)
                            {
                                return vol < 0.0;
                            }))
    {
        fail("ve_surface_vol: a negative vol");
    }
    const std::span<const double> coverage = view_of(surface, ve_surface_coverage);
    if (!std::ranges::all_of(coverage,
                             [](double value)
                             {
                                 return value >= 0.0 && std::isfinite(value);
                             }))
    {
        fail("ve_surface_coverage: a value that is negative or not finite");
    }
}

void check_surface_fit(Input& input, const ve_surface_options* options)
{
    const auto count = static_cast<std::size_t>(input.pick(6));
    const Column days = column(input, count);
    const Column vol = column(input, count);
    const Column vega = column(input, count);
    Column delta(count);
    std::ranges::generate(delta,
                          [&]
                          {
                              return input.byte() / 255.0;
                          });
    std::vector<std::int64_t> expiry(count);
    std::ranges::generate(expiry,
                          [&]
                          {
                              return input.pick(3);
                          });
    ve_surface* surface = nullptr;
    const ve_status status = ve_surface_fit(options, count, days.data(), delta.data(), vol.data(),
                                            vega.data(), expiry.data(), &surface);
    check_status("ve_surface_fit", status);
    if ((status == VE_OK) != (surface != nullptr))
    {
        fail("ve_surface_fit: status {} and a handle that does not match it", status);
    }
    if (surface != nullptr)
    {
        check_surface(surface);
    }
    ve_surface_free(surface);
}

void fuzz_surface(Input& input)
{
    ve_surface_options* options = nullptr;
    check_status("ve_surface_options_create", ve_surface_options_create(&options));
    set_surface_options(input, options);
    check_admission(input, options);
    check_surface_fit(input, options);
    ve_surface_options_free(options);
}

// ES is the mean loss beyond VaR; `slack` is the rounding allowed between them.
void check_measure(const char* call, ve_status status, const std::array<double, 2>& measure, double slack)
{
    check_output(call, status, measure);
    if (status == VE_OK && measure[1] < measure[0] - slack)
    {
        fail("{}: ES {} below VaR {}", call, measure[1], measure[0]);
    }
}

void fuzz_parametric_risk(Input& input)
{
    const int dist = input.pick(9);
    double skew = input.any();
    double shape = input.any();
    if (input.pick(4) != 3)
    {
        shape = 2.0 + std::abs(shape);
    }
    if ((dist == VE_DIST_NIG || dist == VE_DIST_GHYP) && input.pick(4) != 3)
    {
        skew = std::tanh(skew);
    }
    const double lambda = input.any();
    const double mean = input.any();
    const double sigma = std::abs(input.any());
    const double confidence = confidence_level(input);
    std::array<double, 2> measure{kUntouched, kUntouched};
    const ve_status status =
        ve_risk_parametric(dist, skew, shape, lambda, mean, sigma, confidence, &measure[0], &measure[1]);
    const double scale = std::abs(measure[0]) + std::abs(mean) + sigma;
    check_measure("ve_risk_parametric", status, measure, 1e-6 * scale);
}

// A panel read with any strides, negative and zero included, over a buffer that holds every element they
// reach and the default layout, which stays when the strides are refused.
class StridedPanel
{
  public:
    StridedPanel(Input& input, std::ptrdiff_t rows, std::ptrdiff_t series)
        : row_stride_(input.pick(9) - 4), series_stride_(input.pick(9) - 4)
    {
        const std::ptrdiff_t row_reach = row_stride_ * (rows - 1);
        const std::ptrdiff_t series_reach = series_stride_ * (series - 1);
        const std::ptrdiff_t zero = 0;
        const std::ptrdiff_t lowest = std::min(row_reach, zero) + std::min(series_reach, zero);
        const std::ptrdiff_t highest = std::max(row_reach, zero) + std::max(series_reach, zero);
        data_.resize(static_cast<std::size_t>(std::max(highest, rows * series - 1) - lowest + 1));
        std::ranges::generate(data_,
                              [&]
                              {
                                  return input.any();
                              });
        make_finite(input);
        check_status("ve_panel_create", ve_panel_create(data_.data() - lowest, static_cast<std::size_t>(rows),
                                                        static_cast<std::size_t>(series), &handle_));
        set_strides((row_stride_ == 0 && rows > 1) || (series_stride_ == 0 && series > 1));
    }
    ~StridedPanel()
    {
        ve_panel_free(handle_);
    }
    StridedPanel(const StridedPanel&) = delete;
    StridedPanel& operator=(const StridedPanel&) = delete;

    const ve_panel* handle() const
    {
        return handle_;
    }

  private:
    // A zero stride is refused in a dimension of more than one element, and nothing else is.
    void set_strides(bool refused)
    {
        const ve_status status = ve_panel_set_strides(handle_, row_stride_, series_stride_);
        check_status("ve_panel_set_strides", status);
        if ((status != VE_OK) != refused)
        {
            fail("ve_panel_set_strides({}, {}): status {}", row_stride_, series_stride_, status);
        }
    }

    void make_finite(Input& input)
    {
        if (input.pick(4) == 3)
        {
            return;
        }
        std::ranges::replace_if(
            data_,
            [](double value)
            {
                return !std::isfinite(value);
            },
            1.0);
    }

    std::ptrdiff_t row_stride_;
    std::ptrdiff_t series_stride_;
    Column data_;
    ve_panel* handle_ = nullptr;
};

void check_covariance(const char* call, ve_status status, const Column& matrix, std::size_t series)
{
    check_output(call, status, matrix);
    if (status != VE_OK)
    {
        return;
    }
    for (std::size_t i = 0; i < series; ++i)
    {
        if (matrix[i * series + i] < 0.0)
        {
            fail("{}: negative variance {}", call, matrix[i * series + i]);
        }
        for (std::size_t j = 0; j < i; ++j)
        {
            if (matrix[i * series + j] != matrix[j * series + i])
            {
                fail("{}: not symmetric", call);
            }
        }
    }
}

void fuzz_panel(Input& input)
{
    const auto rows = static_cast<std::size_t>(1 + input.pick(6));
    const auto series = static_cast<std::size_t>(1 + input.pick(3));
    const StridedPanel panel(input, static_cast<std::ptrdiff_t>(rows), static_cast<std::ptrdiff_t>(series));
    Column sample = untouched_column(series * series);
    check_covariance("ve_cov_sample", ve_cov_sample(panel.handle(), sample.data()), sample, series);
    Column shrunk = untouched_column(series * series);
    double shrinkage = kUntouched;
    const ve_status status = ve_cov_ledoit_wolf(panel.handle(), shrunk.data(), &shrinkage);
    check_covariance("ve_cov_ledoit_wolf", status, shrunk, series);
    if (status == VE_OK && !(shrinkage >= 0.0 && shrinkage <= 1.0))
    {
        fail("ve_cov_ledoit_wolf: shrinkage {}", shrinkage);
    }
    Column weights(series);
    std::ranges::generate(weights,
                          [&]
                          {
                              return input.any();
                          });
    std::array<double, 2> measure{kUntouched, kUntouched};
    const int kind = input.pick(3);
    const ve_status risk = ve_risk_empirical(panel.handle(), weights.data(), kind, confidence_level(input),
                                             &measure[0], &measure[1]);
    check_measure("ve_risk_empirical", risk, measure, 1e-9 * std::abs(measure[0]));
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size)
{
    Input input(data, size);
    switch (input.pick(4))
    {
        case 0:
            fuzz_options(input);
            break;
        case 1:
            fuzz_surface(input);
            break;
        case 2:
            fuzz_parametric_risk(input);
            break;
        default:
            fuzz_panel(input);
    }
    return 0;
}
