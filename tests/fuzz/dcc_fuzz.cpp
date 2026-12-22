// DCC and copula fits through the C interface: 2 or 3 short margins, then the correlation model, its standard
// errors, the forecast and the simulation.

#include "handles.hpp"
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

using ve::fuzz::check_status;
using ve::fuzz::check_view;
using ve::fuzz::created;
using ve::fuzz::fail;
using ve::fuzz::Input;
using Column = std::vector<double>;

constexpr double kCorrelationSlack = 1e-9;
constexpr std::array<const char*, 12> kNames{"dcca1",  "dccb1",  "dccg1", "mshape", "fdcca1", "fdccb1",
                                             "fdcca2", "fdccb2", "C1",    "dcca2",  "dccb2",  "none"};

std::size_t size_of(int value)
{
    return static_cast<std::size_t>(value);
}

struct Shape
{
    std::size_t rows = 0;
    std::size_t series = 0;
};

// Correlated series from a seed, with a few values replaced: the bytes of a T x m panel would leave the
// fuzzer nothing to vary.
Column read_returns(Input& input, const Shape& shape)
{
    std::uint32_t state = 1U + input.byte() + 256U * input.byte();
    const double mix = input.bounded();
    Column data(shape.rows * shape.series);
    double common = 0.0;
    for (std::size_t i = 0; i < data.size(); ++i)
    {
        state = state * 1664525U + 1013904223U;
        const double uniform = static_cast<double>(state) / 2147483648.0 - 1.0;
        common = i % shape.series == 0 ? uniform : common;
        data[i] = uniform * uniform * uniform + mix * common;
    }
    for (int count = input.pick(6); count > 0; --count)
    {
        const std::size_t position = (size_of(input.byte()) * 256 + input.byte()) % data.size();
        const double value = input.any();
        data[position] = std::isfinite(value) ? value : 0.0;
    }
    return data;
}

ve::fuzz::Spec read_margin(Input& input)
{
    ve_spec* raw = nullptr;
    const ve_status status = ve_spec_create(input.pick(3), &raw);
    ve::fuzz::Spec spec = created<ve::fuzz::Spec>("ve_spec_create", status, raw);
    check_status("ve_spec_set_dist", ve_spec_set_dist(raw, input.pick(8)));
    check_status("ve_spec_set_arma", ve_spec_set_arma(raw, input.pick(2), 0));
    if (input.one_in(2))
    {
        check_status("ve_spec_set_fixed", ve_spec_set_fixed(raw, "mu", 0.0));
        check_status("ve_spec_set_fixed", ve_spec_set_fixed(raw, "omega", 0.05));
        check_status("ve_spec_set_fixed", ve_spec_set_fixed(raw, "alpha1", 0.1));
        check_status("ve_spec_set_fixed", ve_spec_set_fixed(raw, "beta1", 0.8));
    }
    return spec;
}

ve::fuzz::Panel make_panel(const Column& data, const Shape& shape)
{
    ve_panel* raw = nullptr;
    const ve_status status = ve_panel_create(data.data(), shape.rows, shape.series, &raw);
    return created<ve::fuzz::Panel>("ve_panel_create", status, raw);
}

// One univariate fit per series, or none when the batch is refused.
std::vector<ve::fuzz::Fit> fit_margins(const ve_spec* spec, const Column& data, const Shape& shape)
{
    const ve::fuzz::Panel panel = make_panel(data, shape);
    ve_fit_options* raw_options = nullptr;
    const ve_status made = ve_fit_options_create(&raw_options);
    const auto options = created<ve::fuzz::FitOptions>("ve_fit_options_create", made, raw_options);
    check_status("ve_fit_options_set_max_iter", ve_fit_options_set_max_iter(raw_options, 4));
    check_status("ve_fit_options_set_standard_errors", ve_fit_options_set_standard_errors(raw_options, 0));
    ve_batch* raw_batch = nullptr;
    const ve_status opened = ve_batch_create(&raw_batch);
    const auto batch = created<ve::fuzz::Batch>("ve_batch_create", opened, raw_batch);
    const std::vector<std::size_t> specs(shape.series, 0);
    const std::array<std::size_t, 3> columns{0, 1, 2};
    check_status("ve_batch_set_specs", ve_batch_set_specs(raw_batch, &spec, 1));
    check_status("ve_batch_set_panel", ve_batch_set_panel(raw_batch, panel.get()));
    check_status("ve_batch_set_options", ve_batch_set_options(raw_batch, raw_options));
    check_status("ve_batch_set_jobs",
                 ve_batch_set_jobs(raw_batch, specs.data(), columns.data(), shape.series));
    std::vector<ve_fit*> raw(shape.series, nullptr);
    const ve_status status =
        ve_fit_batch_with_cancel(ve::fuzz::shared_context(), raw_batch, nullptr, raw.data());
    std::vector<ve::fuzz::Fit> fits;
    for (ve_fit* fit : raw)
    {
        fits.push_back(created<ve::fuzz::Fit>("ve_fit_batch_with_cancel", status, fit));
    }
    if (status != VE_OK)
    {
        fits.clear();
    }
    return fits;
}

void set_groups(Input& input, ve_dcc_spec* spec, std::size_t series)
{
    std::vector<int32_t> groups(series);
    for (std::size_t j = 0; j < series; ++j)
    {
        groups[j] = input.pick(8) == 7 ? input.pick(5) - 1 : 1 + static_cast<int32_t>(j % 2);
    }
    check_status("ve_dcc_spec_set_groups", ve_dcc_spec_set_groups(spec, groups.data(), series));
}

ve::fuzz::DccSpec read_dcc_spec(Input& input, std::size_t series)
{
    const int model = input.pick(4);
    ve_dcc_spec* raw = nullptr;
    const ve_status status = ve_dcc_spec_create(model, &raw);
    ve::fuzz::DccSpec spec = created<ve::fuzz::DccSpec>("ve_dcc_spec_create", status, raw);
    check_status("ve_dcc_spec_set_dist", ve_dcc_spec_set_dist(raw, input.pick(3)));
    const bool has_order = model == VE_DCC_MODEL_DCC || model == VE_DCC_MODEL_ADCC;
    if (has_order || input.pick(8) == 7)
    {
        check_status("ve_dcc_spec_set_order",
                     ve_dcc_spec_set_order(raw, 1 + input.pick(2), 1 + input.pick(2)));
    }
    if (model == VE_DCC_MODEL_FDCC)
    {
        set_groups(input, raw, series);
    }
    if (model != VE_DCC_MODEL_FDCC || input.pick(8) == 7)
    {
        check_status("ve_dcc_spec_set_copula", ve_dcc_spec_set_copula(raw, input.pick(3)));
    }
    if (model == VE_DCC_MODEL_STATIC || input.pick(8) == 7)
    {
        check_status("ve_dcc_spec_set_static_method", ve_dcc_spec_set_static_method(raw, input.pick(3)));
    }
    for (int count = input.pick(3); count > 0; --count)
    {
        const auto set = input.one_in(2) ? ve_dcc_spec_set_fixed : ve_dcc_spec_set_start;
        const char* name = kNames[size_of(input.pick(static_cast<int>(kNames.size())))];
        check_status("ve_dcc_spec_set_fixed or _start", set(raw, name, input.any()));
    }
    return spec;
}

std::vector<const ve_fit*> borrowed(const std::vector<ve::fuzz::Fit>& fits)
{
    std::vector<const ve_fit*> handles;
    for (const ve::fuzz::Fit& fit : fits)
    {
        handles.push_back(fit.get());
    }
    return handles;
}

ve::fuzz::DccFit fit_dcc(const ve_dcc_spec* spec, const std::vector<ve::fuzz::Fit>& fits,
                         bool standard_errors)
{
    ve_dcc_options* raw_options = nullptr;
    const ve_status made = ve_dcc_options_create(&raw_options);
    const auto options = created<ve::fuzz::DccOptions>("ve_dcc_options_create", made, raw_options);
    check_status("ve_dcc_options_set_standard_errors",
                 ve_dcc_options_set_standard_errors(raw_options, standard_errors ? 1 : 0));
    ve_dcc_batch* raw_batch = nullptr;
    const ve_status opened = ve_dcc_batch_create(&raw_batch);
    const auto batch = created<ve::fuzz::DccBatch>("ve_dcc_batch_create", opened, raw_batch);
    const std::vector<const ve_fit*> margins = borrowed(fits);
    check_status("ve_dcc_batch_set_specs", ve_dcc_batch_set_specs(raw_batch, &spec, 1));
    check_status("ve_dcc_batch_set_fits", ve_dcc_batch_set_fits(raw_batch, margins.data(), margins.size()));
    check_status("ve_dcc_batch_set_options", ve_dcc_batch_set_options(raw_batch, raw_options));
    ve_dcc_fit* raw = nullptr;
    const ve_status status =
        ve_dcc_fit_batch_with_cancel(ve::fuzz::shared_context(), raw_batch, nullptr, &raw);
    return created<ve::fuzz::DccFit>("ve_dcc_fit_batch_with_cancel", status, raw);
}

void check_correlation(std::span<const double> values, std::size_t series)
{
    const std::size_t square = series * series;
    for (std::size_t i = 0; i < values.size(); ++i)
    {
        const std::size_t cell = i % square;
        const bool diagonal = cell / series == cell % series;
        const double distance = diagonal ? std::abs(values[i] - 1.0) : std::abs(values[i]) - 1.0;
        if (!(distance <= kCorrelationSlack))
        {
            fail("correlation {} in cell {}", values[i], cell);
        }
    }
}

void read_dcc_inference(const ve::fuzz::DccFit& fit, std::size_t count)
{
    Column values(count);
    for (int kind : {VE_SE_HESSIAN, VE_SE_ROBUST})
    {
        check_status("ve_dcc_fit_std_errors", ve_dcc_fit_std_errors(fit.get(), kind, values.data()));
        check_status("ve_dcc_fit_t_values", ve_dcc_fit_t_values(fit.get(), kind, values.data()));
        check_status("ve_dcc_fit_p_values", ve_dcc_fit_p_values(fit.get(), kind, values.data()));
    }
    for (int which = 0; which < 4; ++which)
    {
        double criterion = 0.0;
        check_status("ve_dcc_fit_criterion", ve_dcc_fit_criterion(fit.get(), which, which % 2, &criterion));
    }
}

void check_dcc_fit(const ve::fuzz::DccFit& fit, const Shape& shape)
{
    int32_t outcome = 0;
    std::size_t count = 0;
    check_status("ve_dcc_fit_status", ve_dcc_fit_status(fit.get(), &outcome));
    check_status("ve_dcc_fit_param_count", ve_dcc_fit_param_count(fit.get(), &count));
    read_dcc_inference(fit, count);
    if (outcome != VE_FIT_CONVERGED && outcome != VE_FIT_MAX_ITER)
    {
        return;
    }
    Column estimates(count);
    double loglik = 0.0;
    check_status("ve_dcc_fit_estimates", ve_dcc_fit_estimates(fit.get(), estimates.data()));
    check_status("ve_dcc_fit_loglik", ve_dcc_fit_loglik(fit.get(), &loglik));
    if (!std::isfinite(loglik) || !ve::fuzz::all_finite(estimates))
    {
        fail("usable DCC fit with log-likelihood {} or an estimate that is not finite", loglik);
    }
    const std::size_t cells = shape.rows * shape.series * shape.series;
    check_correlation(ve::fuzz::view("ve_dcc_fit_correlation", ve_dcc_fit_correlation, fit, cells),
                      shape.series);
    check_view("ve_dcc_fit_covariance", ve_dcc_fit_covariance, fit, cells);
}

void check_dcc_forecast(const ve::fuzz::DccFit& fit, const Shape& horizon, const ve_dcc_future* future)
{
    ve_dcc_forecast* raw = nullptr;
    const ve_status status = ve_dcc_forecast_create(fit.get(), horizon.rows, future, &raw);
    const auto forecast = created<ve::fuzz::DccForecast>("ve_dcc_forecast_create", status, raw);
    if (!forecast)
    {
        return;
    }
    const std::size_t rows = horizon.rows * horizon.series;
    const std::size_t cells = rows * horizon.series;
    check_correlation(
        ve::fuzz::view("ve_dcc_forecast_correlation", ve_dcc_forecast_correlation, forecast, cells),
        horizon.series);
    check_view("ve_dcc_forecast_covariance", ve_dcc_forecast_covariance, forecast, cells);
    check_view("ve_dcc_forecast_sigma", ve_dcc_forecast_sigma, forecast, rows);
    check_view("ve_dcc_forecast_mean", ve_dcc_forecast_mean, forecast, rows);
    check_view("ve_dcc_forecast_cumulative_mean", ve_dcc_forecast_cumulative_mean, forecast, rows);
    check_view("ve_dcc_forecast_cumulative_covariance", ve_dcc_forecast_cumulative_covariance, forecast,
               cells);
}

struct SimShape
{
    std::size_t paths = 0;
    bool correlations = false;
    bool checkpoints = false;
};

ve::fuzz::SimOptions make_sim_options(Input& input, std::size_t horizon, const SimShape& shape)
{
    ve_sim_options* raw = nullptr;
    const ve_status status = ve_sim_options_create(horizon, shape.paths, input.byte(), &raw);
    ve::fuzz::SimOptions options = created<ve::fuzz::SimOptions>("ve_sim_options_create", status, raw);
    check_status("ve_sim_options_set_correlations",
                 ve_sim_options_set_correlations(raw, shape.correlations ? 1 : 0));
    if (shape.checkpoints)
    {
        check_status("ve_sim_options_set_checkpoints", ve_sim_options_set_checkpoints(raw, &horizon, 1));
    }
    return options;
}

void check_dcc_sim(Input& input, const ve::fuzz::DccFit& fit, const Shape& horizon,
                   const ve_dcc_future* future)
{
    const SimShape shape{size_of(1 + input.pick(3)), input.pick(2) == 1, input.pick(3) == 1};
    const ve::fuzz::SimOptions options = make_sim_options(input, horizon.rows, shape);
    ve_dcc_sim* raw = nullptr;
    const ve_status status = ve_simulate_dcc_with_cancel(ve::fuzz::shared_context(), fit.get(), options.get(),
                                                         future, nullptr, &raw);
    const auto sim = created<ve::fuzz::DccSim>("ve_simulate_dcc_with_cancel", status, raw);
    if (!sim)
    {
        return;
    }
    if (shape.checkpoints)
    {
        check_view("ve_dcc_sim_cumulative", ve_dcc_sim_cumulative, sim, shape.paths * horizon.series);
        return;
    }
    const std::size_t rows = shape.paths * horizon.rows * horizon.series;
    check_view("ve_dcc_sim_returns", ve_dcc_sim_returns, sim, rows);
    check_view("ve_dcc_sim_sigma", ve_dcc_sim_sigma, sim, rows);
    if (shape.correlations)
    {
        const std::size_t cells = rows * horizon.series;
        check_correlation(ve::fuzz::view("ve_dcc_sim_correlation", ve_dcc_sim_correlation, sim, cells),
                          horizon.series);
        check_view("ve_dcc_sim_covariance", ve_dcc_sim_covariance, sim, cells);
    }
}

// The margins have no regressors: a future with a panel must be refused, and one without is the same as none.
ve::fuzz::DccFuture read_future(Input& input, const Shape& horizon, const ve_panel* panel)
{
    ve::fuzz::DccFuture future;
    if (input.pick(3) != 1)
    {
        return future;
    }
    ve_dcc_future* raw = nullptr;
    const ve_status status = ve_dcc_future_create(horizon.series, horizon.rows, &raw);
    future = created<ve::fuzz::DccFuture>("ve_dcc_future_create", status, raw);
    if (input.pick(3) == 1)
    {
        check_status("ve_dcc_future_set", ve_dcc_future_set(raw, size_of(input.pick(4)), panel, nullptr));
    }
    return future;
}

void check_dcc_ahead(Input& input, const ve::fuzz::DccFit& fit, std::size_t series)
{
    const Shape horizon{size_of(1 + input.pick(4)), series};
    const Column values(horizon.rows, 0.5);
    const ve::fuzz::Panel panel = make_panel(values, Shape{horizon.rows, 1});
    const ve::fuzz::DccFuture future = read_future(input, horizon, panel.get());
    check_dcc_forecast(fit, horizon, future.get());
    check_dcc_sim(input, fit, horizon, future.get());
}

// The standard errors computed after the fit, instead of with it.
void check_late_standard_errors(const ve::fuzz::DccFit& fit, const std::vector<ve::fuzz::Fit>& fits,
                                const Shape& shape)
{
    const std::vector<const ve_fit*> margins = borrowed(fits);
    ve_dcc_fit* raw = nullptr;
    const ve_status status = ve_dcc_standard_errors_with_cancel(
        ve::fuzz::shared_context(), fit.get(), margins.data(), margins.size(), nullptr, &raw);
    const auto complete = created<ve::fuzz::DccFit>("ve_dcc_standard_errors_with_cancel", status, raw);
    if (complete)
    {
        check_dcc_fit(complete, shape);
    }
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size)
{
    Input input(data, size);
    const Shape shape{size_of(100 + input.pick(17)), size_of(2 + input.pick(2))};
    const ve::fuzz::DccSpec spec = read_dcc_spec(input, shape.series);
    const int standard_errors = input.pick(8);
    const ve::fuzz::Spec margin = read_margin(input);
    const std::vector<ve::fuzz::Fit> fits = fit_margins(margin.get(), read_returns(input, shape), shape);
    if (fits.empty())
    {
        return 0;
    }
    const ve::fuzz::DccFit fit = fit_dcc(spec.get(), fits, standard_errors == 1);
    if (!fit)
    {
        return 0;
    }
    check_dcc_fit(fit, shape);
    if (standard_errors == 2)
    {
        check_late_standard_errors(fit, fits, shape);
    }
    check_dcc_ahead(input, fit, shape.series);
    return 0;
}
