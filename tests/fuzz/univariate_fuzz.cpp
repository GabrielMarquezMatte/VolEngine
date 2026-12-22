// Univariate fits through the C interface: any spec over a short panel, then every accessor, the
// diagnostics, the forecast and the simulation.

#include "handles.hpp"
#include "input.hpp"
#include "properties.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <utility>
#include <vector>
#include <volengine/volengine.h>

namespace
{

using ve::fuzz::check_status;
using ve::fuzz::check_steps;
using ve::fuzz::created;
using ve::fuzz::fail;
using ve::fuzz::Input;
using Column = std::vector<double>;

constexpr int kModels = 15;
constexpr int kDistributions = 8;
constexpr std::array<const char*, 22> kNames{"mu",     "omega",  "alpha1",   "beta1",  "gamma1", "delta",
                                             "skew",   "shape",  "ghlambda", "eta11",  "eta21",  "lambda",
                                             "ar1",    "ma1",    "archm",    "arfima", "alpha2", "beta2",
                                             "gamma2", "mxreg1", "vxreg1",   "none"};

std::size_t size_of(int value)
{
    return static_cast<std::size_t>(value);
}

// How the values of a panel are drawn.
enum class Values
{
    Any,
    Constant,
    Sparse,
    Bounded,
    Scaled,
};

class ValueSource
{
  public:
    explicit ValueSource(Input& input)
        : kind_(kKinds[size_of(input.pick(static_cast<int>(kKinds.size())))]),
          scale_(std::pow(10.0, 10 * input.pick(61) - 300))
    {
    }

    double next(Input& input) const
    {
        switch (kind_)
        {
            case Values::Any:
                return input.any();
            case Values::Constant:
                return scale_;
            case Values::Sparse:
                return input.one_in(3) ? input.bounded() : 0.0;
            case Values::Scaled:
                return scale_ * input.bounded();
            default:
                return input.bounded();
        }
    }

  private:
    static constexpr std::array<Values, 8> kKinds{Values::Bounded, Values::Any,    Values::Constant,
                                                  Values::Sparse,  Values::Scaled, Values::Scaled,
                                                  Values::Bounded, Values::Bounded};
    Values kind_;
    double scale_;
};

// A rows x columns panel in C order, in Fortran order, or with its rows reversed, over a buffer of its exact
// size.
class Table
{
  public:
    Table(Input& input, std::size_t rows, std::size_t columns) : data_(rows * columns)
    {
        const ValueSource source(input);
        std::ranges::generate(data_,
                              [&]
                              {
                                  return source.next(input);
                              });
        const auto width = static_cast<std::ptrdiff_t>(columns);
        const auto height = static_cast<std::ptrdiff_t>(rows);
        const int layout = data_.empty() ? 0 : input.pick(3);
        const std::ptrdiff_t first = layout == 2 ? (height - 1) * width : 0;
        ve_panel* raw = nullptr;
        const ve_status status = ve_panel_create(data_.data() + first, rows, columns, &raw);
        panel_ = created<ve::fuzz::Panel>("ve_panel_create", status, raw);
        if (layout == 1)
        {
            check_status("ve_panel_set_strides", ve_panel_set_strides(panel_.get(), 1, height));
        }
        if (layout == 2)
        {
            check_status("ve_panel_set_strides", ve_panel_set_strides(panel_.get(), -width, 1));
        }
    }

    ve_panel* handle() const
    {
        return panel_.get();
    }

  private:
    Column data_;
    ve::fuzz::Panel panel_;
};

// The regressors of a spec over `rows` rows: null when the spec has none.
class Regressors
{
  public:
    Regressors(Input& input, std::size_t rows, std::size_t mean, std::size_t variance)
    {
        tables_.reserve(2);
        mean_ = add(input, rows, mean);
        variance_ = add(input, rows, variance);
    }

    const ve_panel* mean() const
    {
        return mean_;
    }

    const ve_panel* variance() const
    {
        return variance_;
    }

  private:
    const ve_panel* add(Input& input, std::size_t rows, std::size_t columns)
    {
        if (columns == 0)
        {
            return nullptr;
        }
        return tables_.emplace_back(input, rows, columns).handle();
    }

    std::vector<Table> tables_;
    const ve_panel* mean_ = nullptr;
    const ve_panel* variance_ = nullptr;
};

struct Model
{
    ve::fuzz::Spec spec;
    std::size_t mean_regressors = 0;
    std::size_t variance_regressors = 0;
};

void set_parameters(Input& input, ve_spec* spec)
{
    for (int count = input.pick(4); count > 0; --count)
    {
        const auto set = input.one_in(2) ? ve_spec_set_fixed : ve_spec_set_start;
        const char* name = kNames[size_of(input.pick(static_cast<int>(kNames.size())))];
        check_status("ve_spec_set_fixed or _start", set(spec, name, input.any()));
    }
}

Model read_model(Input& input)
{
    ve_spec* raw = nullptr;
    const ve_status status = ve_spec_create(input.pick(kModels), &raw);
    Model model{.spec = created<ve::fuzz::Spec>("ve_spec_create", status, raw)};
    check_status("ve_spec_set_dist", ve_spec_set_dist(raw, input.pick(kDistributions)));
    check_status("ve_spec_set_order", ve_spec_set_order(raw, input.pick(4), input.pick(4)));
    check_status("ve_spec_set_arma", ve_spec_set_arma(raw, input.pick(3), input.pick(3)));
    check_status("ve_spec_set_include_mean", ve_spec_set_include_mean(raw, input.pick(2)));
    if (input.pick(4) == 1)
    {
        check_status("ve_spec_set_archm", ve_spec_set_archm(raw, input.pick(4)));
    }
    if (input.pick(4) == 1)
    {
        check_status("ve_spec_set_arfima", ve_spec_set_arfima(raw, 1));
    }
    if (input.pick(4) == 1)
    {
        check_status("ve_spec_set_variance_targeting", ve_spec_set_variance_targeting(raw, 1));
    }
    if (input.pick(4) == 1)
    {
        model.mean_regressors = size_of(input.pick(3));
        model.variance_regressors = size_of(input.pick(3));
    }
    check_status("ve_spec_set_mxreg", ve_spec_set_mxreg(raw, static_cast<int32_t>(model.mean_regressors)));
    check_status("ve_spec_set_vxreg",
                 ve_spec_set_vxreg(raw, static_cast<int32_t>(model.variance_regressors)));
    set_parameters(input, raw);
    return model;
}

ve::fuzz::FitOptions read_fit_options(Input& input)
{
    ve_fit_options* raw = nullptr;
    const ve_status status = ve_fit_options_create(&raw);
    ve::fuzz::FitOptions options = created<ve::fuzz::FitOptions>("ve_fit_options_create", status, raw);
    check_status("ve_fit_options_set_max_iter", ve_fit_options_set_max_iter(raw, 1 + input.pick(8)));
    check_status("ve_fit_options_set_var_init", ve_fit_options_set_var_init(raw, input.pick(2)));
    check_status("ve_fit_options_set_standard_errors",
                 ve_fit_options_set_standard_errors(raw, input.one_in(4) ? 1 : 0));
    return options;
}

// Fits every series with the same model: `fits` has one handle per series, or none when the batch is refused.
class Fits
{
  public:
    Fits(Input& input, const Model& model)
        : rows_(size_of(input.pick(65))), series_(size_of(1 + input.pick(2))), lengths_(series_, rows_),
          options_(read_fit_options(input)),
          regressors_(input, rows_, model.mean_regressors, model.variance_regressors),
          data_(input, rows_, series_)
    {
        set_ranges(input);
        run(model);
    }

    const std::vector<ve::fuzz::Fit>& handles() const
    {
        return fits_;
    }

    std::size_t length(std::size_t series) const
    {
        return lengths_[series];
    }

  private:
    void set_ranges(Input& input)
    {
        if (input.pick(4) != 1)
        {
            return;
        }
        std::vector<std::size_t> starts(series_);
        std::vector<std::size_t> lengths(series_);
        for (std::size_t j = 0; j < series_; ++j)
        {
            starts[j] = size_of(input.pick(65));
            lengths[j] = size_of(input.pick(65));
        }
        const ve_status status = ve_panel_set_ranges(data_.handle(), starts.data(), lengths.data());
        check_status("ve_panel_set_ranges", status);
        if (status == VE_OK)
        {
            lengths_ = lengths;
        }
    }

    ve::fuzz::Batch make_batch(const Model& model) const
    {
        ve_batch* raw = nullptr;
        const ve_status status = ve_batch_create(&raw);
        ve::fuzz::Batch batch = created<ve::fuzz::Batch>("ve_batch_create", status, raw);
        const ve_spec* spec = model.spec.get();
        const std::array<std::size_t, 2> specs{0, 0};
        const std::array<std::size_t, 2> columns{0, 1};
        const std::array<const ve_panel*, 2> mean{regressors_.mean(), regressors_.mean()};
        const std::array<const ve_panel*, 2> variance{regressors_.variance(), regressors_.variance()};
        check_status("ve_batch_set_specs", ve_batch_set_specs(raw, &spec, 1));
        check_status("ve_batch_set_panel", ve_batch_set_panel(raw, data_.handle()));
        check_status("ve_batch_set_options", ve_batch_set_options(raw, options_.get()));
        check_status("ve_batch_set_jobs", ve_batch_set_jobs(raw, specs.data(), columns.data(), series_));
        check_status("ve_batch_set_regressors",
                     ve_batch_set_regressors(raw, mean.data(), variance.data(), series_));
        return batch;
    }

    void run(const Model& model)
    {
        const ve::fuzz::Batch batch = make_batch(model);
        std::vector<ve_fit*> raw(series_, nullptr);
        const ve_status status =
            ve_fit_batch_with_cancel(ve::fuzz::shared_context(), batch.get(), nullptr, raw.data());
        for (ve_fit* fit : raw)
        {
            ve::fuzz::Fit owner = created<ve::fuzz::Fit>("ve_fit_batch_with_cancel", status, fit);
            if (owner)
            {
                fits_.push_back(std::move(owner));
            }
        }
    }

    std::size_t rows_;
    std::size_t series_;
    std::vector<std::size_t> lengths_;
    ve::fuzz::FitOptions options_;
    Regressors regressors_;
    Table data_;
    std::vector<ve::fuzz::Fit> fits_;
};

// A fit that ended well has finite estimates, log-likelihood and series.
void check_usable_fit(const ve::fuzz::Fit& fit, const Column& estimates, std::size_t length)
{
    double loglik = 0.0;
    check_status("ve_fit_loglik", ve_fit_loglik(fit.get(), &loglik));
    if (!std::isfinite(loglik) || !ve::fuzz::all_finite(estimates))
    {
        fail("usable fit with log-likelihood {} or an estimate that is not finite", loglik);
    }
    const std::span<const double> sigma = ve::fuzz::view("ve_fit_sigma", ve_fit_sigma, fit, length);
    if (!ve::fuzz::all_finite(sigma) || std::ranges::any_of(sigma,
                                                            [](double value)
                                                            {
                                                                return !(value > 0.0);
                                                            }))
    {
        fail("usable fit with a sigma that is not finite and positive");
    }
    ve::fuzz::check_view("ve_fit_residuals", ve_fit_residuals, fit, length);
    ve::fuzz::check_view("ve_fit_std_residuals", ve_fit_std_residuals, fit, length);
    ve::fuzz::check_view("ve_fit_fitted", ve_fit_fitted, fit, length);
}

void read_inference(const ve::fuzz::Fit& fit, std::size_t count)
{
    Column values(count);
    for (int kind : {VE_SE_HESSIAN, VE_SE_ROBUST})
    {
        check_status("ve_fit_std_errors", ve_fit_std_errors(fit.get(), kind, values.data()));
        check_status("ve_fit_t_values", ve_fit_t_values(fit.get(), kind, values.data()));
        check_status("ve_fit_p_values", ve_fit_p_values(fit.get(), kind, values.data()));
    }
    for (int which = 0; which < 4; ++which)
    {
        double criterion = 0.0;
        check_status("ve_fit_criterion", ve_fit_criterion(fit.get(), which, which % 2, &criterion));
    }
}

// The statistics may be NaN, as the header says; only the calls are checked.
void read_diagnostics(Input& input, const ve::fuzz::Fit& fit, std::size_t count)
{
    std::array<double, 8> pair{};
    Column individual(count);
    std::vector<int32_t> estimated(count);
    const std::size_t lag = size_of(input.pick(9));
    const std::size_t degrees = size_of(input.pick(5));
    check_status("ve_fit_nyblom", ve_fit_nyblom(fit.get(), individual.data(), pair.data(), estimated.data()));
    check_status("ve_fit_ljung_box", ve_fit_ljung_box(fit.get(), input.pick(2), lag, degrees, pair.data()));
    check_status("ve_fit_arch_lm", ve_fit_arch_lm(fit.get(), lag, degrees, pair.data()));
    check_status("ve_fit_sign_bias", ve_fit_sign_bias(fit.get(), pair.data()));
    check_status("ve_fit_gof", ve_fit_gof(fit.get(), size_of(input.pick(12)), pair.data()));
}

// Extreme regressors of the horizon give a NaN in one step, through a negative sigma2 or infinities that cancel, so
// with them only the calls are checked.
bool has_regressors(const Regressors& regressors)
{
    return regressors.mean() != nullptr || regressors.variance() != nullptr;
}

void check_forecast(const ve::fuzz::Fit& fit, std::size_t horizon, const Regressors& regressors)
{
    ve_forecast* raw = nullptr;
    const ve_status status =
        ve_forecast_create(fit.get(), horizon, regressors.mean(), regressors.variance(), &raw);
    const ve::fuzz::Forecast forecast = created<ve::fuzz::Forecast>("ve_forecast_create", status, raw);
    if (!forecast)
    {
        return;
    }
    const auto sigma = ve::fuzz::view("ve_forecast_sigma", ve_forecast_sigma, forecast, horizon);
    const auto mean = ve::fuzz::view("ve_forecast_mean", ve_forecast_mean, forecast, horizon);
    const auto total = ve::fuzz::view("ve_forecast_cumulative_mean", ve_forecast_cumulative_mean, forecast, horizon);
    const auto spread =
        ve::fuzz::view("ve_forecast_cumulative_sigma", ve_forecast_cumulative_sigma, forecast, horizon);
    if (has_regressors(regressors))
    {
        return;
    }
    const ve::fuzz::Steps steps{sigma, mean, horizon};
    check_steps("ve_forecast_sigma", steps, sigma);
    check_steps("ve_forecast_mean", steps, mean);
    check_steps("ve_forecast_cumulative_mean", steps, total);
    check_steps("ve_forecast_cumulative_sigma", steps, spread);
}

struct SimShape
{
    std::size_t paths = 0;
    std::size_t horizon = 0;
    bool checkpoints = false;
};

ve::fuzz::SimOptions make_sim_options(Input& input, const SimShape& shape, const Regressors& regressors)
{
    ve_sim_options* raw = nullptr;
    const ve_status status = ve_sim_options_create(shape.horizon, shape.paths, input.byte(), &raw);
    ve::fuzz::SimOptions options = created<ve::fuzz::SimOptions>("ve_sim_options_create", status, raw);
    check_status("ve_sim_options_set_regressors",
                 ve_sim_options_set_regressors(raw, regressors.mean(), regressors.variance()));
    if (shape.checkpoints)
    {
        check_status("ve_sim_options_set_checkpoints",
                     ve_sim_options_set_checkpoints(raw, &shape.horizon, 1));
    }
    return options;
}

void check_sim(const ve::fuzz::Sim& sim, const SimShape& shape, const Regressors& regressors)
{
    if (!sim)
    {
        return;
    }
    // The sums at the checkpoints come without the steps that would explain a NaN.
    if (shape.checkpoints)
    {
        ve::fuzz::view("ve_sim_cumulative", ve_sim_cumulative, sim, shape.paths);
        return;
    }
    const std::size_t cells = shape.paths * shape.horizon;
    const auto returns = ve::fuzz::view("ve_sim_returns", ve_sim_returns, sim, cells);
    const auto sigma = ve::fuzz::view("ve_sim_sigma", ve_sim_sigma, sim, cells);
    if (!has_regressors(regressors))
    {
        check_steps("ve_sim_returns", {sigma, returns, shape.horizon}, returns);
        check_steps("ve_sim_sigma", {sigma, returns, shape.horizon}, sigma);
    }
}

void check_fit(Input& input, const ve::fuzz::Fit& fit, std::size_t length, const Model& model)
{
    int32_t outcome = 0;
    std::size_t count = 0;
    check_status("ve_fit_status", ve_fit_status(fit.get(), &outcome));
    check_status("ve_fit_param_count", ve_fit_param_count(fit.get(), &count));
    Column estimates(count);
    check_status("ve_fit_estimates", ve_fit_estimates(fit.get(), estimates.data()));
    if (outcome == VE_FIT_CONVERGED || outcome == VE_FIT_MAX_ITER)
    {
        check_usable_fit(fit, estimates, length);
    }
    read_inference(fit, count);
    read_diagnostics(input, fit, count);
    const SimShape shape{size_of(1 + input.pick(3)), size_of(1 + input.pick(6)), input.pick(3) == 1};
    const Regressors future(input, shape.horizon, model.mean_regressors, model.variance_regressors);
    check_forecast(fit, shape.horizon, future);
    const ve::fuzz::SimOptions options = make_sim_options(input, shape, future);
    ve_sim* raw = nullptr;
    const ve_status status =
        ve_simulate_fit_with_cancel(ve::fuzz::shared_context(), fit.get(), options.get(), nullptr, &raw);
    check_sim(created<ve::fuzz::Sim>("ve_simulate_fit_with_cancel", status, raw), shape, future);
}

void check_spec_simulation(Input& input, const Model& model)
{
    const SimShape shape{size_of(1 + input.pick(3)), size_of(1 + input.pick(6)), input.pick(3) == 1};
    const Regressors future(input, shape.horizon, model.mean_regressors, model.variance_regressors);
    const ve::fuzz::SimOptions options = make_sim_options(input, shape, future);
    ve_sim* raw = nullptr;
    const ve_status status = ve_simulate_spec_with_cancel(ve::fuzz::shared_context(), model.spec.get(),
                                                          options.get(), nullptr, &raw);
    check_sim(created<ve::fuzz::Sim>("ve_simulate_spec_with_cancel", status, raw), shape, future);
}

// Fixes every parameter a fit has at its estimate, so that the spec can be simulated.
void fix_estimates(const ve::fuzz::Fit& fit, const Model& model)
{
    std::size_t count = 0;
    check_status("ve_fit_param_count", ve_fit_param_count(fit.get(), &count));
    Column estimates(count);
    check_status("ve_fit_estimates", ve_fit_estimates(fit.get(), estimates.data()));
    for (std::size_t i = 0; i < count; ++i)
    {
        const char* name = nullptr;
        check_status("ve_fit_param_name", ve_fit_param_name(fit.get(), i, &name));
        check_status("ve_spec_set_fixed", ve_spec_set_fixed(model.spec.get(), name, estimates[i]));
    }
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size)
{
    Input input(data, size);
    const Model model = read_model(input);
    const Fits fits(input, model);
    for (std::size_t j = 0; j < fits.handles().size(); ++j)
    {
        check_fit(input, fits.handles()[j], fits.length(j), model);
    }
    if (!fits.handles().empty())
    {
        fix_estimates(fits.handles().front(), model);
    }
    check_spec_simulation(input, model);
    return 0;
}
