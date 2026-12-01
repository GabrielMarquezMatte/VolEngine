#include "capi/error.hpp"
#include "capi/handles.hpp"
#include "options/admission.hpp"
#include "options/implied_vol.hpp"
#include "options/surface.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

using ve::capi::guard;
using ve::capi::set_error;

namespace
{

// Applies change to a copy of the options and keeps it only when check finds nothing wrong with it.
template <typename Change, typename Check>
ve_status update(ve_surface_options* o, Change change, Check check)
{
    return guard(
        [&]
        {
            if (o == nullptr)
            {
                return set_error(VE_INVALID_HANDLE, "o must not be null");
            }
            ve_surface_options candidate = *o;
            change(candidate);
            if (const char* error = check(candidate))
            {
                return set_error(VE_INVALID_ARGUMENT, error);
            }
            *o = std::move(candidate);
            return VE_OK;
        });
}

template <typename T, typename Get>
ve_status read_view(const ve_surface* s, Get get, const T** data, size_t* len)
{
    return guard(
        [&]
        {
            if (s == nullptr)
            {
                return set_error(VE_INVALID_HANDLE, "s must not be null");
            }
            if (data == nullptr || len == nullptr)
            {
                return set_error(VE_INVALID_ARGUMENT, "data and len must not be null");
            }
            const std::vector<T>& values = get(*s);
            *data = values.data();
            *len = values.size();
            return VE_OK;
        });
}

ve_status indexed_error(const char* what, std::size_t index, const char* reason)
{
    return set_error(VE_INVALID_ARGUMENT, std::string(what) + " " + std::to_string(index) + ": " + reason);
}

// The columns of ve_surface_admit.
struct QuoteColumns
{
    const int32_t* side;
    const double* strike;
    const double* forward;
    const double* t;
    const double* days;
    const double* mid;
    const double* spread;
    const double* vol;
    const double* vega;
};

bool any_null(const QuoteColumns& c)
{
    return c.side == nullptr || c.strike == nullptr || c.forward == nullptr || c.t == nullptr || c.days == nullptr
        || c.mid == nullptr || c.spread == nullptr || c.vol == nullptr || c.vega == nullptr;
}

ve::options::Quote quote_at(const QuoteColumns& c, std::size_t i)
{
    return ve::options::Quote{.side = static_cast<ve::options::Side>(c.side[i]), .strike = c.strike[i],
                              .forward = c.forward[i], .t = c.t[i], .days = c.days[i], .mid = c.mid[i],
                              .spread = c.spread[i], .vol = c.vol[i], .vega = c.vega[i]};
}

ve_status admit_all(const ve::options::AdmissionRules& rules, std::size_t n, const QuoteColumns& columns,
                    int32_t* admitted, double* call_delta)
{
    for (std::size_t i = 0; i < n; ++i)
    {
        if (const char* error = ve::options::forward_error(columns.forward[i]))
        {
            return indexed_error("quote", i, error);
        }
    }
    for (std::size_t i = 0; i < n; ++i)
    {
        const auto delta = ve::options::admit(quote_at(columns, i), rules);
        admitted[i] = delta.has_value() ? 1 : 0;
        call_delta[i] = delta.value_or(std::numeric_limits<double>::quiet_NaN());
    }
    return VE_OK;
}

}

extern "C" ve_status ve_surface_options_create(ve_surface_options** out)
{
    return guard(
        [&]
        {
            if (out == nullptr)
            {
                return set_error(VE_INVALID_ARGUMENT, "out must not be null");
            }
            *out = nullptr;
            *out = new ve_surface_options{};
            return VE_OK;
        });
}

extern "C" ve_status ve_surface_options_set_admission(ve_surface_options* o, double min_premium,
                                                      double max_relative_spread, double min_days)
{
    const ve::options::AdmissionLimits limits{.min_premium = min_premium,
                                              .max_relative_spread = max_relative_spread, .min_days = min_days};
    return update(
        o, [&](ve_surface_options& c) { c.rules.limits = limits; },
        [](const ve_surface_options& c) { return ve::options::admission_limits_error(c.rules.limits); });
}

extern "C" ve_status ve_surface_options_set_vol_bracket(ve_surface_options* o, double low, double high)
{
    return update(
        o, [&](ve_surface_options& c) { c.rules.bracket = ve::options::Bracket{.low = low, .high = high}; },
        [](const ve_surface_options& c) { return ve::options::bracket_error(c.rules.bracket); });
}

extern "C" ve_status ve_surface_options_set_grid(ve_surface_options* o, const double* tenor_days, size_t tenors,
                                                 const double* deltas, size_t delta_count)
{
    if (o == nullptr)
    {
        return guard([] { return set_error(VE_INVALID_HANDLE, "o must not be null"); });
    }
    if ((tenors > 0 && tenor_days == nullptr) || (delta_count > 0 && deltas == nullptr))
    {
        return guard([] { return set_error(VE_INVALID_ARGUMENT, "the grid arrays must not be null"); });
    }
    return update(
        o,
        [&](ve_surface_options& c)
        {
            c.kernel.tenor_days.assign(tenor_days, tenor_days + tenors);
            c.kernel.deltas.assign(deltas, deltas + delta_count);
        },
        [](const ve_surface_options& c) { return ve::options::kernel_settings_error(c.kernel); });
}

extern "C" ve_status ve_surface_options_set_kernel(ve_surface_options* o, double tenor_bandwidth,
                                                   double delta_bandwidth, double min_coverage)
{
    return update(
        o,
        [&](ve_surface_options& c)
        {
            c.kernel.tenor_bandwidth = tenor_bandwidth;
            c.kernel.delta_bandwidth = delta_bandwidth;
            c.kernel.min_coverage = min_coverage;
        },
        [](const ve_surface_options& c) { return ve::options::kernel_settings_error(c.kernel); });
}

extern "C" void ve_surface_options_free(ve_surface_options* o)
{
    const std::unique_ptr<ve_surface_options> owner(o);
}

// NOLINTNEXTLINE(readability-function-size): the C ABI fixes this signature
extern "C" ve_status ve_surface_admit(const ve_surface_options* options, size_t n, const int32_t* side,
                                      const double* strike, const double* forward, const double* t,
                                      const double* days, const double* mid, const double* spread, const double* vol,
                                      const double* vega, int32_t* admitted, double* call_delta)
{
    return guard(
        [&]
        {
            const QuoteColumns columns{.side = side, .strike = strike, .forward = forward, .t = t, .days = days,
                                       .mid = mid, .spread = spread, .vol = vol, .vega = vega};
            if (n == 0)
            {
                return VE_OK;
            }
            if (any_null(columns) || admitted == nullptr || call_delta == nullptr)
            {
                return set_error(VE_INVALID_ARGUMENT, "with n > 0 no array may be null");
            }
            const ve::options::AdmissionRules defaults;
            const ve::options::AdmissionRules& rules = options == nullptr ? defaults : options->rules;
            return admit_all(rules, n, columns, admitted, call_delta);
        });
}

// NOLINTNEXTLINE(readability-function-size): the C ABI fixes this signature
extern "C" ve_status ve_surface_fit(const ve_surface_options* options, size_t n, const double* days,
                                    const double* call_delta, const double* vol, const double* vega,
                                    const int64_t* expiry, ve_surface** out)
{
    return guard(
        [&]
        {
            if (out == nullptr)
            {
                return set_error(VE_INVALID_ARGUMENT, "out must not be null");
            }
            *out = nullptr;
            const bool null_column = days == nullptr || call_delta == nullptr || vol == nullptr || vega == nullptr
                                  || expiry == nullptr;
            if (n > 0 && null_column)
            {
                return set_error(VE_INVALID_ARGUMENT, "with n > 0 no array may be null");
            }
            const ve::options::KernelColumns columns{.days = {days, n}, .call_delta = {call_delta, n},
                                                     .vol = {vol, n}, .vega = {vega, n}, .expiry = {expiry, n}};
            std::size_t index = 0;
            if (const char* error = ve::options::kernel_input_error(columns, index))
            {
                return indexed_error("input", index, error);
            }
            const ve::options::KernelSettings defaults;
            const ve::options::KernelSettings& settings = options == nullptr ? defaults : options->kernel;
            *out = new ve_surface{.surface = ve::options::fit_surface(columns, settings),
                                  .tenor_days = settings.tenor_days, .deltas = settings.deltas};
            return VE_OK;
        });
}

extern "C" ve_status ve_surface_vol(const ve_surface* s, const double** data, size_t* len)
{
    return read_view(s, [](const ve_surface& x) -> const auto& { return x.surface.vol; }, data, len);
}

extern "C" ve_status ve_surface_coverage(const ve_surface* s, const double** data, size_t* len)
{
    return read_view(s, [](const ve_surface& x) -> const auto& { return x.surface.coverage; }, data, len);
}

extern "C" ve_status ve_surface_option_counts(const ve_surface* s, const size_t** data, size_t* len)
{
    return read_view(s, [](const ve_surface& x) -> const auto& { return x.surface.options; }, data, len);
}

extern "C" ve_status ve_surface_expiry_counts(const ve_surface* s, const size_t** data, size_t* len)
{
    return read_view(s, [](const ve_surface& x) -> const auto& { return x.surface.expiries; }, data, len);
}

extern "C" ve_status ve_surface_atm(const ve_surface* s, const double** data, size_t* len)
{
    return read_view(s, [](const ve_surface& x) -> const auto& { return x.surface.atm; }, data, len);
}

extern "C" ve_status ve_surface_rr25(const ve_surface* s, const double** data, size_t* len)
{
    return read_view(s, [](const ve_surface& x) -> const auto& { return x.surface.rr25; }, data, len);
}

extern "C" ve_status ve_surface_bf25(const ve_surface* s, const double** data, size_t* len)
{
    return read_view(s, [](const ve_surface& x) -> const auto& { return x.surface.bf25; }, data, len);
}

extern "C" ve_status ve_surface_tenor_days(const ve_surface* s, const double** data, size_t* len)
{
    return read_view(s, [](const ve_surface& x) -> const auto& { return x.tenor_days; }, data, len);
}

extern "C" ve_status ve_surface_deltas(const ve_surface* s, const double** data, size_t* len)
{
    return read_view(s, [](const ve_surface& x) -> const auto& { return x.deltas; }, data, len);
}

extern "C" void ve_surface_free(ve_surface* s)
{
    const std::unique_ptr<ve_surface> owner(s);
}
