#pragma once

#include "properties.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>
#include <volengine/volengine.h>

namespace ve::fuzz
{

template <auto Free> struct Release
{
    template <class T> void operator()(T* handle) const
    {
        Free(handle);
    }
};

template <class T, void (*Free)(T*)> using Handle = std::unique_ptr<T, Release<Free>>;

using Context = Handle<ve_context, ve_context_free>;
using Spec = Handle<ve_spec, ve_spec_free>;
using FitOptions = Handle<ve_fit_options, ve_fit_options_free>;
using Panel = Handle<ve_panel, ve_panel_free>;
using Batch = Handle<ve_batch, ve_batch_free>;
using Fit = Handle<ve_fit, ve_fit_free>;
using Forecast = Handle<ve_forecast, ve_forecast_free>;
using SimOptions = Handle<ve_sim_options, ve_sim_options_free>;
using Sim = Handle<ve_sim, ve_sim_free>;
using DccSpec = Handle<ve_dcc_spec, ve_dcc_spec_free>;
using DccOptions = Handle<ve_dcc_options, ve_dcc_options_free>;
using DccBatch = Handle<ve_dcc_batch, ve_dcc_batch_free>;
using DccFit = Handle<ve_dcc_fit, ve_dcc_fit_free>;
using DccFuture = Handle<ve_dcc_future, ve_dcc_future_free>;
using DccForecast = Handle<ve_dcc_forecast, ve_dcc_forecast_free>;
using DccSim = Handle<ve_dcc_sim, ve_dcc_sim_free>;

// Takes what a *_create call left in its output: a handle when it returned VE_OK, and only then.
template <class Owner> Owner created(std::string_view call, ve_status status, typename Owner::pointer handle)
{
    check_status(call, status);
    if ((status == VE_OK) != (handle != nullptr))
    {
        fail("{}: status {} with a {} handle", call, status, handle == nullptr ? "null" : "live");
    }
    return Owner(handle);
}

// One context for every input, with one thread, so that a failure repeats.
inline ve_context* shared_context()
{
    static const Context context = []
    {
        ve_context* raw = nullptr;
        const ve_status status = ve_context_create(&raw);
        Context owner = created<Context>("ve_context_create", status, raw);
        check_status("ve_context_set_threads", ve_context_set_threads(owner.get(), 1));
        return owner;
    }();
    return context.get();
}

// The values of a view, which must have the length the call documents.
template <class Owner, class Result>
std::span<const double> view(std::string_view call, ve_status (*read)(const Result*, const double**, size_t*),
                             const Owner& owner, std::size_t expected)
{
    const double* data = nullptr;
    std::size_t length = 0;
    const ve_status status = read(owner.get(), &data, &length);
    check_status(call, status);
    if (status != VE_OK || length != expected)
    {
        fail("{}: status {}, {} values instead of {}", call, status, length, expected);
    }
    return {data, length};
}

// A result may overflow to infinity, but is never NaN.
template <class Owner, class Result>
void check_view(std::string_view call, ve_status (*read)(const Result*, const double**, size_t*),
                const Owner& owner, std::size_t expected)
{
    if (has_nan(view(call, read, owner, expected)))
    {
        fail("{}: NaN with VE_OK", call);
    }
}

} // namespace ve::fuzz
