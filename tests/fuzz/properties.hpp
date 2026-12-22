#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <format>
#include <iostream>
#include <span>
#include <string_view>
#include <utility>
#include <volengine/volengine.h>

namespace ve::fuzz
{

// Reports a broken property and stops, which the fuzzer and the replay both record as a failure of this
// input.
template <class... Arguments>
[[noreturn]] void fail(std::format_string<Arguments...> format, Arguments&&... arguments)
{
    std::cerr << "PROPERTY: " << std::format(format, std::forward<Arguments>(arguments)...) << std::endl;
    std::abort();
}

// Every call may refuse its input, with a message; none may fail inside the library.
inline void check_status(std::string_view call, ve_status status)
{
    if (status == VE_OK)
    {
        return;
    }
    const std::string_view message = ve_last_error();
    if (status == VE_INTERNAL_ERROR || status == VE_OUT_OF_MEMORY || message.empty())
    {
        fail("{}: status {} '{}'", call, status, message);
    }
}

// What an output holds before a call: a refused call must leave it there.
constexpr double kUntouched = 7.25;

inline bool untouched(std::span<const double> values)
{
    return std::ranges::all_of(values,
                               [](double value)
                               {
                                   return value == kUntouched;
                               });
}

inline bool all_finite(std::span<const double> values)
{
    return std::ranges::all_of(values,
                               [](double value)
                               {
                                   return std::isfinite(value);
                               });
}

inline bool has_nan(std::span<const double> values)
{
    return std::ranges::any_of(values,
                               [](double value)
                               {
                                   return std::isnan(value);
                               });
}

// The sigma and the level (mean or return) of consecutive paths of `horizon` steps.
struct Steps
{
    std::span<const double> sigma;
    std::span<const double> level;
    std::size_t horizon;
};

// Whether a path left the doubles by step `last`: a sigma at 0 or infinity, or an infinite level.
inline bool left_the_doubles(const Steps& steps, std::size_t last)
{
    for (std::size_t k = last - last % steps.horizon; k <= last; ++k)
    {
        if (steps.sigma[k] == 0.0 || std::isinf(steps.sigma[k]) || std::isinf(steps.level[k]))
        {
            return true;
        }
    }
    return false;
}

// A NaN is an answer only in a path that left the doubles, where infinities can cancel.
inline void check_steps(std::string_view call, const Steps& steps, std::span<const double> values)
{
    for (std::size_t i = 0; i < values.size(); ++i)
    {
        if (std::isnan(values[i]) && !left_the_doubles(steps, i))
        {
            fail("{}: NaN with VE_OK at step {} of a path of ordinary values", call, i % steps.horizon);
        }
    }
}

// The output of a call that promises finite values, or an untouched output when it refuses.
inline void check_output(std::string_view call, ve_status status, std::span<const double> output)
{
    check_status(call, status);
    if (status == VE_OK && !all_finite(output))
    {
        fail("{}: VE_OK with a value that is not finite", call);
    }
    if (status != VE_OK && !untouched(output))
    {
        fail("{}: refused, but wrote its output", call);
    }
}

} // namespace ve::fuzz
