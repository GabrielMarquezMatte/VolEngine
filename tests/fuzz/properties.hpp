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
