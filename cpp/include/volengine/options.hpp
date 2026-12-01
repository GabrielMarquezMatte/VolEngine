#ifndef VOLENGINE_CPP_OPTIONS_HPP
#define VOLENGINE_CPP_OPTIONS_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <vector>
#include <volengine/error.hpp>

// European options on Black-76 with two clocks (t for the vol, tau for the discount, both in years and both the
// caller's) and the volatility surface of one session (the IvyDB Gaussian kernel). Every function takes a batch as
// columns of the same length and makes one call to the library.
namespace ve::options
{

enum class Side : std::int32_t
{
    call = VE_OPTION_CALL,
    put = VE_OPTION_PUT,
};

enum class IvReason : std::int32_t
{
    ok = VE_IV_OK,
    expired = VE_IV_EXPIRED,
    below_intrinsic = VE_IV_BELOW_INTRINSIC,
    above_bound = VE_IV_ABOVE_BOUND,
    no_convergence = VE_IV_NO_CONVERGENCE,
};

// One value per option in every column.
struct Contracts
{
    std::span<const Side> side;
    std::span<const double> spot;
    std::span<const double> strike;
    std::span<const double> t;
    std::span<const double> tau;
    std::span<const double> rate;
};

// vega and rho per percentage point, vega_unit per unit of vol, theta over the step (dt, dtau).
struct Greeks
{
    std::vector<double> delta, gamma, vega, vega_unit, theta, rho;
};

// vol and vega_unit are NaN where reason is not ok.
struct ImpliedVols
{
    std::vector<double> vol, vega_unit;
    std::vector<IvReason> reason;
};

namespace detail
{

inline bool same_length(std::size_t n, std::initializer_list<std::size_t> sizes)
{
    return std::ranges::all_of(sizes, [n](std::size_t size) { return size == n; });
}

inline Error mismatched()
{
    return Error{Status::invalid_argument, "every column needs one value per option"};
}

inline std::vector<std::int32_t> sides(std::span<const Side> side)
{
    std::vector<std::int32_t> codes(side.size());
    std::ranges::transform(side, codes.begin(), [](Side s) { return static_cast<std::int32_t>(s); });
    return codes;
}

inline bool consistent(const Contracts& c, std::size_t other)
{
    return same_length(c.side.size(), {c.spot.size(), c.strike.size(), c.t.size(), c.tau.size(), c.rate.size(), other});
}

} // namespace detail

inline Result<std::vector<double>> price(const Contracts& c, std::span<const double> vol)
{
    if (!detail::consistent(c, vol.size()))
    {
        return std::unexpected(detail::mismatched());
    }
    const auto side = detail::sides(c.side);
    std::vector<double> out(side.size());
    if (auto done = ve::detail::check(ve_option_price(side.size(), side.data(), c.spot.data(), c.strike.data(),
                                                      c.t.data(), c.tau.data(), c.rate.data(), vol.data(), out.data()));
        !done)
    {
        return ve::detail::failure(done);
    }
    return out;
}

inline Result<Greeks> greeks(const Contracts& c, std::span<const double> vol, std::span<const double> dt,
                             std::span<const double> dtau)
{
    if (!detail::consistent(c, vol.size()) || !detail::same_length(vol.size(), {dt.size(), dtau.size()}))
    {
        return std::unexpected(detail::mismatched());
    }
    const auto side = detail::sides(c.side);
    const std::size_t n = side.size();
    std::vector<double> out(6 * n);
    if (auto done = ve::detail::check(ve_option_greeks(n, side.data(), c.spot.data(), c.strike.data(), c.t.data(),
                                                       c.tau.data(), c.rate.data(), vol.data(), dt.data(), dtau.data(),
                                                       out.data()));
        !done)
    {
        return ve::detail::failure(done);
    }
    auto column = [&](int greek)
    {
        const auto first = out.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(greek) * n);
        return std::vector<double>(first, first + static_cast<std::ptrdiff_t>(n));
    };
    return Greeks{.delta = column(VE_GREEK_DELTA), .gamma = column(VE_GREEK_GAMMA), .vega = column(VE_GREEK_VEGA),
                  .vega_unit = column(VE_GREEK_VEGA_UNIT), .theta = column(VE_GREEK_THETA),
                  .rho = column(VE_GREEK_RHO)};
}

// The vol in [low, high] of each premium, or the reason it has none.
inline Result<ImpliedVols> implied_vol(const Contracts& c, std::span<const double> premium, double low = 0.001,
                                       double high = 5.0)
{
    if (!detail::consistent(c, premium.size()))
    {
        return std::unexpected(detail::mismatched());
    }
    const auto side = detail::sides(c.side);
    const std::size_t n = side.size();
    ImpliedVols solved{.vol = std::vector<double>(n), .vega_unit = std::vector<double>(n), .reason = {}};
    std::vector<std::int32_t> reason(n);
    if (auto done = ve::detail::check(ve_option_implied_vol(n, side.data(), c.spot.data(), c.strike.data(),
                                                            c.t.data(), c.tau.data(), c.rate.data(), premium.data(),
                                                            low, high, solved.vol.data(), solved.vega_unit.data(),
                                                            reason.data()));
        !done)
    {
        return ve::detail::failure(done);
    }
    solved.reason.resize(n);
    std::ranges::transform(reason, solved.reason.begin(), [](std::int32_t r) { return static_cast<IvReason>(r); });
    return solved;
}

// The admission limits, the vol bracket, the grid and the kernel of a surface; the defaults are the library's.
struct SurfaceOptions
{
    double min_premium = 0.01;
    double max_relative_spread = 0.5;
    double min_days = 7.0;
    double low = 0.001;
    double high = 5.0;
    std::vector<double> tenor_days{30.0, 60.0, 91.0, 122.0, 152.0, 182.0, 273.0, 365.0};
    // 0.10 to 0.90 by 0.05, computed as k / 20 like the library's grid.
    std::vector<double> deltas = []
    {
        std::vector<double> grid;
        for (int k = 2; k <= 18; ++k)
        {
            grid.push_back(k / 20.0);
        }
        return grid;
    }();
    double tenor_bandwidth = 0.1;
    double delta_bandwidth = 0.01;
    double min_coverage = 0.5;

    Result<ve::detail::Owned<ve_surface_options, ve_surface_options_free>> make_handle() const
    {
        ve_surface_options* raw = nullptr;
        if (auto created = ve::detail::check(ve_surface_options_create(&raw)); !created)
        {
            return ve::detail::failure(created);
        }
        ve::detail::Owned<ve_surface_options, ve_surface_options_free> handle{raw};
        auto applied =
            ve::detail::check(ve_surface_options_set_admission(raw, min_premium, max_relative_spread, min_days))
                .and_then([&] { return ve::detail::check(ve_surface_options_set_vol_bracket(raw, low, high)); })
                .and_then(
                    [&]
                    {
                        return ve::detail::check(ve_surface_options_set_grid(raw, tenor_days.data(), tenor_days.size(),
                                                                             deltas.data(), deltas.size()));
                    })
                .and_then(
                    [&]
                    {
                        return ve::detail::check(
                            ve_surface_options_set_kernel(raw, tenor_bandwidth, delta_bandwidth, min_coverage));
                    });
        if (!applied)
        {
            return ve::detail::failure(applied);
        }
        return handle;
    }
};

// One quote per value: spread = ask - bid, days the calendar days and t the vol-clock years to expiry, vol and vega
// at the quote's mid (vega in any positive scale).
struct Quotes
{
    std::span<const Side> side;
    std::span<const double> strike, forward, t, days, mid, spread, vol, vega;
};

// call_delta is NaN where the quote is refused.
struct Admission
{
    std::vector<bool> admitted;
    std::vector<double> call_delta;
};

inline Result<Admission> admit(const Quotes& q, const SurfaceOptions& options = {})
{
    const std::size_t n = q.side.size();
    if (!detail::same_length(n, {q.strike.size(), q.forward.size(), q.t.size(), q.days.size(), q.mid.size(),
                                 q.spread.size(), q.vol.size(), q.vega.size()}))
    {
        return std::unexpected(detail::mismatched());
    }
    auto handle = options.make_handle();
    if (!handle)
    {
        return std::unexpected(handle.error());
    }
    const auto side = detail::sides(q.side);
    std::vector<std::int32_t> admitted(n);
    Admission admission{.admitted = {}, .call_delta = std::vector<double>(n)};
    if (auto done = ve::detail::check(ve_surface_admit(handle->get(), n, side.data(), q.strike.data(), q.forward.data(),
                                                       q.t.data(), q.days.data(), q.mid.data(), q.spread.data(),
                                                       q.vol.data(), q.vega.data(), admitted.data(),
                                                       admission.call_delta.data()));
        !done)
    {
        return ve::detail::failure(done);
    }
    admission.admitted.assign(admitted.begin(), admitted.end());
    return admission;
}

// The admitted inputs of one session; expiry only tells expiries apart.
struct KernelInputs
{
    std::span<const double> days, call_delta, vol, vega;
    std::span<const std::int64_t> expiry;
};

// Grids of tenor_days x deltas values, a row per tenor; a null point is NaN.
struct Surface
{
    std::vector<double> tenor_days, deltas, vol, coverage;
    std::vector<std::size_t> option_counts, expiry_counts;
    std::vector<double> atm, rr25, bf25;
};

namespace detail
{

template <class T>
Result<std::vector<T>> copy(const ve_surface* s, ve_status (*read)(const ve_surface*, const T**, std::size_t*))
{
    const T* data = nullptr;
    std::size_t length = 0;
    if (auto done = ve::detail::check(read(s, &data, &length)); !done)
    {
        return ve::detail::failure(done);
    }
    return std::vector<T>(data, data + length);
}

inline Result<Surface> read_surface(const ve_surface* s)
{
    Surface out;
    auto read = [&](auto& field, auto function)
    {
        return copy(s, function).transform([&](auto values) { field = std::move(values); });
    };
    auto done = read(out.tenor_days, ve_surface_tenor_days)
                    .and_then([&] { return read(out.deltas, ve_surface_deltas); })
                    .and_then([&] { return read(out.vol, ve_surface_vol); })
                    .and_then([&] { return read(out.coverage, ve_surface_coverage); })
                    .and_then([&] { return read(out.option_counts, ve_surface_option_counts); })
                    .and_then([&] { return read(out.expiry_counts, ve_surface_expiry_counts); })
                    .and_then([&] { return read(out.atm, ve_surface_atm); })
                    .and_then([&] { return read(out.rr25, ve_surface_rr25); })
                    .and_then([&] { return read(out.bf25, ve_surface_bf25); });
    if (!done)
    {
        return std::unexpected(done.error());
    }
    return out;
}

} // namespace detail

// The surface of one session. It copies what it needs: the result outlives every handle.
inline Result<Surface> fit_surface(const KernelInputs& in, const SurfaceOptions& options = {})
{
    const std::size_t n = in.days.size();
    if (!detail::same_length(n, {in.call_delta.size(), in.vol.size(), in.vega.size(), in.expiry.size()}))
    {
        return std::unexpected(detail::mismatched());
    }
    auto handle = options.make_handle();
    if (!handle)
    {
        return std::unexpected(handle.error());
    }
    ve_surface* raw = nullptr;
    if (auto done = ve::detail::check(ve_surface_fit(handle->get(), n, in.days.data(), in.call_delta.data(),
                                                     in.vol.data(), in.vega.data(), in.expiry.data(), &raw));
        !done)
    {
        return ve::detail::failure(done);
    }
    const ve::detail::Owned<ve_surface, ve_surface_free> surface{raw};
    return detail::read_surface(surface.get());
}

} // namespace ve::options

#endif
