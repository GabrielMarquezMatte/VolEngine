#include "options/admission.hpp"
#include "options/black76.hpp"
#include "options/implied_vol.hpp"
#include "options/surface.hpp"

#include <benchmark/benchmark.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>
#include <volengine/volengine.h>

namespace
{

using ve::options::Contract;
using ve::options::Side;

// [0, 1) from a fixed-seed engine: the draw does not depend on the standard library's distributions.
double uniform(std::mt19937_64& engine)
{
    return static_cast<double>(engine() >> 11) * 0x1.0p-53;
}

struct PricedContract
{
    Contract contract;
    double vol;
    double premium;
};

// 1000 contracts on S = 30 with K from 0.6 to 1.6 S, t from a week to two years, tau = 1.45 t, r = 0.1375 and vol
// 0.1 to 1.0.
std::vector<PricedContract> contracts()
{
    std::mt19937_64 engine(20261201);
    std::vector<PricedContract> out;
    for (int i = 0; i < 1000; ++i)
    {
        const double t = (7.0 / 252.0) + (2.0 * uniform(engine));
        const Contract contract{.side = i % 2 == 0 ? Side::call : Side::put, .spot = 30.0,
                                .strike = 30.0 * (0.6 + uniform(engine)), .t = t, .tau = 1.45 * t, .rate = 0.1375};
        const double vol = 0.1 + (0.9 * uniform(engine));
        out.push_back(PricedContract{.contract = contract, .vol = vol, .premium = ve::options::price(contract, vol)});
    }
    return out;
}

void BM_OptionPrice(benchmark::State& state)
{
    const auto cases = contracts();
    for (auto _ : state)
    {
        for (const PricedContract& c : cases)
        {
            benchmark::DoNotOptimize(ve::options::price(c.contract, c.vol));
        }
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(cases.size()));
}
BENCHMARK(BM_OptionPrice);

void BM_OptionGreeks(benchmark::State& state)
{
    const auto cases = contracts();
    const ve::options::Step step{.dt = 1.0 / 252.0, .dtau = 1.0 / 365.25};
    for (auto _ : state)
    {
        for (const PricedContract& c : cases)
        {
            benchmark::DoNotOptimize(ve::options::greeks(c.contract, c.vol, step));
        }
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(cases.size()));
}
BENCHMARK(BM_OptionGreeks);

// The columns a caller of the C ABI passes, from contracts().
struct ContractColumns
{
    std::vector<std::int32_t> side;
    std::vector<double> spot, strike, t, tau, rate, vol;
};

ContractColumns contract_columns()
{
    ContractColumns columns;
    for (const PricedContract& c : contracts())
    {
        columns.side.push_back(static_cast<std::int32_t>(c.contract.side));
        columns.spot.push_back(c.contract.spot);
        columns.strike.push_back(c.contract.strike);
        columns.t.push_back(c.contract.t);
        columns.tau.push_back(c.contract.tau);
        columns.rate.push_back(c.contract.rate);
        columns.vol.push_back(c.vol);
    }
    return columns;
}

void BM_OptionPriceApi(benchmark::State& state)
{
    const ContractColumns c = contract_columns();
    const std::size_t n = c.side.size();
    std::vector<double> out(n);
    for (auto _ : state)
    {
        benchmark::DoNotOptimize(ve_option_price(n, c.side.data(), c.spot.data(), c.strike.data(), c.t.data(),
                                                 c.tau.data(), c.rate.data(), c.vol.data(), out.data()));
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(n));
}
BENCHMARK(BM_OptionPriceApi);

void BM_OptionGreeksApi(benchmark::State& state)
{
    const ContractColumns c = contract_columns();
    const std::size_t n = c.side.size();
    const std::vector<double> dt(n, 1.0 / 252.0);
    const std::vector<double> dtau(n, 1.0 / 365.25);
    std::vector<double> out(6 * n);
    for (auto _ : state)
    {
        benchmark::DoNotOptimize(ve_option_greeks(n, c.side.data(), c.spot.data(), c.strike.data(), c.t.data(),
                                                  c.tau.data(), c.rate.data(), c.vol.data(), dt.data(), dtau.data(),
                                                  out.data()));
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(n));
}
BENCHMARK(BM_OptionGreeksApi);

// 80% solvable premiums and 20% refusals (half below the floor, half at or above the ceiling).
void BM_ImpliedVol(benchmark::State& state)
{
    auto cases = contracts();
    for (std::size_t i = 0; i < cases.size(); i += 5)
    {
        cases[i].premium = i % 10 == 0 ? -1.0 : 1e6;
    }
    for (auto _ : state)
    {
        for (const PricedContract& c : cases)
        {
            benchmark::DoNotOptimize(ve::options::implied_vol(c.contract, c.premium, ve::options::Bracket{}));
        }
    }
    state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(cases.size()));
}
BENCHMARK(BM_ImpliedVol);

struct SessionQuotes
{
    std::vector<Contract> contracts;
    std::vector<double> premiums;
    std::vector<double> days;
};

// One session: 6 expiries from 20 to 365 days, about 17 strikes each (100 options), priced on the smile
// 0.3 + 0.2 ln(K/F)^2 and rounded to cents.
SessionQuotes session()
{
    SessionQuotes quotes;
    const std::vector<double> expiry_days{20.0, 48.0, 83.0, 140.0, 230.0, 365.0};
    for (int i = 0; i < 100; ++i)
    {
        const double days = expiry_days[static_cast<std::size_t>(i % 6)];
        const double t = std::round(days * 252.0 / 365.25) / 252.0;
        Contract contract{.side = Side::call, .spot = 30.0, .strike = 18.0 + (0.24 * i), .t = t, .tau = days / 365.25,
                          .rate = 0.1375};
        const double forward = ve::options::forward(contract);
        contract.side = contract.strike >= forward ? Side::call : Side::put;
        const double moneyness = std::log(contract.strike / forward);
        const double premium = std::round(100.0 * ve::options::price(contract, 0.3 + 0.2 * moneyness * moneyness));
        quotes.contracts.push_back(contract);
        quotes.premiums.push_back(premium / 100.0);
        quotes.days.push_back(days);
    }
    return quotes;
}

// What a caller does for one session's surface: invert every mid, admit, fit the kernel with the defaults.
void BM_SurfaceSession(benchmark::State& state)
{
    const SessionQuotes quotes = session();
    const ve::options::AdmissionRules rules;
    const ve::options::KernelSettings settings;
    for (auto _ : state)
    {
        std::vector<double> days, call_delta, vol, vega;
        std::vector<std::int64_t> expiry;
        for (std::size_t i = 0; i < quotes.contracts.size(); ++i)
        {
            const Contract& contract = quotes.contracts[i];
            const auto solved = ve::options::implied_vol(contract, quotes.premiums[i], rules.bracket);
            const ve::options::Quote quote{.side = contract.side, .strike = contract.strike,
                                           .forward = ve::options::forward(contract), .t = contract.t,
                                           .days = quotes.days[i], .mid = quotes.premiums[i],
                                           .spread = 0.05 * quotes.premiums[i], .vol = solved.vol,
                                           .vega = solved.vega_unit};
            if (const auto delta = ve::options::admit(quote, rules))
            {
                days.push_back(quotes.days[i]);
                call_delta.push_back(*delta);
                vol.push_back(solved.vol);
                vega.push_back(solved.vega_unit);
                expiry.push_back(static_cast<std::int64_t>(quotes.days[i]));
            }
        }
        benchmark::DoNotOptimize(ve::options::fit_surface(
            ve::options::KernelColumns{.days = days, .call_delta = call_delta, .vol = vol, .vega = vega,
                                       .expiry = expiry},
            settings));
    }
}
BENCHMARK(BM_SurfaceSession);

// The kernel alone, on the admitted inputs of BM_SurfaceSession's session.
void BM_SurfaceKernel(benchmark::State& state)
{
    const SessionQuotes quotes = session();
    const ve::options::AdmissionRules rules;
    std::vector<double> days, call_delta, vol, vega;
    std::vector<std::int64_t> expiry;
    for (std::size_t i = 0; i < quotes.contracts.size(); ++i)
    {
        const Contract& contract = quotes.contracts[i];
        const auto solved = ve::options::implied_vol(contract, quotes.premiums[i], rules.bracket);
        const ve::options::Quote quote{.side = contract.side, .strike = contract.strike,
                                       .forward = ve::options::forward(contract), .t = contract.t,
                                       .days = quotes.days[i], .mid = quotes.premiums[i],
                                       .spread = 0.05 * quotes.premiums[i], .vol = solved.vol,
                                       .vega = solved.vega_unit};
        if (const auto delta = ve::options::admit(quote, rules))
        {
            days.push_back(quotes.days[i]);
            call_delta.push_back(*delta);
            vol.push_back(solved.vol);
            vega.push_back(solved.vega_unit);
            expiry.push_back(static_cast<std::int64_t>(quotes.days[i]));
        }
    }
    const ve::options::KernelColumns columns{.days = days, .call_delta = call_delta, .vol = vol, .vega = vega,
                                             .expiry = expiry};
    const ve::options::KernelSettings settings;
    for (auto _ : state)
    {
        benchmark::DoNotOptimize(ve::options::fit_surface(columns, settings));
    }
    state.counters["inputs"] = static_cast<double>(days.size());
}
BENCHMARK(BM_SurfaceKernel);

}
