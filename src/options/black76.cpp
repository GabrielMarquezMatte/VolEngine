#include "options/black76.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

namespace ve::options
{

namespace
{

constexpr double nan = std::numeric_limits<double>::quiet_NaN();

double normal_cdf(double x)
{
    return 0.5 * std::erfc(-x / std::numbers::sqrt2);
}

double normal_pdf(double x)
{
    constexpr double sqrt_two_pi = 2.5066282746310005024;
    return std::exp(-0.5 * x * x) / sqrt_two_pi;
}

double d1_from(double log_moneyness, double spread)
{
    return (log_moneyness + (spread * spread / 2.0)) / spread;
}

// The terms of one valuation, t > 0: those free of vol, and d1 and d2.
struct Terms
{
    VolFreeTerms fixed;
    double d1;
    double d2;
};

Terms at(const VolFreeTerms& fixed, double vol)
{
    const double spread = vol * fixed.sqrt_t;
    const double d1 = d1_from(fixed.log_moneyness, spread);
    return Terms{.fixed = fixed, .d1 = d1, .d2 = d1 - spread};
}

Terms evaluate(const Contract& contract, double vol)
{
    return at(vol_free_terms(contract), vol);
}

double premium(const Contract& contract, const Terms& terms)
{
    const VolFreeTerms& fixed = terms.fixed;
    if (contract.side == Side::call)
    {
        return fixed.discount * ((fixed.forward * normal_cdf(terms.d1)) - (contract.strike * normal_cdf(terms.d2)));
    }
    return fixed.discount * ((contract.strike * normal_cdf(-terms.d2)) - (fixed.forward * normal_cdf(-terms.d1)));
}

// Beyond this d1 is infinite or NaN, and the premium may come out as a finite wrong number.
bool representable(const VolFreeTerms& fixed, double spread)
{
    return std::isfinite(fixed.log_moneyness) && std::isfinite(spread * spread);
}

double slope(const Contract& contract, const Terms& terms)
{
    return contract.spot * normal_pdf(terms.d1) * terms.fixed.sqrt_t;
}

Greeks greeks_at(const Contract& contract, const Terms& terms, double vol, Step step)
{
    const double density = normal_pdf(terms.d1);
    const double vol_time_decay = contract.spot * density * vol / (2.0 * terms.fixed.sqrt_t);
    const double discounted_strike = contract.strike * terms.fixed.discount;
    Greeks greeks{
        .delta = normal_cdf(terms.d1),
        .gamma = density / (contract.spot * vol * terms.fixed.sqrt_t),
        .vega = contract.spot * density * terms.fixed.sqrt_t / 100.0,
        .vega_unit = contract.spot * density * terms.fixed.sqrt_t,
    };
    double strike_term = discounted_strike * normal_cdf(terms.d2);
    if (contract.side == Side::put)
    {
        greeks.delta -= 1.0;
        strike_term = -discounted_strike * normal_cdf(-terms.d2);
    }
    greeks.theta = (-vol_time_decay * step.dt) - (contract.rate * strike_term * step.dtau);
    greeks.rho = contract.tau * strike_term / 100.0;
    return greeks;
}

bool positive(double value)
{
    return std::isfinite(value) && value > 0.0;
}

}

double discount(const Contract& contract)
{
    return std::exp(-contract.rate * contract.tau);
}

double forward(const Contract& contract)
{
    return contract.spot / discount(contract);
}

double payoff(Side side, double underlying, double strike)
{
    if (side == Side::call)
    {
        return std::max(underlying - strike, 0.0);
    }
    return std::max(strike - underlying, 0.0);
}

double d1_of(double forward, double strike, double spread)
{
    return d1_from(std::log(forward / strike), spread);
}

VolFreeTerms vol_free_terms(const Contract& contract)
{
    const double d = discount(contract);
    const double f = contract.spot / d;
    return VolFreeTerms{.discount = d, .forward = f, .sqrt_t = std::sqrt(contract.t),
                        .log_moneyness = std::log(f / contract.strike)};
}

double price(const Contract& contract, double vol)
{
    if (contract.t <= 0.0)
    {
        const double d = discount(contract);
        return d * payoff(contract.side, contract.spot / d, contract.strike);
    }
    const VolFreeTerms fixed = vol_free_terms(contract);
    const double spread = vol * fixed.sqrt_t;
    if (spread == 0.0)
    {
        return fixed.discount * payoff(contract.side, fixed.forward, contract.strike);
    }
    if (!representable(fixed, spread))
    {
        return nan;
    }
    return premium(contract, at(fixed, vol));
}

double price_unchecked(const Contract& contract, double vol)
{
    return premium(contract, evaluate(contract, vol));
}

double vega_unit(const Contract& contract, double vol)
{
    return slope(contract, evaluate(contract, vol));
}

PriceAndVega price_and_vega(const Contract& contract, const VolFreeTerms& terms, double vol)
{
    const Terms valued = at(terms, vol);
    return PriceAndVega{.price = premium(contract, valued), .vega_unit = slope(contract, valued)};
}

Greeks greeks(const Contract& contract, double vol, Step step)
{
    const Terms terms = evaluate(contract, vol);
    if (!representable(terms.fixed, vol * terms.fixed.sqrt_t))
    {
        return Greeks{.delta = nan, .gamma = nan, .vega = nan, .vega_unit = nan, .theta = nan, .rho = nan};
    }
    return greeks_at(contract, terms, vol, step);
}

const char* contract_error(const Contract& contract)
{
    if (contract.side != Side::call && contract.side != Side::put)
    {
        return "side must be VE_OPTION_CALL or VE_OPTION_PUT";
    }
    if (!positive(contract.spot))
    {
        return "spot must be a finite positive number";
    }
    if (!positive(contract.strike))
    {
        return "strike must be a finite positive number";
    }
    if (!std::isfinite(contract.t))
    {
        return "t must be a finite number";
    }
    if (!std::isfinite(contract.tau) || contract.tau < 0.0)
    {
        return "tau must be a finite number, not negative";
    }
    if (!std::isfinite(contract.rate))
    {
        return "rate must be a finite number";
    }
    return nullptr;
}

const char* greeks_error(const Contract& contract)
{
    if (const char* error = contract_error(contract))
    {
        return error;
    }
    if (contract.t <= 0.0)
    {
        return "the greeks need t > 0";
    }
    return nullptr;
}

const char* vol_error(double vol)
{
    if (!positive(vol))
    {
        return "vol must be a finite positive number";
    }
    return nullptr;
}

const char* step_error(Step step)
{
    if (!std::isfinite(step.dt) || step.dt < 0.0 || !std::isfinite(step.dtau) || step.dtau < 0.0)
    {
        return "dt and dtau must be finite numbers, not negative";
    }
    return nullptr;
}

}
