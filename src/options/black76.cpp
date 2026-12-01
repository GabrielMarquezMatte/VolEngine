#include "options/black76.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace ve::options
{

namespace
{

double normal_cdf(double x)
{
    return 0.5 * std::erfc(-x / std::numbers::sqrt2);
}

double normal_pdf(double x)
{
    constexpr double sqrt_two_pi = 2.5066282746310005024;
    return std::exp(-0.5 * x * x) / sqrt_two_pi;
}

// D, F, d1, d2 and sqrt(t) of one valuation, t > 0.
struct Terms
{
    double discount;
    double forward;
    double d1;
    double d2;
    double sqrt_t;
};

Terms evaluate(const Contract& contract, double vol)
{
    const double d = discount(contract);
    const double f = contract.spot / d;
    const double sqrt_t = std::sqrt(contract.t);
    const double spread = vol * sqrt_t;
    const double d1 = d1_of(f, contract.strike, spread);
    return Terms{.discount = d, .forward = f, .d1 = d1, .d2 = d1 - spread, .sqrt_t = sqrt_t};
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
    return (std::log(forward / strike) + (spread * spread / 2.0)) / spread;
}

double price(const Contract& contract, double vol)
{
    if (contract.t <= 0.0)
    {
        const double d = discount(contract);
        return d * payoff(contract.side, contract.spot / d, contract.strike);
    }
    const Terms terms = evaluate(contract, vol);
    if (contract.side == Side::call)
    {
        return terms.discount
             * ((terms.forward * normal_cdf(terms.d1)) - (contract.strike * normal_cdf(terms.d2)));
    }
    return terms.discount * ((contract.strike * normal_cdf(-terms.d2)) - (terms.forward * normal_cdf(-terms.d1)));
}

double vega_unit(const Contract& contract, double vol)
{
    const Terms terms = evaluate(contract, vol);
    return contract.spot * normal_pdf(terms.d1) * terms.sqrt_t;
}

Greeks greeks(const Contract& contract, double vol, Step step)
{
    const Terms terms = evaluate(contract, vol);
    const double density = normal_pdf(terms.d1);
    const double vol_time_decay = contract.spot * density * vol / (2.0 * terms.sqrt_t);
    const double discounted_strike = contract.strike * terms.discount;
    Greeks greeks{
        .delta = normal_cdf(terms.d1),
        .gamma = density / (contract.spot * vol * terms.sqrt_t),
        .vega = contract.spot * density * terms.sqrt_t / 100.0,
        .vega_unit = contract.spot * density * terms.sqrt_t,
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
