#pragma once

#include <cstdint>

// The European option on the forward F = S / D, D = exp(-r tau): call = D [F N(d1) - K N(d2)], put = D [K N(-d2) -
// F N(-d1)], d1 = [ln(F/K) + vol^2 t / 2] / (vol sqrt(t)), d2 = d1 - vol sqrt(t). The vol runs on the clock t and the
// discount on the clock tau, both in years and both the caller's: no calendar convention lives here. The greeks hold
// the spot S fixed, not F.
namespace ve::options
{

enum class Side : std::int32_t
{
    call = 0,
    put = 1,
};

struct Contract
{
    Side side = Side::call;
    double spot = 0.0;
    double strike = 0.0;
    double t = 0.0;
    double tau = 0.0;
    double rate = 0.0;
};

// How far the two clocks fall over the step theta is quoted for.
struct Step
{
    double dt = 0.0;
    double dtau = 0.0;
};

// vega and rho per percentage point, vega_unit per unit of vol, theta over one Step.
struct Greeks
{
    double delta = 0.0;
    double gamma = 0.0;
    double vega = 0.0;
    double vega_unit = 0.0;
    double theta = 0.0;
    double rho = 0.0;
};

double discount(const Contract& contract);
double forward(const Contract& contract);

// max(F - K, 0) for a call, max(K - F, 0) for a put.
double payoff(Side side, double underlying, double strike);

// [ln(F/K) + spread^2 / 2] / spread, with spread = vol sqrt(t) > 0.
double d1_of(double forward, double strike, double spread);

// At t <= 0, or when vol sqrt(t) underflows to zero, the limit D payoff(F). NaN when ln(F/K) or vol^2 t overflows.
double price(const Contract& contract, double vol);

// The formula alone, t > 0: the same number as price wherever nothing overflows or underflows. The inversion uses it, as
// its bracket may reach vols where price is NaN.
double price_unchecked(const Contract& contract, double vol);

// S n(d1) sqrt(t), the slope of the premium in vol; t > 0.
double vega_unit(const Contract& contract, double vol);

// The terms of a contract that do not depend on vol, for a caller that values it at many vols; t > 0.
struct VolFreeTerms
{
    double discount = 0.0;
    double forward = 0.0;
    double sqrt_t = 0.0;
    double log_moneyness = 0.0;
};

VolFreeTerms vol_free_terms(const Contract& contract);

struct PriceAndVega
{
    double price = 0.0;
    double vega_unit = 0.0;
};

// price_unchecked and vega_unit at vol from one d1, the same numbers as the separate calls; t > 0.
PriceAndVega price_and_vega(const Contract& contract, const VolFreeTerms& terms, double vol);

// theta = -(dV/dt) dt - (dV/dtau) dtau; t > 0. All NaN when ln(F/K) or vol^2 t overflows; a single greek may still be
// NaN or infinite where it has no double, such as gamma as vol sqrt(t) vanishes at the money.
Greeks greeks(const Contract& contract, double vol, Step step);

// nullptr when the field is valid, else the reason. A contract needs S and K finite and positive, t and r finite, tau
// finite and not negative; t may be zero or negative (expired).
const char* contract_error(const Contract& contract);
// contract_error, and t > 0: the greeks are not defined at expiry.
const char* greeks_error(const Contract& contract);
const char* vol_error(double vol);
const char* step_error(Step step);

}
