#pragma once

#include "ad/dual.hpp"
#include "model/layout.hpp"

#include <array>
#include <cstddef>
#include <span>

namespace ve::model
{

constexpr std::array<double, kMaxRegressors> unit_scales()
{
    std::array<double, kMaxRegressors> scales{};
    scales.fill(1.0);
    return scales;
}

// Location and scale of the series, so that the unconstrained problem does not depend on its units.
// scale must be > 0. The regressor scales are the standard deviations s_x,k and s_v,k of the columns, 1 where
// there is no column or it is constant; the centers are the means of the mean regressor columns.
struct Standardization
{
    double location = 0.0;
    double scale = 1.0;
    std::array<double, kMaxRegressors> mean_regressor_scale = unit_scales();
    std::array<double, kMaxRegressors> variance_regressor_scale = unit_scales();
    std::array<double, kMaxRegressors> mean_regressor_center{};
};

// Both spaces follow the Layout order, and each unconstrained entry sits at the position of the natural one it
// maps to; s = scale. mu = location + s m, less sum_k mxreg_k center_k when mu is estimated beside mean
// regressors, so that shifting a column moves mu alone; ARMA unchanged; arfima d = 1e-8 + (0.5 - 1e-8) logistic(x);
// skew: xi = exp(x) (sstd, sged), rho = 2 logistic(x) - 1 (nig, ghyp), nu = x (jsu); shape: 2 + exp(x) (std, sstd), exp(x) (the others);
// ghlambda = x.
// The weights are entries >= 0 summing to the persistence P: the first weight position holds v, with
// P = logistic(v) (1 - 1e-8), and the others the logits of softmax(w, 0):
//   sGARCH, csGARCH: (alpha, beta); eGARCH: beta (alpha and gamma unchanged);
//   gjrGARCH: ((1 - pi) alpha, beta, pi (alpha + gamma)), in the alpha, beta, gamma positions, with
//   pi = P(z < 0) (0.5 for norm, std and ged), so that P = sum alpha + sum beta + pi sum gamma;
//   apARCH, fGARCH: (alpha_i kappa_i, beta), with kappa_i the shock_moment;
//   iGARCH: (alpha, beta) = softmax(w, 0) without v, its p + q - 1 logits first; the derived beta_q position of u
//   is unused, and theta[derived] = 1 - the other weights.
// archm = u (p = 1) or u / s (p = 2); mxreg_k = u s / s_x,k; vxreg_k = u S / s_v,k, with S = s^2 (sGARCH, iGARCH,
// gjrGARCH, csGARCH), 1 (eGARCH) or s^delta (apARCH, fGARCH; the natural delta); see regressor_map.hpp.
// eta1 and the apARCH gamma: 2 logistic(x) - 1; eta2 unchanged; free delta or lambda: exp(x).
// omega = s^2 exp(u), or s^power exp(u) in apARCH and fGARCH, at least the smallest normal double (where its
// derivative is 0), or u + (1 - sum beta) log(s^2) in eGARCH.
// csGARCH: rho = P + (1 - 1e-8 - P) logistic(x_rho), phi = sum(beta) logistic(x_phi).
// Fixed entries hold layout.given, and every other map writes only estimated entries (theta[omega] is not
// written under variance targeting). With a fixed weight, or a fixed csGARCH rho, the weights are the terms of
// weight_terms.hpp: the fixed terms sum to F, B = c - F, and the free terms are logistic(v) B softmax(w, 0) over
// the free positions in order, v at the first, the last the reference (iGARCH: B softmax(w, 0) without v, the
// derived beta_q the reference). B <= 0 gives NaN free weights.
// Instantiated only for T = double, ad::Dual<8>, ad::Dual<12>, ad::Dual<16>, ad::Dual<32> and ad::Dual<kMaxParameterCount>.
template <class T>
void to_natural(std::span<const T> u, std::span<T> theta, const Layout& layout,
                const Standardization& standardization);

// theta must satisfy is_valid. Bounded entries go through ad::log_ratio: a start on the edge of its domain (a zero
// weight, a persistence at the ceiling) is moved inside, where the optimiser can still move it. u is 0 at the fixed
// and derived entries.
void to_unconstrained(std::span<const double> theta, std::span<double> u, const Layout& layout,
                      const Standardization& standardization);

// The scale of the Hessian step of a Location entry: s for mu, and for archm, mxreg_k and vxreg_k the factor
// that takes u to the natural value. theta is natural.
double natural_scale(const Layout& layout, const Standardization& standardization, std::span<const double> theta,
                     std::size_t index);

// All entries finite; 1e-8 <= arfima d <= 0.5; skew, shape and ghlambda in their domain; |eta1|, |apARCH gamma| <= 1;
// delta, lambda > 0; omega > 0 (but in eGARCH); weights >= 0 with P < 1 (iGARCH: alpha, beta_{<q} >= 0
// summing to at most 1), so kappa is a finite normal double; gjrGARCH: 0 < pi < 1; csGARCH: P <= rho < 1 and
// 0 <= phi <= sum(beta). The iGARCH and csGARCH sums may pass 1 and rho by n epsilon, the rounding of n weights. This
// is the closure of what to_natural reaches, rounding included (its P stays at most 1 - 1e-8 but for rounding, its d
// and eta1 reach their ends), so that every estimate passes. The derived entries (the iGARCH beta_q, omega under
// variance targeting) are not read.
bool is_valid(std::span<const double> theta, const Layout& layout);

// Whether theta[index] sits on the boundary of its domain, where it leaves the Hessian: an arfima d within 1e-8
// of 1e-8 or of 0.5; a weight below 1e-8
// (gjrGARCH: alpha_i below 1e-8 marks alpha_i, alpha_i + gamma_i below 1e-8 marks gamma_i, and with gamma_i
// fixed and alpha_i free, alpha_i - max(0, -gamma_i) below 1e-8 marks alpha_i); |eta1_i| or
// |apARCH gamma_i| above 1 - 1e-8; csGARCH phi below 1e-8, sum(beta) - phi below 1e-8, which marks phi and every
// beta, or rho - P below 1e-8, which marks rho and every weight; the iGARCH derived beta_q; an omega (but in eGARCH)
// estimated at or below the smallest normal double, the floor of to_natural;
// a std, sstd, nig, ghyp or jsu shape whose 1/shape is below 1e-8, which marks the ghyp ghlambda as well;
// a nig or ghyp |rho| above 1 - 1e-8.
bool on_boundary(const Layout& layout, std::span<const double> theta, std::size_t index);

// kappa_i = E(|z - eta2_i| - eta1_i (z - eta2_i))^power for apARCH (eta1 = gamma) and fGARCH; may be NaN as well
// as +inf when not finite. Instantiated as to_natural.
template <class T>
T shock_moment(std::span<const T> theta, const Layout& layout, std::size_t i);

// P = the sum of the weight terms (weight_terms.hpp); NaN where pi or kappa is not computable. Instantiated as
// to_natural.
template <class T>
T persistence(std::span<const T> theta, const Layout& layout);

}
