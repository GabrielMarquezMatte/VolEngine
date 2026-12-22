# What the fuzz targets cover

Results of plan B of the verification work, taken on 2026-12-22. How to run a target is in
[CONTRIBUTING.md](../../CONTRIBUTING.md); what the result supports is in the "Verification" section of
[validation.md](../guide/validation.md). Machine: Intel Xeon at 2.10 GHz, 4 cores, Clang 19, AddressSanitizer and
UndefinedBehaviorSanitizer, the four targets at the same time, sharing the cores with the build and the suites under
sanitizers. The rates are for this machine only.

## Last run: 30 minutes per target, no failure

| Target | Inputs run | Per second |
| --- | ---: | ---: |
| `flat` | 129,404 | 71 |
| `univariate` | 8,370 | 4 |
| `dcc` | 14,546 | 8 |
| `maps` | 2,019,382 | 1,121 |

The runs started from the 1,500 to 2,700 inputs per target accumulated before, not only from those in the repository, and
those count in the totals. The univariate and DCC targets are slow, each input being a few fits under two sanitizers: 30
minutes try thousands of new sequences there, not millions. A push to `develop` tries about 600 in its 60 seconds.

## Do the saved inputs test anything

An input that the validation refuses tests only the refusal. Over the saved inputs of `tests/fuzz/corpus/`:

| Target | Inputs | Reach a result with `VE_OK` |
| --- | ---: | --- |
| `flat` | 67 | every group: price 6 of 8 calls, greeks 5 of 8, implied vol 8 of 8, parametric risk 31 of 37, empirical risk 8 of 8, surface fit 14 of 14, the two covariances 6 of 8 each |
| `univariate` | 64 | 59 batches; 52 forecasts, 52 simulations from a fit, 44 from a spec, 20 with standard errors |
| `dcc` | 61 | 50 batches; 40 forecasts, 39 simulations, 15 with standard errors, 9 of 10 late standard errors |
| `maps` | 63 | 28 reach a point that the model accepts; 28 more are refused by the model and checked against the likelihood |

Every function that a target calls returns `VE_OK` for at least one saved input. No target calls `ve_cancel_*`,
`ve_fit_options_set_tolerance`, `ve_spec_validate`, `ve_nyblom_critical` and most size getters. The univariate fits
stop after at most 8 iterations, so none of them ends as `VE_FIT_CONVERGED`.

A planted error (a correlation of 2 at the end of `reported_loglik`) makes `scripts/run_fuzzers.sh` exit with 1, name
the property and leave the input.

## What the work found

All fixed, each with a named test and an input in the corpus where it fits one.

| Where | What the caller got |
| --- | --- |
| `ve_simulate_spec` with an unknown parameter name | a read past the parameter list |
| `ve_risk_parametric`, jsu with a shape above about 1e5 | an ES that loses digits, equal to the mean from 1e16; a fit to nearly normal data gets there |
| `ve_risk_parametric`, nig and ghyp with a narrow peak | a VaR and an ES that are wrong, with `VE_OK`; the review of the first fix found one more case, a peak beyond -1 or 1, that no fuzzing property can see |
| `ve_risk_parametric`, ged at `DBL_MAX`; std and sstd from about 5e307 | an internal error; a wrong VaR |
| DCC with a copula whose standard errors step a margin out of its domain | the whole call failed with an internal error; now NaN robust errors |
| A series whose variance underflows | `VE_FIT_FAILED` in the end, after optimizing with a scale of 0 |
| iGARCH and csGARCH weights that round past 1 or past a fixed `eta11` | a derived weight of -1e-16, or a valid point refused |
| ALLGARCH and apARCH with a subnormal moment | an alpha of 0 where it is undefined |

## What the fixes cost

Base `b2e272c` against `65d8c3b`, same session and machine, idle, one thread, g++ 14.

- **Fits: nothing.** The instructions of `BM_FitOne` (`s11_norm`, `s21_std`, `arma11_s11_ged`, `egarch11_std`; cachegrind,
  3 iterations) differ by at most 0.001%. The times are too noisy here to say it: `BM_Loglik`, whose code did not change,
  moves by 8% between runs.
- **`ve_risk_parametric`, nig and ghyp: three times faster** (three confidences: 1.13 ms to 0.37 ms), because the root
  solve now takes the constants of the cdf once and not at every evaluation. The other distributions are within 2%.

| `ve_risk_parametric`, ghyp, 95% | Base | Now |
| --- | ---: | ---: |
| skew 0.99, shape 0.05, lambda 3 | 60.7 ms | 22.9 ms |
| skew 0.3, shape 0.01, lambda 0 | 6.3 ms | 6.7 ms |
| skew 0.3, shape 1e-6, lambda 0 | 313 ms (wrong VaR) | 4.4 ms |
| skew 0.3, shape 1e-23, lambda 0 | 205 ms (wrong VaR) | 19.5 ms |

- **A single cdf of a nig or ghyp inside [-1, 1]: slower**, 14 µs to 21 µs at a usual shape and 0.4 ms to 1.4 ms at a ghyp
  shape of 0.01, as it now computes the constants of both tails too. The library only takes one such cdf per sample
  (`sorted_cdf`): 1,500 points take 0.43 ms, as before.

What is left: a peak just wide enough for equal pieces (delta a little above 1 / 1024) takes up to 1,024 of them per cdf,
which is the 23 ms and the 6.7 ms above.
