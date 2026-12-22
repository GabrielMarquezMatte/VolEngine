# Benchmarks

Results of the C++ Google Benchmark suite (`tests/benchmarks/fit_benchmarks.cpp`). For quick measurements, A/B
comparisons and profiles, see [Measuring](measuring.md). Every number below comes from
the one machine listed here. Compare only runs from the same machine: a number from another machine says nothing about
this library. No other library is measured, so no comparison with one is made.

## Machine and run

| Item | Value |
| --- | --- |
| CPU | AMD Ryzen 7 5700X, 8 cores, 16 hardware threads, 3.4 GHz base (`Get-CimInstance Win32_Processor`) |
| RAM | 32 GiB (31.9 GiB visible to Windows) |
| OS | Windows 10 Pro 10.0.19045 (64-bit) |
| Compiler | g++ 16.2.0 (MSYS2 UCRT64, Rev4), `-O3 -DNDEBUG -ffp-contract=off -std=c++23` (preset `gcc-bench`, Release) |
| CMake | 4.4.2, Ninja |
| Google Benchmark | v1.9.1 |
| Date | 2026-11-13 |
| Code commit | `d4b3fae` (the commit benchmarked; the results were recorded in a later commit) |
| Repetitions | 5 for every benchmark in the tables; values are the median over repetitions, with the standard deviation |

Reproduce:

```
cmake --preset gcc-bench
cmake --build --preset gcc-bench
build/gcc-bench/volengine_benchmarks --benchmark_out=build/gcc-bench/bench.json --benchmark_out_format=json --benchmark_repetitions=5 --benchmark_report_aggregates_only=true
```

The run was not isolated: a normal desktop session, no pinned cores and no fixed frequency. The standard
deviations in the tables are the measured spread over the 5 repetitions:
- under 5% of the median for nearly every benchmark;
- 14% for the `Dual` evaluations of `arma22_s33_std` and `arx_sgarch11_norm`;
- 7% for the `double` evaluation of `s21_std`.

Differences smaller than that spread are not results. Runs on different days on this machine moved some medians by
more than the spread. Re-measure before and after a change instead of comparing against these tables, or against the
plan 2a numbers (`af6deb8`, 2026-11-11) that this page showed before.

## Not measured

The run was stopped before its last cases. Not measured:
- `BM_TccGridAllModels/threads:hw`: the TCC grid over the 14 models, 15120 fits.
- `BM_TccGridFull/threads:hw`: 14 models × orders × ARMA × the 8 distributions, 40320 fits.
- `BM_LogBesselK/{fixed_order,free_order}`.

With 5 repetitions the two grids take hours on this machine, so the author decided to leave them out. This page
publishes no number for them.

Also not done:
- The profiles that plans 2b and 2c asked for: `BM_TccGridAllModels`, `BM_TccGridFull`, and `BM_FitOne` for
  `fgarch_allgarch11_norm`, nig and ghyp.
- The assembly of the step-form recursions.
- Settling the before/after effect of plan 2e's step form on the existing cases. This run measures the code after
  the step form, and no A/B run was made.

Plan 2d added no benchmark. Fixed parameters, start values and variance targeting add branches only when the `Layout`
has them, and a spec without them takes the path of plan 2c.

## Plan 5a: measurement and the scalar path

Measured on 2026-11-14 on the machine above, preset `gcc-bench`, code at `cb2b10d` plus the `se:{on,off}` parameter of
`BM_TccGrid` (registered in the commit after it). Five repetitions, medians with the standard deviation; wall time.
What each change gained, measured A/B, is in [Plan 5a profile](profile-5a.md); this section gives the state after
all of them. The tables further down that predate it (single fits, batch scaling, TCC workload) are kept for the
record: they were measured at `d4b3fae`, before plan 5a.

```
build/gcc-bench/volengine_benchmarks --benchmark_filter="^BM_TccGrid/" --benchmark_repetitions=5 --benchmark_report_aggregates_only=true
```

### TCC workload after plan 5a

`BM_TccGrid/se:<on|off>/threads:<N>`: the 1080 fits of the TCC workload (below), with the standard errors and Nyblom
(`se:on`, the default) or without them (`se:off`, `ve_fit_options_set_standard_errors(o, 0)`). Every fit ended
`CONVERGED` in every repetition.

| Run | Before plan 5a (s) | Median (s) | sd (s) | Fits per second |
| --- | ---: | ---: | ---: | ---: |
| `se:on`, 1 thread | 68.5 | 31.3 | 0.13 | 34.6 |
| `se:on`, 16 threads | 10.7 | 4.24 | 0.03 | 254.6 |
| `se:off`, 1 thread | — | 25.0 | 0.11 | 43.2 |
| `se:off`, 16 threads | — | 3.34 | 0.02 | 323.4 |

The 10 s goal of the design is met with all threads; the grid also takes 4.2 s with them, against 10.7 s before.
The gains, in order of size: an L-BFGS memory of 40 (half the evaluations), `Dual<12>` for 9 to 12 parameters
(−13%), one fit per block with the costliest first (−6% with 16 threads), and skipping the inference at the
estimate when the user does not need it (−20% of what is left, `se:off`).

### Single fits after plan 5a

`BM_FitOne/<series>`, as in [Single fits](#single-fits), with the counters `iterations` and `evaluations` (the
optimizer's, not the inference's). Every fit ended `CONVERGED`, including `arma22_s33_std`, which ended `MAX_ITER`
before.

| Series | Before (ms) | Median (ms) | sd (ms) | Iterations | Evaluations |
| --- | ---: | ---: | ---: | ---: | ---: |
| `s11_norm` | 4.69 | 4.77 | 0.29 | 18 | 19 |
| `s21_std` | 16.4 | 12.0 | 0.23 | 25 | 26 |
| `arma11_s11_ged` | 21.8 | 16.5 | 0.08 | 20 | 22 |
| `arma22_s33_std` | 377 (`MAX_ITER`) | 77.7 | 0.41 | 86 | 93 |
| `egarch11_std` | 17.6 | 18.3 | 0.56 | 27 | 31 |
| `gjrgarch11_norm` | 5.76 | 5.67 | 0.02 | 19 | 21 |
| `aparch11_ged` | 63.0 | 46.2 | 0.26 | 28 | 29 |
| `igarch11_norm` | 3.55 | 3.24 | 0.01 | 12 | 13 |
| `csgarch11_std` | 30.8 | 28.3 | 0.09 | 43 | 57 |
| `fgarch_tgarch11_norm` | 13.0 | 13.4 | 0.03 | 23 | 25 |
| `fgarch_allgarch11_norm` | 83.9 | 66.6 | 0.65 | 30 | 38 |
| `gjrgarch11_sstd` | 22.2 | 16.4 | 0.34 | 25 | 26 |
| `aparch11_sged` | 87.4 | 54.3 | 0.58 | 27 | 29 |
| `egarch11_jsu` | 40.5 | 30.9 | 0.97 | 30 | 34 |
| `sgarch11_nig` | 103 | 81.8 | 3.4 | 21 | 22 |
| `sgarch11_ghyp` | 2248 | 1700 | 2.1 | 29 | 30 |
| `arx_sgarch11_norm` | 9.53 | 9.81 | 0.14 | 26 | 31 |
| `sgarch11_vx_std` | 29.2 | 20.9 | 0.11 | 55 | 65 |
| `archm_gjrgarch11_norm` | 12.5 | 11.8 | 0.12 | 21 | 22 |
| `archm2_egarch11_std` | 36.5 | 25.9 | 0.06 | 31 | 36 |
| `arfima_sgarch11_norm` | 224 | 222 | 0.53 | 16 | 17 |

The "Before" column is the table of [Single fits](#single-fits), from another day; read differences under about 5%
as noise. Single fits with few parameters gain little: the memory of 40 matters when the iterations are many, and
the scheduling only in batches.

### Batch scaling and DCC after plan 5a

| Benchmark | Before (ms) | Median (ms) | sd (ms) |
| --- | ---: | ---: | ---: |
| `BM_Batch/threads:1` | 89.9 | 83.9 | 0.8 |
| `BM_Batch/threads:2` | 47.4 | 45.2 | 0.6 |
| `BM_Batch/threads:4` | 27.5 | 24.4 | 0.4 |
| `BM_Batch/threads:8` | 20.5 | 18.5 | 0.4 |
| `BM_Batch/threads:hw` | 17.9 | 16.6 | 0.4 |
| `BM_DccGrid/m:21/T:5000/threads:1` | 11 274 | 10 500 | 76 |
| `BM_DccGrid/m:21/T:5000/threads:hw` | 2 354 | 2 350 | 87 |

The DCC grid does not move beyond noise: its fits have 2 to 4 parameters, so neither the memory nor `Dual<12>`
changes their work.

## Plan 5b: SIMD inside one evaluation

Measured on 2026-11-15 on the machine above, preset `gcc-bench` (generic x86-64, run-time dispatch: the AVX2 target
here), A/B in the same session against the build of the commit before plan 5b's kernels (`5ef1313`), one run of each
benchmark. What each step gained is in [Plan 5b profile](profile-5b.md).

| Benchmark | Before | After | After / before |
| --- | ---: | ---: | ---: |
| `BM_TccGrid/se:on/threads:hw` (1080 fits) | 2.72 s | 1.31 s | 0.48 |
| `BM_DccGrid/m:21/T:5000/threads:hw` (9 DCC fits) | 2.33 s | 0.573 s | 0.25 |
| **TCC pipeline, all threads** (the two above) | **5.05 s** | **1.88 s** | **0.37** |
| `BM_TccGrid/se:on/threads:1` | 22.0 s | 11.1 s | 0.50 |
| `BM_TccGrid/se:off/threads:1` | 17.3 s | 8.58 s | 0.50 |
| `BM_DccGrid/m:21/T:5000/threads:1` | 10.5 s | 2.08 s | 0.20 |
| `BM_DccFit/dcc_mvnorm/m:21` | 0.892 s | 0.145 s | 0.16 |
| `BM_DccFit/adcc_mvt/m:21` | 1.32 s | 0.227 s | 0.17 |
| `BM_DccFit/fdcc_mvnorm/m:21` | 1.51 s | 0.347 s | 0.23 |
| `BM_DccStandardErrors/dcc_mvnorm/m:21` | 2.89 s | 1.35 s | 0.47 |
| `BM_CopulaFit/*` | 0.96 to 36.8 s | the same | 1.0 (the copula objective is unchanged) |

The other `BM_DccFit` rows and the `BM_FitOne` and `BM_Loglik` rows are in [Plan 5b profile](profile-5b.md). Every
fit of the TCC grid and of the DCC grid ends `CONVERGED` on both sides; the log-likelihoods of the grid agree (see
the profile for the 17 fits that move by more than 1e-9 relative). Two cases of `BM_CopulaFit`
(`static_mvt_{kendall,ml}_param`) reported "the DCC fit has no finite point" on both sides until plan 5c-1 fixed them (see the copula section below).

## Adjoint gradient

Measured on 2026-11-14 on the machine above, preset `gcc-bench`, code at `855a0a6`: the optimizer and the numerical
Hessian take the gradient from a hand-written adjoint for sGARCH, iGARCH, gjrGARCH and eGARCH with norm, std or ged
and an ARMA mean. The A/B against the code before it, and the cost of one evaluation, are in
[Plan 5a profile](profile-5a.md#adjoint-gradient-after-plan-5a). Five repetitions, medians; every fit ended
`CONVERGED`.

| Run | After plan 5a (s) | Median (s) | sd (s) | Fits per second |
| --- | ---: | ---: | ---: | ---: |
| `BM_TccGrid/se:on/threads:1` | 31.3 | 22.0 | 0.18 | 49.1 |
| `BM_TccGrid/se:on/threads:hw` | 4.24 | 2.72 | 0.01 | 397.1 |
| `BM_TccGrid/se:off/threads:1` | 25.0 | 17.2 | 0.06 | 62.8 |
| `BM_TccGrid/se:off/threads:hw` | 3.34 | 2.13 | 0.04 | 507.0 |

Python against `arch` on matched work: 2.77 times as fast with one thread (2.46 after plan 5a), in
[Python package against arch](python-vs-arch.md).

## Cost of the log-likelihood and of its gradient by AD

`BM_Loglik/<series>/double` is one evaluation of `loglik<double>`, `BM_Loglik/<series>/dual` one of
`loglik<Dual<N>>`, with N = 8 up to 8 parameters and 16 up to 16. Both use T = 5000 observations, at the parameters of
the process that simulated the series. The `dual` evaluation returns the value and the full gradient. The ratio is
between two measurements from this run.

| Series | Parameters | `double` (us) | sd | `Dual<N>` (us) | sd | Dual / double |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `s11_norm` | 4 | 49.8 | 0.4 | 151.5 | 1.2 | 3.0 |
| `s21_std` | 6 | 105.3 | 7.8 | 288.9 | 7.7 | 2.7 |
| `arma11_s11_ged` | 7 | 174.4 | 3.7 | 436.5 | 15.4 | 2.5 |
| `arma22_s33_std` | 13 | 156.3 | 2.6 | 755.6 | 107.5 | 4.8 |
| `egarch11_std` | 6 | 182.2 | 4.4 | 391.5 | 29.1 | 2.1 |
| `gjrgarch11_norm` | 5 | 49.4 | 0.1 | 169.6 | 0.5 | 3.4 |
| `aparch11_ged` | 7 | 416.0 | 8.7 | 1025.9 | 50.5 | 2.5 |
| `igarch11_norm` | 4 | 49.7 | 0.1 | 151.6 | 1.0 | 3.0 |
| `csgarch11_std` | 7 | 114.9 | 1.5 | 384.7 | 1.9 | 3.3 |
| `fgarch_tgarch11_norm` | 5 | 88.2 | 0.8 | 356.1 | 1.5 | 4.0 |
| `fgarch_allgarch11_norm` | 7 | 628.2 | 2.2 | 1207.2 | 5.2 | 1.9 |
| `gjrgarch11_sstd` | 7 | 160.3 | 0.7 | 359.1 | 0.7 | 2.2 |
| `aparch11_sged` | 8 | 452.4 | 2.2 | 1104.7 | 10.3 | 2.4 |
| `egarch11_jsu` | 7 | 314.4 | 5.4 | 566.6 | 3.1 | 1.8 |
| `sgarch11_nig` | 6 | 585.5 | 1.5 | 2248.9 | 10.0 | 3.8 |
| `sgarch11_ghyp` | 7 | 591.2 | 4.5 | 22585.9 | 199.3 | 38.2 |
| `arx_sgarch11_norm` | 7 | 66.4 | 1.5 | 210.1 | 46.2 | 3.2 |
| `sgarch11_vx_std` | 6 | 104.6 | 2.0 | 280.8 | 1.1 | 2.7 |
| `archm_gjrgarch11_norm` | 6 | 124.7 | 0.8 | 607.8 | 6.8 | 4.9 |
| `archm2_egarch11_std` | 7 | 190.9 | 1.1 | 778.3 | 20.5 | 4.1 |
| `arfima_sgarch11_norm` | 5 | 2632.5 | 6.3 | 8006.8 | 25.2 | 3.0 |

- **ghyp:** the gradient costs 38 `double` evaluations. Its Bessel K takes the order lambda as a `Dual`, which the
  other distributions do not need (nig fixes the order at −1). Plan 2c named this case for a Bessel K of our own or an
  analytic derivative in lambda (plan 5). Plan 5c-2 did it: the order and argument slopes come from one trapezoid sum,
  and Boost computes in `double`; `Dual / double` is 8.7 and the fit 141 ms (was 1785, see `profile-5c.md`).
- **`archm`:** these cases run the joint loop of the variance and the mean, which keeps the steps from being
  vectorised over t. Their `Dual` costs about 5 `double` evaluations, against 2 or 3 for the sequential cases.
- **ARFIMA:** almost all of the 2.6 ms of a `double` evaluation at T = 5000 is the O(T²) fractional difference in
  `src/mean/fractional.hpp`, marked `ponytail:` with the FFT as the way out. Its gradient costs 3 evaluations because
  only d and the residual lanes that move get a convolution of their own.

## Single fits

`BM_FitOne/<series>`: `ve::fit_one` on one series of T = 5000, default `FitConfig`, without the C layer. Every fit
ended `CONVERGED` (the `converged` counter of `bench.json` is 1 and `max_iter` is 0), except `arma22_s33_std`. That fit
ended `MAX_ITER` in this run, while at `af6deb8` it ended `CONVERGED`.

| Series | Median (ms) | sd (ms) | Fits per second |
| --- | ---: | ---: | ---: |
| `s11_norm` | 4.69 | 0.29 | 211.9 |
| `s21_std` | 16.4 | 0.50 | 61.0 |
| `arma11_s11_ged` | 21.8 | 1.29 | 46.3 |
| `arma22_s33_std` (`MAX_ITER`) | 377 | 6.5 | 2.7 |
| `egarch11_std` | 17.6 | 0.16 | 57.0 |
| `gjrgarch11_norm` | 5.76 | 0.05 | 174.8 |
| `aparch11_ged` | 63.0 | 0.28 | 16.0 |
| `igarch11_norm` | 3.55 | 0.15 | 283.6 |
| `csgarch11_std` | 30.8 | 0.07 | 32.7 |
| `fgarch_tgarch11_norm` | 13.0 | 0.06 | 78.0 |
| `fgarch_allgarch11_norm` | 83.9 | 0.09 | 12.1 |
| `gjrgarch11_sstd` | 22.2 | 0.14 | 44.5 |
| `aparch11_sged` | 87.4 | 0.58 | 11.5 |
| `egarch11_jsu` | 40.5 | 0.45 | 24.7 |
| `sgarch11_nig` | 103 | 2.95 | 9.7 |
| `sgarch11_ghyp` | 2248 | 21.3 | 0.44 |
| `arx_sgarch11_norm` | 9.53 | 0.22 | 104.3 |
| `sgarch11_vx_std` | 29.2 | 0.74 | 34.1 |
| `archm_gjrgarch11_norm` | 12.5 | 0.08 | 79.6 |
| `archm2_egarch11_std` | 36.5 | 0.95 | 27.6 |
| `arfima_sgarch11_norm` | 224 | 0.93 | 4.5 |

The ghyp case fits the nig series, since the C++ helper does not simulate ghyp.

## Forecast (plan 3a)

`BM_Forecast/<series>/h:60`: one `forecast::forecast` of 60 steps from a fit of the series of the same name, which is
made once, outside the timing. Measured on the same machine on 2026-11-13. The core was at `542657a`, and the benchmark
was registered in the commit after it. Each case ran 5 repetitions; the values are the medians, with the standard
deviation.

| Series | Median (us) | sd (us) |
| --- | ---: | ---: |
| `s11_norm` | 0.96 | 0.02 |
| `egarch11_std` | 1.13 | 0.01 |
| `csgarch11_std` | 3.09 | 0.02 |
| `fgarch_allgarch11_norm` | 14.3 | 0.14 |
| `arfima_sgarch11_norm` | 223.2 | 0.7 |

- **csGARCH:** the closed form of `rugarch` from h = 2 on costs two `pow` per step.
- **fGARCH:** ALLGARCH computes its shock moment κ, a quadrature, once per forecast.
- **ARFIMA:** the forecast sums over the whole history at every step, which is O(n·H) with n = 5000. It is marked
  `ponytail:` in `src/forecast/forecast.cpp`.

A forecast costs well under a fit in every case. For example, the s11_norm forecast takes about 1 µs against 4.7 ms
for its fit.

## Simulation (plan 3b)

`BM_Simulate/<series>/paths:10000/h:60/threads:<N>`: one `sim::simulate` of 10 000 paths × 60 steps from a fit of the
series of the same name, made once outside the timing, with 1 thread and with the 16 threads of the machine (`hw`);
wall time. `BM_Sampler/<dist>/draws:100000`: 10⁵ draws of one distribution, at the parameters of
`Samplers.StandardizedMoments`. Measured on the same machine on 2026-11-13 at `953567b` (the benchmarks were registered
in the commit after it), 5 repetitions; medians, with the standard deviation.

| Series | 1 thread (ms) | sd | 16 threads (ms) | sd |
| --- | ---: | ---: | ---: | ---: |
| `s11_norm` | 125 | 2.8 | 21.3 | 0.9 |
| `egarch11_std` | 286 | 6.4 | 47.7 | 1.5 |
| `sgarch11_ghyp` | 182 | 7.1 | 27.9 | 0.2 |

| Distribution | 10⁵ draws (ms) | sd |
| --- | ---: | ---: |
| norm | 2.92 | 0.03 |
| std | 7.84 | 0.04 |
| ged | 11.3 | 1.4 |
| sstd | 8.90 | 0.11 |
| sged | 12.0 | 0.15 |
| nig | 10.3 | 0.12 |
| ghyp | 10.8 | 0.03 |
| jsu | 5.08 | 0.02 |

- A step costs about 0.2 µs in sGARCH: the forecast of one step from the state of the path, plus one draw. eGARCH
  pays a log of its state per step. These medians predate `274735f`, which keeps that state at a bounded size: before
  it, eGARCH, apARCH and fGARCH cost O(H) per step (apARCH 33 µs a step at H = 4000); after it, the cost per step
  does not grow with the horizon (`Simulate.LongHorizonCostsLinearTime`: 10⁵ apARCH steps in well under a second).
- The 16 threads give about 6×; the paths are independent, so the remainder is the fixed cost of the fit's state
  and of the pool.
- The samplers cost 30–120 ns a draw; ghyp and nig spend it in the GIG. Box-Muller and the state of a step dominate
  over the RNG. `ponytail:` a ziggurat and a step without allocations are the upgrades if a simulation ever needs
  them (plan 5).

## Diagnostics (plan 3c)

Measured on the machine above on 2026-11-13, starting from `f671fae` plus the diagnostics implementation.
`BM_Diagnostics/<series>/<test>` fits 5000 observations once outside the timed loop. Ljung-Box uses lag 5,
ARCH-LM uses lag 5 and fitdf 2, sign bias computes all four tests, and GOF uses 50 groups. Each case ran
5 repetitions; all statistics and p-values were finite. These are CPU-time medians and standard deviations:

| Series | Diagnostic | Median (us) | sd (us) |
| --- | --- | ---: | ---: |
| `s11_norm` | Ljung-Box | 27.87 | 1.06 |
| `s11_norm` | ARCH-LM | 22.95 | 0.27 |
| `s11_norm` | Sign bias | 38.50 | 0.92 |
| `s11_norm` | Pearson GOF | 256.70 | 10.44 |
| `sgarch11_ghyp` | Pearson GOF | 29375.00 | 1767.77 |

The ghyp GOF integrates its density between sorted residuals; it is substantially more expensive than
the closed normal CDF. It does not repeat an integral from negative infinity for every observation. The
ghyp row was measured again after the review fix that integrates a gap much narrower than the density scale
(every gap between the residuals of a fit) with a five-point rule instead of 64 points: 351 562 µs before,
29 375 µs after, with the same Pearson counts on all 108 `rugarch` cases.

Reproduce with `/c/msys64/ucrt64/bin` first on PATH:

```
cmake --preset gcc-bench
cmake --build --preset gcc-bench
build/gcc-bench/volengine_benchmarks --benchmark_filter="BM_Diagnostics|^BM_FitOne/s11_norm$" --benchmark_repetitions=5 --benchmark_out=build/diagnostics_bench.json --benchmark_out_format=json
```

The original before-Nyblom `BM_FitOne/s11_norm` measurement had a CPU median of 5.30 ms (sd 0.15 ms).
After runs concurrent with the release tests and R oracle varied enough to obscure the cost, so a control
executable was built from the original `src/fit/fit.cpp` at `f671fae`, using the same current headers,
benchmark object and other core objects. The control and the new executable then ran consecutively,
5 repetitions each:

| `BM_FitOne/s11_norm` | CPU median (ms) | sd (ms) | Wall median (ms) | sd (ms) |
| --- | ---: | ---: | ---: | ---: |
| Original fit driver (control) | 5.72 | 0.20 | 5.87 | 0.22 |
| With Nyblom | 5.62 | 0.27 | 5.64 | 0.27 |

There is no slowdown distinguishable from this run's noise; the lower median is not evidence of a speedup.
An isolated-kernel check on 5000 x 4 synthetic scores took 61 us per `nyblom_statistics` call over 10000
iterations, below the spread of the full-fit measurements. It reuses the score matrix produced for the
standard errors and adds O(T k²) accumulation and a small Cholesky solve. The singular-score guard rejects
Cholesky pivots at roundoff scale relative to their original diagonal: exact duplicate score columns can
otherwise leave a tiny positive pivot and a finite, invalid joint statistic.

## Batch scaling

`BM_Batch/threads:N` is one `ve_fit_batch` call with 20 series of T = 5000 and one spec (`s11_norm`), through the C API.
It runs on a context with N threads; `hw` is `ve_context_set_threads(ctx, 0)`, which is 16 here. Time is wall-clock
time. All 20 fits ended `CONVERGED` in every repetition. The speedup column is the single-thread time over the row's
time, both from this run.

| Threads | Median (ms) | sd (ms) | Fits per second | Speedup over 1 thread |
| --- | ---: | ---: | ---: | ---: |
| 1 | 89.9 | 0.4 | 222.5 | 1.0 |
| 2 | 47.4 | 1.4 | 421.8 | 1.9 |
| 4 | 27.5 | 0.9 | 728.6 | 3.3 |
| 8 | 20.5 | 0.3 | 974.4 | 4.4 |
| hw (16) | 17.9 | 0.5 | 1117.4 | 5.0 |

Only 20 jobs are available, so the tail of the batch limits the gain beyond 8 threads.

## TCC workload

`BM_TccGrid/threads:N` runs 20 series of T = 5000 against the grid {p, q in 1..3} × {ARMA(0,0), ARMA(1,1)} ×
{norm, std, ged}. That is 54 specs and 1080 fits in a single `ve_fit_batch` call. It is the reference for the spec goal
of under 10 s on an 8-core CPU. The goal belongs to plan 5; here it is only measured.

| Threads | Median (s) | sd (s) | Fits per second | `CONVERGED` | `MAX_ITER` |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 68.5 | 0.88 | 15.8 | 1073 | 7 |
| hw (16) | 10.7 | 0.22 | 101.2 | 1073 | 7 |

On this machine the 1080-fit grid took 10.7 s with all 16 hardware threads, above the 10 s goal; after plan 5a it
takes 4.24 s ([Plan 5a](#plan-5a-measurement-and-the-scalar-path)).

## DCC workload (plan 4a)

Measured separately on 2026-11-13 at 17:05 (UTC-3), on the same machine and Release toolchain above, after the
test and oracle processes finished. The source was `e1ee15e` plus the uncommitted plan 4a benchmark additions
in `tests/benchmarks/fit_benchmarks.cpp`. These measurements do not replace the earlier univariate run.

Reproduce, with `C:/msys64/ucrt64/bin` first on PATH on Windows:

```
cmake --preset gcc-bench
cmake --build --preset gcc-bench
build/gcc-bench/volengine_benchmarks --benchmark_filter=BM_Dcc --benchmark_repetitions=5 --benchmark_report_aggregates_only=true --benchmark_out=build/gcc-bench/bench_dcc.json --benchmark_out_format=json
```

The workload has m = 21 series and T = 5000 observations. Each series is independently simulated by
`simulate_series`, with seeds 1 through 21, from sGARCH(1,1)-std (mu = 0.05, omega = 0.01, alpha = 0.08,
beta = 0.9, nu = 8). Simulation and fitting the 21 univariates happen once, outside all timed loops.
All DCC models use order (1,1), the standard paper convention, the default optimizer limit (500) and tolerance
(1e-6), without fixed or start overrides. FDCC has three groups of seven consecutive series.

The individual cases call the same batch fitting path with one spec and one thread; the grid calls it with
DCC, aDCC and FDCC × mvnorm, mvt and mvlaplace. Timing includes standardizing one panel shared across
the grid's specs and materializing each result's R; H is never requested. Standard errors are disabled for
the fitting cases. Every case uses wall-clock time, one iteration per repetition, five repetitions.

| Individual fit (`BM_DccFit`, one thread) | Median (s) | sd (s) |
| --- | ---: | ---: |
| `dcc_mvnorm` | 0.898 | 0.027 |
| `dcc_mvt` | 1.045 | 0.050 |
| `dcc_mvlaplace` | 1.008 | 0.007 |
| `adcc_mvnorm` | 0.996 | 0.034 |
| `adcc_mvt` | 1.744 | 0.129 |
| `adcc_mvlaplace` | 1.036 | 0.015 |
| `fdcc_mvnorm` | 1.615 | 0.020 |
| `fdcc_mvt` | 1.572 | 0.095 |
| `fdcc_mvlaplace` | 1.727 | 0.101 |

| Nine-spec grid (`BM_DccGrid`) | Median (s) | sd (s) | `CONVERGED` | `MAX_ITER` | Other |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 thread | 11.274 | 0.264 | 9 | 0 | 0 |
| hw (16 threads) | 2.354 | 0.157 | 9 | 0 | 0 |

Every individual fit and every spec of both grids converged in every repetition. The ratio of the grid
medians is 4.8; only nine specs are available to schedule across 16 hardware threads. These independently
simulated series are a reproducible timing case, not evidence for the cost on every financial panel.

| Deferred standard errors (`BM_DccStandardErrors`) | Median (s) | sd (s) |
| --- | ---: | ---: |
| `dcc_mvnorm`, m = 21, T = 5000 | 3.029 | 0.036 |

The standard-error case fits DCC-mvnorm before timing, then computes both two-stage coefficient tables
from the original univariates; its timing excludes the fit. The run completed without benchmark errors.
Raw output is in the local build artifacts `build/gcc-bench/bench_dcc.json` and `bench_dcc.txt`.
No DCC profile, assembly review or before/after optimization comparison was performed in this run.

## Copula-DCC workload (plan 4b)

Measured on 2026-11-15, same machine and toolchain, plan 5c-1 (source after the commit "perf: Kendall's tau-b by
Knight's algorithm"). Plan 5c-1 column: five repetitions, medians; base column: three repetitions of the same
session (the base `BM_CopulaGrid` ends with an error); every fit converged. The base is the code at `6f7053d`, the
plan 4b code with the plan 5 changes to the plain DCC. The steps in between and the base of the secondary benchmarks are in
[Plan 5c-1 profile](profile-5c.md).

```
cmake --preset gcc-bench
cmake --build --preset gcc-bench
build/gcc-bench/volengine_benchmarks --benchmark_filter=BM_Copula --benchmark_repetitions=5 --benchmark_report_aggregates_only=true --benchmark_out=build/gcc-bench/bench_copula.json --benchmark_out_format=json
```

The workload is the plan 4a one (m = 21, T = 5000, the same 21 sGARCH(1,1)-std univariates fitted outside the
timed loops). `BM_CopulaFit` fits each of the seven forms with parametric margins on one thread; `BM_CopulaGrid`
fits the 14 specs (the seven forms, parametric and empirical) with 1 thread and all; `BM_CopulaStandardErrors`
computes the two-stage tables of a DCC-mvnorm copula after fitting it outside the timed loop.

| Individual fit (`BM_CopulaFit`, one thread) | Base (s) | Plan 5c-1 (s) |
| --- | ---: | ---: |
| `static_mvnorm_kendall_param` | 3.79 | 0.160 |
| `static_mvt_kendall_param` | error (no finite point) | 0.894 |
| `static_mvt_ml_param` | error (no finite point) | 1.74 |
| `dcc_mvnorm_param` | 0.945 | 0.197 |
| `dcc_mvt_param` | 36.4 | 3.47 |
| `adcc_mvnorm_param` | 1.05 | 0.218 |
| `adcc_mvt_param` | 36.6 | 3.56 |

| Grid and standard errors | Base | Plan 5c-1 |
| --- | ---: | ---: |
| `BM_CopulaGrid/threads:1` | error (static Student specs) | 19.8 s |
| `BM_CopulaGrid/threads:hw` | error (static Student specs) | 4.53 s |
| `BM_CopulaStandardErrors/dcc_mvnorm_param` | 4.44 s | 4.36 s |

The static Student copula used to fail at m = 21 with independent series (the profile maximum sits on the ceiling of
the shape and the fit rejected it); that is fixed. What is left above one second is the quantiles of the Student
copula (`static_mvt_ml_param`, `dcc_mvt_param`, `adcc_mvt_param`: 37 profile points each) and the perturbed points of
the standard errors; see the end of [Plan 5c-1 profile](profile-5c.md).

## DCC forecast and simulation (plan 4c)

Measured on 2026-11-13, same machine and Release toolchain as above, source `36a7b30` plus the plan 4c benchmark
additions in `tests/benchmarks/fit_benchmarks.cpp`. Five repetitions, medians; every run finished without errors.

```
cmake --preset gcc-bench
cmake --build --preset gcc-bench
build/gcc-bench/volengine_benchmarks --benchmark_filter="BM_DccForecast|BM_DccSimulate" --benchmark_repetitions=5 --benchmark_report_aggregates_only=true --benchmark_out=build/gcc-bench/bench_dcc_future.json --benchmark_out_format=json
```

The workload is the plan 4a one (m = 21, T = 5000, the 21 sGARCH(1,1)-std univariates fitted once outside the timed
loops); each case fits its DCC once before its timed loop (standard errors off) and times only the forecast or the
simulation. The copula case is a DCC-t copula with parametric margins and `mshape` fixed at 8, so that setup does not
pay the ~37 s shape profile of plan 4b.

| Forecast, h = 60 (`BM_DccForecast`) | Median (µs) | sd (µs) |
| --- | ---: | ---: |
| `dcc_mvnorm` | 582 | 20.2 |
| `adcc_mvnorm` | 575 | 2.7 |

| Simulation, 1000 paths x 60 steps (`BM_DccSimulate`) | `correlations` | 1 thread (ms) | hw (16 threads) (ms) |
| --- | --- | ---: | ---: |
| `dcc_mvnorm` | off | 356 (sd 6.7) | 58.1 (sd 3.6) |
| `dcc_mvnorm` | on | 461 (sd 16.0) | 137 (sd 7.7) |
| `adcc_mvnorm` | off | 365 (sd 10.3) | 61.3 (sd 2.6) |
| `adcc_mvnorm` | on | 461 (sd 17.7) | 137 (sd 8.7) |
| `copula_dcc_mvt_param` | off | 1120 (sd 77.8) | 152 (sd 3.0) |
| `copula_dcc_mvt_param` | on | 1212 (sd 7.3) | 225 (sd 5.5) |

Keeping R and H per path writes 2 x 441 doubles per step (about 0.42 GB for this size) and costs 30% more on one
thread, but 2.4 times more on 16 threads, where it is bound by memory bandwidth. The copula adds the quantile of
each of the 21 margins at every step (a std quantile through the inverse incomplete beta), about 3 times the plain
DCC. A Copula-DCC whose margins are nig or ghyp is far slower than the std margins measured here: their quantile is a
root solve over the quadrature cdf, about 290 µs per call (a final-review measurement, not a benchmark), so 1000 paths x
60 steps x 21 series took about 6 minutes on one thread. Plan 5c-2 replaced it by a table of each margin built once per
call (`dist::QuantileTable`): 2.7 to 3.5 µs per call, about 3 s for that run (`profile-5c.md`). No profile or optimization was done in this run; the Cholesky factor of R and the O(m^2) products per step
dominate the plain DCC.

## Plan 6a: the wheel library against the local build

`python/benchmarks/bench_library.py` times one workload on whichever library the installed `volengine` loads: 21
simulated series (T = 5000, GARCH(1,1) with Student-t(8) innovations, fixed seed), the 12 univariate fits
sGARCH, gjrGARCH and eGARCH (1,1) with norm, std, ged and sstd innovations, then a DCC(1,1) with mvnorm and one with
mvt over the sGARCH-std fits. All threads, standard errors off. The first run is a warm-up; the table is the median
and the standard deviation (population) over 10 timed runs.

A is the wheel built by `python/scripts/build_wheel.sh`, installed in a clean venv with no `VOLENGINE_LIB`, so the
library is `site-packages/volengine/_lib/libvolengine.dll`. B is the `gcc-bench` build (`build/gcc-bench`) loaded
through `VOLENGINE_LIB` in the project environment. Both were built from commit `952a594` on the machine of
[Machine and run](#machine-and-run), and the runs alternate A, B, A, B in one session.

| Run | Library | Median (s) | Std dev (s) |
| --- | --- | --- | --- |
| A1 | wheel | 0.514 | 0.015 |
| B1 | local `gcc-bench` | 0.514 | 0.014 |
| A2 | wheel | 0.522 | 0.015 |
| B2 | local `gcc-bench` | 0.522 | 0.018 |

B/A is 1.000 in both pairs, inside one standard deviation. The wheel's library (static runtime, `-DVE_BUILD_TESTS=OFF`,
no ISA flags) is as fast as the local build. `build_native.py` refuses `-march`, `-mcpu`, `-mavx` and `-mtune` in
`CFLAGS` and `CXXFLAGS`, so a wheel binary never needs more than the baseline of its compiler; Highway dispatches
on the CPU at run time.

The release builds, from the `wheels.yml` run of commit `37509da` (all seven jobs green):

| Platform | Toolchain | Wheel tag |
| --- | --- | --- |
| Linux glibc x64, arm64 | GCC 14 (gcc-toolset-14) in `manylinux_2_28` | `manylinux_2_25` |
| Linux musl x64, arm64 | GCC 14.2 in `musllinux_1_2` | `musllinux_1_2` |
| macOS arm64, x64 | Apple Clang of the runner, `MACOSX_DEPLOYMENT_TARGET=11.0` | `macosx_11_0` |
| Windows x64 | GCC (MSYS2 UCRT64), static libgcc, libstdc++ and winpthread | `win_amd64` |

GCC 14 compiled the core, so the `manylinux_2_34` fallback was not needed, and the macOS target stayed at 11.0. The
glibc wheels are tagged `manylinux_2_25`, not `2_28`: the newest `GLIBC_2.N` symbol the library imports is 2.25
(the static libstdc++ reads `getentropy`), and `build_wheel.sh` accepts a floor at or below the image's.

## Plan 6b: the C++ wrapper against direct C calls

`cpp/benchmarks/wrapper_overhead.cpp` runs the same work through the wrapper and through the C API, building the specs,
the panel, the batch and the options in every iteration on both sides, so the difference is what the wrapper adds. Every
iteration also checks that both sides report the same sum of log-likelihoods (to the bit); a mismatch skips the
benchmark with an error. Build with `-DVOLENGINE_BUILD_BENCHMARKS=ON` in `cpp/`, with `VOLENGINE_NATIVE_LIB` pointing at
the library.

- `BM_Fit*`: one sGARCH(1,1) with normal innovations on one simulated series, T = 3000, standard errors on.
- `BM_Batch*`: the 12 specs sGARCH, gjrGARCH and eGARCH (1,1) with norm, std, ged and sstd innovations, over 21 simulated
  series, T = 5000, all threads, standard errors off.

Machine and compiler as in [Machine and run](#machine-and-run) (g++ 16.2.0, Release, `-O3`), commit `c315838`, library
`libvolengine.dll` from the same commit. `--benchmark_repetitions=10 --benchmark_enable_random_interleaving=true`; the
table is the median over the 10 repetitions and the standard deviation.

| Benchmark | Direct C (ms) | Wrapper (ms) |
| --- | --- | --- |
| one fit | 1.29 (sd 0.053) | 1.32 (sd 0.187) |
| batch of 12 specs x 21 series | 284 (sd 7.0) | 281 (sd 6.9) |

The wrapper is inside one standard deviation of the C calls in both cases: its cost is noise next to the fit.

## C#: the C# binding against direct native calls

`csharp/benchmarks/VolEngine.Benchmarks/BindingOverhead.cs` runs the same work through the public C# API and through
the native declarations called by hand (the sequence a caller without the binding writes), building the specs, the
panel, the batch and the options in every iteration on both sides. Every iteration checks that both sides report the
same sum of log-likelihoods, to the bit, and throws otherwise.

- `FitOne*`: one sGARCH(1,1) with normal innovations on the `t3000` column of `tests/reference/data/sgarch11_norm.csv`,
  standard errors on.
- `Batch*`: the 12 specs sGARCH, gjrGARCH and eGARCH (1,1) with norm, std, ged and sstd innovations, over 21 series of
  T = 5000 simulated once by `Context.Simulate` (sGARCH(1,1) norm, mu 0, omega 0.02, alpha1 0.08, beta1 0.9, seed 42),
  all threads, standard errors off. The series differ from the 6b ones, so the two sections' batch times do not compare.
- `FitDcc*`: a DCC(1,1) mvnorm over the first three of those series, on sGARCH(1,1) norm fits made once in the setup,
  standard errors off; the direct side builds the DCC spec, options and batch with the native declarations.

AMD Ryzen 7 5700X (8 cores, 16 threads), Windows 10 22H2, .NET 10.0.14 (RyuJIT x86-64-v3), BenchmarkDotNet 0.15.8 with
the in-process toolchain and its default job, library `libvolengine.dll` built by MinGW (`python/scripts/build_native.py`)
from commit `ccb2651` (the DCC row: binding at commit `613be8d`, same library build).

| Benchmark | Direct calls (ms) | Binding (ms) |
| --- | --- | --- |
| one fit | 1.763 median, 2.075 mean (sd 0.562) | 1.606 median, 1.661 mean (sd 0.166) |
| batch of 12 specs x 21 series | 348.5 median, 349.0 mean (sd 6.2) | 345.2 median, 346.1 mean (sd 5.2) |
| DCC(1,1) over 3 series | 14.67 median, 14.89 mean (sd 0.68) | 14.65 median, 14.87 mean (sd 0.70) |

The binding is inside one standard deviation of the direct calls in every case: what it adds (records, enums, copies of
the results) is noise next to the fit.

## Options (plan opções A)

`tests/benchmarks/options_benchmarks.cpp`, preset `gcc-bench`, 5 repetitions, medians; AMD Ryzen 7 5700X (8 cores,
16 threads), Windows 10 22H2, GCC 15 (MinGW ucrt64), one thread, from commit `fe745f2` plus the benchmark file.

- `BM_OptionPrice`, `BM_OptionGreeks`: 1000 contracts on S = 30 (K from 0.6 to 1.6 S, t from a week to two years,
  tau = 1.45 t, r = 0.1375, vol 0.1 to 1.0, seed 20261201) per iteration.
- `BM_ImpliedVol`: the same 1000 contracts at their premiums, one in five replaced by a refusal (below the floor or
  over the ceiling).
- `BM_SurfaceSession`: one session of 100 options (6 expiries from 20 to 365 days, mids in cents on the smile
  0.3 + 0.2 ln(K/F)^2): invert every mid, admit, fit the kernel on the default grid.

| Benchmark | Median per iteration | Per option |
| --- | --- | --- |
| `BM_OptionPrice` | 50.8 us (sd 0.3) | 51 ns |
| `BM_OptionGreeks` | 71.8 us (sd 0.3) | 72 ns |
| `BM_ImpliedVol` | 598 us (sd 9) | 0.60 us |
| `BM_SurfaceSession` | 105 us (sd 8) | 1.05 us |

At these rates DataPanel's initial load (267 thousand sessions, about 27 million inversions) costs about 28 s of one
core in the library (267k x 105 us), and a night's tens of thousands of options well under a second.

End-of-plan audit (same machine and session, commit `4a72ac8`): `BM_SurfaceSession` 95.9 us, of which the kernel
alone (`BM_SurfaceKernel`, the 84 admitted inputs) is 23.3 us (24%) and the inversions and admissions the other 76%.
In the inversion, each Newton step prices the contract and then takes its vega, and both recompute exp(-r tau),
ln(F/K) and sqrt(t), which do not depend on vol. A throwaway spike that computes them once per inversion and the
premium and vega from one d1 kept every parity case bit-identical and moved `BM_ImpliedVol` from 586 to 463 us
(-21%) and `BM_SurfaceSession` from 96 to 79 us (-17%). The author accepted it: `vol_free_terms` and `price_and_vega` now serve Newton, and an A/B in one session gave `BM_ImpliedVol` 588 -> 443 us (-25%) with `BM_OptionPrice` (50.7 -> 51.5 us) and `BM_OptionGreeks` (72.4 -> 71.4 us) within noise. The kernel's
cost is its 25 exponentials per input (17 deltas and 8 tenors); about 6 s over the 267 thousand sessions, left as is.

Refusing results that overflow (2026-12-22, against commit `46c05c7`): the C ABI now computes into a buffer, checks each
result and copies to `out` only when all are finite. Intel Xeon at 2.1 GHz (4 virtual cores), Linux, GCC 14,
`gcc-bench`, one thread. One process loaded both libraries and called them in turn on the same 1000 contracts, 25,000
pairs of calls (5,000 for the implied vol), twice; the ratio is the median over the pairs. A copy of the old library
against itself gave +0.0% in the three rows.

| Call, 1000 contracts | Before | After | Paired ratio |
| --- | --- | --- | --- |
| `ve_option_price` | 47.0 us | 49.3 us | +4.7%, +4.3% |
| `ve_option_greeks` | 68.8 us | 70.9 us | +3.1%, +4.1% |
| `ve_option_implied_vol` | 446 us | 445 us | -0.6%, -0.2% |

About 2 ns per option, from the finiteness checks and from clearing and copying the buffer (one allocation per call).
`BM_OptionPriceApi` and `BM_OptionGreeksApi` cover these two calls.

## Options through the bindings (plan opções B)

One session of 100 options (6 expiries, mids in cents on the smile 0.3 + 0.2 ln(K/F)^2) through the whole pipeline of
the guides: implied vols, admission, kernel. Best of 3 over 2000 sessions (8000 for the processes), AMD Ryzen 7 5700X
(8 cores, 16 threads), Windows 10 22H2, library from commit `0339a7b` (MinGW, `gcc-release`), Python 3.14 with
NumPy 2.5, .NET 10 (RyuJIT x86-64-v3). The library alone does it in 82 us (`BM_SurfaceSession`).

| Binding | Serial (us/session) | Parallel (us/session) | 267 thousand sessions |
| --- | --- | --- | --- |
| C# | 94 | 13 (`Parallel.For`) | 25 s serial, 3.5 s parallel |
| Python | 246 | 359 (`ThreadPoolExecutor(8)`), 106 (`ProcessPoolExecutor(8)`) | 66 s serial, 28 s with 8 processes |

C# adds about 12 us per session to the library. Python added about 160 us, measured piece by piece (timeit, no
profiler): no single call dominates, each numpy or ctypes operation costs about 1 us and a session made some 150 of
them. Three of them were waste, now fixed: the native options handle was built and freed twice per session (admit and
fit, 10.6 us each; now built once per `SurfaceOptions` and shared, which the C API allows, with one default instance),
every view was copied twice (`np.ctypeslib.as_array` then `astype`, 4.4 us each over nine views; now
`ctypes.string_at` into a `bytearray` read by `np.frombuffer`, writable), and the columns went through `np.broadcast_arrays` even when they
already shared one length. `fit_surface` of an empty session went from 68 to 37 us and a whole session from 246 to
188 us (50 s for the 267 thousand). The rest holds the GIL, so threads stay slower than one thread (269 us/session with
8): the guide does not recommend them. The Python column is before the fixes.

## Audit of 2026-11-26: measured and dropped

Two ideas of a read-only performance audit, each measured with the `gcc-bench` build of the code before
(`71fdd61`) and after, run interleaved, 15 rounds, minimum of the rounds (the medians moved by up to 40% between
rounds on this machine that day). Neither gained, so neither was kept:
- The sGARCH(1,1) recursion with sigma2_{t-1} kept in a local instead of read back from the span it was just stored
  to (the suspicion was store-to-load forwarding on the critical path): `BM_Loglik/s11_norm/double` 0.988.
- `StoreU` instead of `hn::StoreN` for the full vectors of the density kernel (on AVX2 `StoreN` is a
  `BlendedStore`, a masked store, even for a full vector): `BM_Loglik/*/adjoint` 0.98 to 1.01 over s11_norm,
  s21_std, arma11_s11_ged, egarch11_std and gjrgarch11_norm.

## What the benchmarks fit

- The series are simulated by `tests/benchmarks/simulated_panel.hpp` and `tests/unit/simulated_garch.hpp`. They reuse
  the portable generators of the unit tests (Mersenne Twister with Box-Muller, no `std::normal_distribution`), so every
  standard library produces the same data.
- The plan 2a cases (`s11_norm`, `s21_std`, `arma11_s11_ged`, `arma22_s33_std`) each use a model with the spec's
  structure: persistence 0.98 split evenly over the ARCH and GARCH lags, ARMA terms of moderate size, and the spec's
  distribution (std with nu = 8, ged with nu = 1.5). The later cases use the processes of the oracle suite at their
  own parameters.
- `BM_Batch` uses sGARCH(1,1) with normal innovations. The TCC grid uses sGARCH(1,1) with Student-t (nu = 8)
  innovations, like returns, for every spec of the grid.
  - In plan 2a, about half of the `std` fits of the grid ended `FAILED` with normal innovations, because nu ran to
    infinity. That would have stopped the benchmark at its check that every fit ends `CONVERGED` or `MAX_ITER`.
  - The cause was a precision defect in the Student-t density at large nu, since fixed (see
    [Validation](../guide/validation.md#volengine-student-t-near-the-normal-limit)).
  - The grid keeps Student-t innovations so that the numbers stay comparable.
- `s21` means sGARCH(2, 1): ARCH order 2, GARCH order 1.
- The two evaluations of `BM_Loglik` are separate benchmarks (`/double` and `/dual`) so each has its own time.
- Google Benchmark appends `/real_time` and `/iterations:1` to the names of the benchmarks that use wall-clock time.
  `BM_TccGrid` runs one iteration per repetition because one iteration is already seconds long.
- The univariate fit benchmarks skip with an error if a fit ends neither `CONVERGED` nor `MAX_ITER`, or if the
  grid yields no jobs. DCC benchmarks require a finite fitted log-likelihood and report every status, including
  finite points where the optimizer stopped with `FAILED`.
- "Fits per second" is the median over the repetitions of the benchmark's rate counter (fits divided by the elapsed
  time of the run), not 1 over the median time.
- The `converged`, `max_iter` and `other` counters are the status counts of the last iteration; every iteration
  repeats the same fits. A non-zero `other` skips a univariate benchmark with an error.
