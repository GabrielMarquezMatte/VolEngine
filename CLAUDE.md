# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

VolEngine is a C++23 library for building risk models (GARCH family, DCC and copulas, forecasts and simulation,
covariance estimators, VaR/ES), exposed through a frozen C ABI and wrapped for C++, Python and C#. It is a
general-purpose library: never scope or rank work by what one consumer (the author's TCC, DataPanel) uses. Unrelated
models live in their own modules (`src/cov`, `src/risk`) and need not share the GARCH architecture.

Read before changing code: [ARCHITECTURE.md](ARCHITECTURE.md) (layers, dependency direction, C ABI stability rules),
[STYLEGUIDE.md](STYLEGUIDE.md) (literal, checkable rules), [CONTRIBUTING.md](CONTRIBUTING.md) (every build/test
command, including the C++ wrapper and NuGet package checks).

## Commands

On Windows, put `/c/msys64/ucrt64/bin` first on `PATH` before running any MinGW-built executable (Git's `mingw64`
`libstdc++` crashes them or pops `setup_proxy_wait` dialogs). Build Windows DLLs from PowerShell: a Git Bash `ld`
writes an empty `--output-def`.

```
cmake --preset gcc-release && cmake --build --preset gcc-release
ctest --preset gcc-release -j 8                      # gtest suite + C11 header check + style + abi_contract
ctest --preset gcc-release -R 'Ewma'                 # subset by regex
build/gcc-release/volengine_tests --gtest_filter='Suite.Case*'
cmake --preset gcc-asan && cmake --build --preset gcc-asan --target volengine_tests   # ASan + UBSan, Linux only
cmake --preset gcc-tsan && cmake --build --preset gcc-tsan --target volengine_tests   # TSan, Linux only
bash scripts/run_test_shards.sh build/gcc-asan/volengine_tests 4                      # the suite in parallel shards

python tests/style/check_style.py                    # no else, <=8 modules/folder, Python size limits
clang-tidy -p build/gcc-release src/fit/fit.cpp      # C++ size/params/nesting (configure with -DCMAKE_EXPORT_COMPILE_COMMANDS=ON)
python scripts/abi_contract.py write                 # after ANY change to include/volengine/volengine.h

VOLENGINE_LIB=$PWD/build/gcc-release/libvolengine.dll uv run --project python pytest python/tests -q [-k name]
uv run --project python mypy --strict python/src
VOLENGINE_LIB=$PWD/build/gcc-release/libvolengine.dll dotnet test --solution csharp/VolEngine.slnx -c Release
```

Tests run in the release preset. Benchmarks: preset `gcc-bench`, quick A/B suite in `tests/benchmarks/quick.py`,
grid profiler `volengine_grid_profile`; how to measure is in [docs/performance/measuring.md](docs/performance/measuring.md)
(compare only numbers taken in the same session on the same machine; never against an old table).

## Rules that are easy to miss

- **The C ABI only grows** (`VE_ABI_VERSION` 1 since 1.0). Never change or remove a signature or enum value. No public
  structs: opaque handles with setters; new configuration is a new function, never a new parameter or an `_ex`.
  `include/volengine/volengine.abi` must match the header (ctest `abi_contract` and CI check it).
- A new ABI function needs: the C# `LibraryImport` declaration (checked against `volengine.abi`), coverage in the C#
  test that calls every contract function, an entry in `PublicAPI.Unshipped.txt` for new public C# members (RS0016
  fails the build otherwise), the C++ wrapper in `cpp/include/volengine/`, the Python binding, the three guides in
  `docs/guide/` (C# `GuideSnippetsTests` runs the C# guide's code), and a `CHANGELOG.md` `[Unreleased]` entry.
- Style limits apply to the C ABI too: ≤ 5 parameters per function, ≤ 60 lines, nesting ≤ 3, never `else`, ≤ 8
  modules per folder (split into subfolders). A flat C ABI signature over 5 parameters needs
  `// NOLINTNEXTLINE(readability-function-size): the C ABI fixes this signature`, as in `src/capi/risk/`.
- Python functions whose return type depends on the arguments declare `@typing.overload` signatures, checked with
  `assert_type` under `mypy --strict`. Python functions over 5 parameters bundle arguments in an object or `Unpack`ed
  keywords.
- Measurements, rejected approaches and justifications go in `docs/`, never in code comments.
- Prefer stdlib, Boost.Math or another installed dependency; write an own implementation only when it is measured
  faster or more accurate, and record the measurement in `docs/performance/`.
- Oracles (rugarch, rmgarch, arch, DataPanel) are references, not law. When an oracle convention looks odd, check the
  paper and another implementation (arch, ARCHModels.jl) before copying it; record the ruling in
  `docs/guide/validation.md`. Never copy or translate `rugarch` code (GPL-3).
- Repository documents, code and identifiers are in English; working documents under `docs/superpowers/` (specs,
  plans, notes) are in Portuguese.
- Commits: conventional prefixes (`feat`, `fix`, `perf`, `docs`, `test`, `chore`, `ci`, `release`), no
  `Co-Authored-By` trailer. Pushing, tagging and publishing a release need the author's explicit OK.

## Superpowers workflow

Design specs go in `docs/superpowers/specs/YYYY-MM-DD-volengine-<topic>-design.md`, plans in
`docs/superpowers/plans/`. Large work is split into lettered plans (`5a`, `5b`, ...), each written after the previous
one's results.

**At the end of every plan executed through superpowers**, before reporting the plan done or finishing the branch,
run both and report the findings to the author:

1. **`ponytail:ponytail-review`** over the plan's diff (base = the commit before the plan's first task): what can be
   deleted, simplified or replaced by stdlib/an installed dependency.
2. **Performance audit** of the code the plan added or changed, to find bottlenecks:
   - read the hot paths for allocations inside loops, avoidable copies, repeated transcendental calls
     (`exp`, `log`, `pow`, `erfc`) that could be hoisted or shared, O(n²) work that has an O(n log n) or O(n) form,
     work redone per element that depends only on the batch, and per-element native calls from a binding;
   - measure: run the plan's Google Benchmarks (`gcc-bench`) and, when the change touches existing paths, a
     `quick.py` A/B against the plan's base commit in the same session; for a binding, time one batch through
     Python/C# against the direct C call;
   - record the numbers and the machine in `docs/performance/` and list each suspected bottleneck with its measured
     share of the time. Fix only what is measured; a speed-up that reads worse is taken only on a measured hot path
     (STYLEGUIDE priorities).

Fixes from either review are applied as their own commits after the author sees the findings.
