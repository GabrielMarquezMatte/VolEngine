cmake_minimum_required(VERSION 3.28)
set(VE_VERSION 1.4.0 CACHE STRING "VolEngine version (x.y.z)")
project(VolEngine VERSION ${VE_VERSION} LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# No C++20 modules: without this, Ninja adds @modmap flags to compile_commands.json that clang-tidy cannot read.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS OFF)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(VE_IS_TOP_LEVEL ON)
else()
    set(VE_IS_TOP_LEVEL OFF)
endif()
option(VE_BUILD_TESTS "Build the VolEngine tests" ${VE_IS_TOP_LEVEL})
option(VE_BUILD_BENCHMARKS "Build the VolEngine benchmarks" OFF)

if(MSVC)
    # C4701 comes from Boost.Math's bessel_ik in the code-generation pass, which /external does not reach.
    set(VE_WARNING_FLAGS /W4 /WX /wd4701)
else()
    set(VE_WARNING_FLAGS -Wall -Wextra -Wpedantic -Werror)
endif()
# Every return of a named local must be elided (STYLEGUIDE "Return values"). Only GCC 14+ can report a missed
# elision; GCC and Clang already reject pessimizing and redundant moves through -Wall and -Wextra.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 14)
    list(APPEND VE_WARNING_FLAGS $<$<COMPILE_LANGUAGE:CXX>:-Wnrvo>)
endif()

# loglik<double> and loglik<Dual<N>> must round identically, and only the double path could be fused into
# multiply-adds.
set(VE_FLOAT_FLAGS)
if(NOT MSVC)
    set(VE_FLOAT_FLAGS -ffp-contract=off)
endif()

# Before the dependencies, so that Highway and GoogleTest are instrumented too. ASan and UBSan stop at the first finding.
set(VE_SANITIZE "" CACHE STRING "Sanitizer of the whole build: empty, address (with undefined), thread or fuzzer")
set_property(CACHE VE_SANITIZE PROPERTY STRINGS "" address thread fuzzer)
if(VE_SANITIZE)
    if(MSVC)
        message(FATAL_ERROR "VE_SANITIZE needs GCC or Clang")
    endif()
    if(VE_SANITIZE STREQUAL "address")
        set(VE_SANITIZE_FLAGS -fsanitize=address,undefined -fno-sanitize-recover=all)
    elseif(VE_SANITIZE STREQUAL "thread")
        set(VE_SANITIZE_FLAGS -fsanitize=thread)
    elseif(VE_SANITIZE STREQUAL "fuzzer")
        if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            message(FATAL_ERROR "VE_SANITIZE=fuzzer needs Clang, which has libFuzzer")
        endif()
        set(VE_SANITIZE_FLAGS -fsanitize=fuzzer-no-link,address,undefined -fno-sanitize-recover=all)
    else()
        message(FATAL_ERROR "VE_SANITIZE must be empty, address, thread or fuzzer, not \"${VE_SANITIZE}\"")
    endif()
    add_compile_options(${VE_SANITIZE_FLAGS})
    add_link_options(${VE_SANITIZE_FLAGS})
    add_compile_definitions(_GLIBCXX_ASSERTIONS)
endif()

include(FetchContent)
FetchContent_Declare(bs_thread_pool
    GIT_REPOSITORY https://github.com/bshoshany/thread-pool
    GIT_TAG v5.0.0
    SOURCE_SUBDIR header-only-no-cmake)
FetchContent_MakeAvailable(bs_thread_pool)
# Headers only, no Boost build: SOURCE_SUBDIR points at a directory without a CMakeLists.txt.
FetchContent_Declare(boost_math
    GIT_REPOSITORY https://github.com/boostorg/math
    GIT_TAG boost-1.87.0
    GIT_SHALLOW TRUE
    SOURCE_SUBDIR do-not-build)
FetchContent_MakeAvailable(boost_math)

# Highway: runtime-dispatched SIMD, used only inside src/simd. Static, with no tests, examples or contrib.
set(HWY_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_CONTRIB OFF CACHE BOOL "" FORCE)
set(HWY_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
set(HWY_WARNINGS_ARE_ERRORS OFF CACHE BOOL "" FORCE)
FetchContent_Declare(highway
    GIT_REPOSITORY https://github.com/google/highway
    GIT_TAG 1.2.0
    GIT_SHALLOW TRUE
    SYSTEM)
FetchContent_MakeAvailable(highway)

add_library(ve_boost_math INTERFACE)
target_include_directories(ve_boost_math SYSTEM INTERFACE ${boost_math_SOURCE_DIR}/include)
target_compile_definitions(ve_boost_math INTERFACE BOOST_MATH_STANDALONE)

add_library(volengine_core STATIC
    src/ad/special.cpp
    src/core/context.cpp
    src/dcc/copula/fit.cpp
    src/dcc/copula/margins.cpp
    src/dcc/copula/scores.cpp
    src/dcc/copula/static_fit.cpp
    src/dcc/fit.cpp
    src/dcc/future/forecast.cpp
    src/dcc/future/simulate.cpp
    src/dcc/future/state.cpp
    src/dcc/likelihood/gradient.cpp
    src/dcc/likelihood.cpp
    src/dcc/panel.cpp
    src/cov/estimators.cpp
    src/dcc/parameter_map.cpp
    src/dcc/standard_errors.cpp
    src/diagnostics/portmanteau.cpp
    src/diagnostics/sign_bias.cpp
    src/diagnostics/tails.cpp
    src/diagnostics/gof.cpp
    src/dist/cdf.cpp
    src/fit/nyblom.cpp
    src/dist/bessel.cpp
    src/dist/moments.cpp
    src/fit/batch.cpp
    src/fit/criteria.cpp
    src/fit/fit.cpp
    src/fit/standard_errors.cpp
    src/forecast/cumulative.cpp
    src/forecast/forecast.cpp
    src/forecast/variance_forecast.cpp
    src/linalg/cholesky.cpp
    src/linalg/least_squares.cpp
    src/linalg/lu.cpp
    src/linalg/symmetric_eigen.cpp
    src/model/layout.cpp
    src/model/likelihood.cpp
    src/model/likelihood/adjoint.cpp
    src/model/parameter_map.cpp
    src/model/start_values.cpp
    src/options/admission.cpp
    src/options/black76.cpp
    src/options/implied_vol.cpp
    src/options/surface.cpp
    src/risk/empirical.cpp
    src/risk/parametric.cpp
    src/sim/path.cpp
    src/sim/samplers.cpp
    src/sim/simulate.cpp
    src/sim/start.cpp
    src/simd/cholesky_kernels.cpp
    src/simd/dcc_kernels.cpp
    src/simd/density_kernels.cpp
    src/simd/reduce.cpp)
set_target_properties(volengine_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(volengine_core PUBLIC src include)
target_link_libraries(volengine_core PRIVATE ve_boost_math)
target_link_libraries(volengine_core PUBLIC hwy)
target_include_directories(volengine_core SYSTEM PUBLIC ${bs_thread_pool_SOURCE_DIR}/include)
target_compile_options(volengine_core PRIVATE ${VE_WARNING_FLAGS} ${VE_FLOAT_FLAGS})

add_library(volengine SHARED
    src/capi/version_api.cpp
    src/capi/batch_api.cpp
    src/capi/cancel_api.cpp
    src/capi/context_api.cpp
    src/capi/cov/cov_api.cpp
    src/capi/dcc/dcc_batch_api.cpp
    src/capi/dcc/dcc_standard_errors_api.cpp
    src/capi/dcc/dcc_fit_api.cpp
src/capi/dcc/dcc_forecast_api.cpp
src/capi/dcc/dcc_sim_api.cpp
    src/capi/dcc/dcc_spec_api.cpp
    src/capi/results/diagnostics_api.cpp
    src/capi/results/fit_api.cpp
    src/capi/results/forecast_api.cpp
    src/capi/results/regressor_rows.cpp
    src/capi/results/sim_api.cpp
    src/capi/options/option_api.cpp
    src/capi/options/surface_api.cpp
    src/capi/risk/risk_api.cpp
    src/capi/spec_api.cpp
    src/capi/panel_api.cpp
    src/capi/error.cpp)
target_include_directories(volengine PUBLIC include)
target_compile_definitions(volengine PRIVATE VE_BUILDING)
target_compile_options(volengine PRIVATE ${VE_WARNING_FLAGS})
target_link_libraries(volengine PRIVATE volengine_core)
if(MINGW)
    target_link_options(volengine PRIVATE
        -static-libgcc -static-libstdc++
        -Wl,-Bstatic,--whole-archive -lwinpthread -Wl,--no-whole-archive,-Bdynamic
        -Wl,--output-def,${CMAKE_CURRENT_BINARY_DIR}/volengine.def)
elseif(NOT WIN32 AND NOT APPLE)
    # libstdc++.so.6 and libgcc_s.so.1 are not on every distribution (musl, minimal images).
    # --exclude-libs keeps the symbols of the static libstdc++ out of the export table: the library exports the C interface
    # (ve_*) and nothing else, so it cannot interpose on the libstdc++ of the program that loads it, and the ABI dump
    # lists only the interface.
    target_link_options(volengine PRIVATE -static-libstdc++ -static-libgcc -Wl,--exclude-libs,ALL)
elseif(APPLE)
    # libc++ marks the typeinfo of its templates (std::function, ...) visible whatever -fvisibility says, and they end up
    # in the export table; only the C interface is exported.
    target_link_options(volengine PRIVATE "LINKER:-exported_symbol,_ve_*")
endif()

if(VE_BUILD_TESTS)
    enable_testing()
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_Declare(googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.17.0.tar.gz)
    FetchContent_MakeAvailable(googletest)

    add_library(volengine_c_header_check OBJECT tests/unit/capi/c_header_check.c)
    target_link_libraries(volengine_c_header_check PRIVATE volengine)
    target_compile_options(volengine_c_header_check PRIVATE ${VE_WARNING_FLAGS})

    add_executable(volengine_tests
        tests/unit/ad/dual_test.cpp
        tests/unit/ad/special_test.cpp
        tests/unit/capi/abi_test.cpp
        tests/unit/capi/batch_test.cpp
        tests/unit/capi/cancel/cancel_test.cpp
        tests/unit/capi/cancel/deprecated_test.cpp
        tests/unit/capi/context_test.cpp
        tests/unit/capi/cov/cov_test.cpp
        tests/unit/capi/dcc_test.cpp
        tests/unit/capi/results/fit_accessors_test.cpp
        tests/unit/capi/results/forecast_test.cpp
        tests/unit/capi/panel_test.cpp
        tests/unit/capi/results/sim_test.cpp
        tests/unit/capi/options/option_test.cpp
        tests/unit/capi/options/surface_test.cpp
        tests/unit/capi/risk/risk_test.cpp
        tests/unit/capi/spec_test.cpp
        tests/unit/cov/estimators_test.cpp
        tests/unit/dcc/copula/fit_test.cpp
        tests/unit/dcc/copula/margins_test.cpp
        tests/unit/dcc/copula/scores_test.cpp
        tests/unit/dcc/copula/standard_errors_test.cpp
        tests/unit/dcc/copula/static_fit_test.cpp
        tests/unit/dcc/future/forecast_oracle_test.cpp
        tests/unit/dcc/future/forecast_test.cpp
        tests/unit/dcc/future/simulate_test.cpp
        tests/unit/dcc/future/state_test.cpp
        tests/unit/dcc/batch_test.cpp
        tests/unit/dcc/fit_test.cpp
        tests/unit/dcc/likelihood/gradient_test.cpp
        tests/unit/dcc/oracles/copula_oracle_test.cpp
        tests/unit/dcc/oracles/oracle_test.cpp
        tests/unit/dcc/likelihood_test.cpp
        tests/unit/dcc/panel_test.cpp
        tests/unit/dcc/parameter_map_test.cpp
        tests/unit/dcc/recursion_test.cpp
        tests/unit/dcc/standard_errors_test.cpp
        tests/unit/dist/cdf_test.cpp
        tests/unit/diagnostics/portmanteau_test.cpp
        tests/unit/diagnostics/sign_bias_test.cpp
        tests/unit/diagnostics/gof_test.cpp
        tests/unit/fit/nyblom_test.cpp
        tests/unit/capi/results/diagnostics_test.cpp
        tests/unit/dist/bessel_test.cpp
        tests/unit/dist/densities_test.cpp
        tests/unit/dist/moments_test.cpp
        tests/unit/fit/criteria_test.cpp
        tests/unit/fit/fit_test.cpp
        tests/unit/fit/standard_errors_test.cpp
        tests/unit/forecast/forecast_test.cpp
        tests/unit/forecast/state_test.cpp
        tests/unit/garch/csgarch_test.cpp
        tests/unit/garch/egarch_test.cpp
        tests/unit/garch/gjrgarch_test.cpp
        tests/unit/garch/power_garch_test.cpp
        tests/unit/garch/sgarch_test.cpp
        tests/unit/garch/step_test.cpp
        tests/unit/linalg/least_squares_test.cpp
        tests/unit/linalg/lu_test.cpp
        tests/unit/linalg/symmetric_eigen_test.cpp
        tests/unit/mean/arma_test.cpp
        tests/unit/mean/fractional_test.cpp
        tests/unit/model/layout_test.cpp
        tests/unit/model/likelihood_test.cpp
        tests/unit/model/loglik_adjoint_test.cpp
        tests/unit/model/parameter_map_test.cpp
        tests/unit/model/start_values_test.cpp
        tests/unit/optim/lbfgs_test.cpp
        tests/unit/options/admission_test.cpp
        tests/unit/options/black76_test.cpp
        tests/unit/options/implied_vol_test.cpp
        tests/unit/options/parity_test.cpp
        tests/unit/options/surface_test.cpp
        tests/unit/risk/measures_test.cpp
        tests/unit/sim/philox_test.cpp
        tests/unit/sim/samplers_test.cpp
        tests/unit/sim/simulate_test.cpp
        tests/unit/sim/start_test.cpp
        tests/unit/simd/cholesky_kernels_test.cpp
        tests/unit/simd/dcc_kernels_test.cpp
        tests/unit/simd/density_kernels_test.cpp
        tests/unit/simd/reduce_test.cpp)
    target_include_directories(volengine_tests PRIVATE tests/unit)
    target_compile_definitions(volengine_tests PRIVATE VE_TEST_DATA_DIR="${CMAKE_SOURCE_DIR}/tests/reference/data")
    target_link_libraries(volengine_tests PRIVATE volengine_core volengine GTest::gtest_main ve_boost_math)
    target_compile_options(volengine_tests PRIVATE ${VE_WARNING_FLAGS} ${VE_FLOAT_FLAGS})
    include(GoogleTest)
    gtest_discover_tests(volengine_tests)

    # tests/fuzz/<name>_fuzz.cpp searches with libFuzzer under VE_SANITIZE=fuzzer; every other build replays its saved
    # inputs, tests/fuzz/corpus/<name>.
    add_custom_target(volengine_fuzz)
    function(ve_add_fuzz_target name library)
        set(target volengine_fuzz_${name})
        add_executable(${target} tests/fuzz/${name}_fuzz.cpp)
        target_link_libraries(${target} PRIVATE ${library})
        target_compile_options(${target} PRIVATE ${VE_WARNING_FLAGS} ${VE_FLOAT_FLAGS})
        add_dependencies(volengine_fuzz ${target})
        if(VE_SANITIZE STREQUAL "fuzzer")
            target_link_options(${target} PRIVATE -fsanitize=fuzzer)
        else()
            target_sources(${target} PRIVATE tests/fuzz/replay.cpp)
            add_test(NAME fuzz_replay_${name} COMMAND ${target} ${CMAKE_SOURCE_DIR}/tests/fuzz/corpus/${name})
        endif()
    endfunction()
    ve_add_fuzz_target(flat volengine)
    ve_add_fuzz_target(univariate volengine)
    ve_add_fuzz_target(dcc volengine)
    ve_add_fuzz_target(maps volengine_core)

    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_test(NAME style
        COMMAND Python3::Interpreter ${CMAKE_SOURCE_DIR}/tests/style/check_style.py ${CMAKE_SOURCE_DIR})

    # include/volengine/volengine.abi is the contract of volengine.h; a change to the header is a change to the file.
    add_test(NAME abi_contract
        COMMAND Python3::Interpreter ${CMAKE_SOURCE_DIR}/scripts/abi_contract.py check)
    add_test(NAME abi_contract_unit
        COMMAND Python3::Interpreter -m unittest discover -s ${CMAKE_SOURCE_DIR}/tests/abi)
    if(UNIX)
        add_test(NAME test_shards_unit
            COMMAND Python3::Interpreter -m unittest discover -s ${CMAKE_SOURCE_DIR}/tests/scripts)
    endif()
endif()

if(VE_BUILD_BENCHMARKS)
    set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_WERROR OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(benchmark
        URL https://github.com/google/benchmark/archive/refs/tags/v1.9.1.tar.gz
        URL_HASH SHA256=32131c08ee31eeff2c8968d7e874f3cb648034377dfc32a4c377fa8796d84981
        SYSTEM)
    FetchContent_MakeAvailable(benchmark)

    add_executable(volengine_benchmarks tests/benchmarks/fit_benchmarks.cpp tests/benchmarks/options_benchmarks.cpp)
    target_include_directories(volengine_benchmarks PRIVATE tests/unit tests/benchmarks)
    target_link_libraries(volengine_benchmarks PRIVATE volengine_core volengine benchmark::benchmark)
    target_compile_options(volengine_benchmarks PRIVATE ${VE_WARNING_FLAGS} ${VE_FLOAT_FLAGS})
    if(MINGW)
        target_link_options(volengine_benchmarks PRIVATE -static-libgcc -static-libstdc++)
    endif()
    add_executable(volengine_grid_profile tests/benchmarks/grid_profile.cpp)
    target_include_directories(volengine_grid_profile PRIVATE tests/unit tests/benchmarks)
    target_link_libraries(volengine_grid_profile PRIVATE volengine_core)
    target_compile_options(volengine_grid_profile PRIVATE ${VE_WARNING_FLAGS} ${VE_FLOAT_FLAGS})
    if(MINGW)
        target_link_options(volengine_grid_profile PRIVATE -static-libgcc -static-libstdc++)
    endif()
endif()
