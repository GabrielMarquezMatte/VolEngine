# Opções B — C ABI e bindings Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Expor o núcleo `src/options/` (plano A) na C ABI (`ve_option_*`, `ve_surface_*`) e nos bindings C++, Python e C#, com guias, CHANGELOG e versão 1.4.0 (sem tag).

**Architecture:** Funções planas sobre arrays por coluna (preço, gregas, vol implícita), um handle de opções `ve_surface_options` (padrões embutidos, setters) usado pela admissão e pelo kernel, e um handle de resultado `ve_surface` com views. Sem `ve_context`: o paralelismo por pregão fica com o chamador (decisão do autor, 2026-12-01), documentado nos guias. Os três bindings copiam os resultados para tipos próprios; uma chamada nativa por lote, nunca por opção.

**Tech Stack:** C++23, C ABI, ctypes + numpy, .NET 10 `LibraryImport`, GoogleTest, pytest, xUnit v3.

**Spec:** `docs/superpowers/specs/2026-12-01-volengine-opcoes-design.md` (seções C ABI e Bindings). Plano anterior: `docs/superpowers/plans/2026-12-01-volengine-opcoes-a-nucleo.md`.

## Global Constraints

- A ABI só cresce: nenhuma linha existente de `volengine.h` muda. Depois de mexer no header, `python scripts/abi_contract.py write`. Seção nova com banner `/* ---- European options (ve_option_*) ---- ... Since 1.4.0. */` e outra para `ve_surface_*`.
- Convenções da C ABI (de `src/capi/`): tudo dentro de `guard`; handle nulo → `VE_INVALID_HANDLE`; ponteiro de saída, `data` ou `len` nulos → `VE_INVALID_ARGUMENT`; criadores checam `out`, põem `*out = nullptr`, validam e só então alocam; `_free` aceita nulo; assinatura com mais de 5 parâmetros leva `// NOLINTNEXTLINE(readability-function-size): the C ABI fixes this signature`.
- Validação na C ABI só pelos validadores do núcleo (`contract_error`, `greeks_error`, `vol_error`, `step_error`, `premium_error`, `bracket_error`, `forward_error`, `admission_limits_error`, `kernel_input_error`, `kernel_settings_error`); a mensagem de erro de lote começa com o índice: `"option 12: spot must be a finite positive number"`. Em erro, nenhuma saída é escrita.
- `n = 0` é válido (nada escrito; arrays podem ser nulos). Com `n > 0`, todo array nulo é `VE_INVALID_ARGUMENT`.
- Tipos na ABI só os que `ContractCheck` do C# conhece, mais `int64_t` (Task 6 o acrescenta): contagens como `size_t`, máscara como `int32_t` (0/1), lado como `int32_t`.
- Bindings: Python com `@typing.overload` só onde o retorno depende do argumento (aqui nenhum); funções Python com ≤ 5 parâmetros (agrupar em dataclasses); C# com `PublicAPI.Unshipped.txt` atualizado; C++ com `Result<T>`.
- STYLEGUIDE (nunca `else`, ≤ 60 linhas, ≤ 5 parâmetros fora da C ABI, aninhamento ≤ 3, ≤ 8 módulos por pasta), linhas ≤ 110 colunas (não há clang-format local: conferir com `awk 'length > 110'`).
- Testes C++ no preset `gcc-release` com `/c/msys64/ucrt64/bin` primeiro no `PATH`. Python: `VOLENGINE_LIB=$PWD/build/gcc-release/libvolengine.dll uv run --project python pytest python/tests -q`. C#: `VOLENGINE_LIB=$PWD/build/gcc-release/libvolengine.dll dotnet test --solution csharp/VolEngine.slnx -c Release`.
- Entre a Task 2 e a Task 6, os testes de cobertura da ABI do C# e o `python/tests/packaging/test_abi_coverage.py` ficam vermelhos (funções sem binding ainda); o `ctest` do preset principal fica verde. Ao fim da Task 6 tudo verde.
- Commits convencionais, sem `Co-Authored-By`, sem push, sem tag.

## Decisões de nome dentro da latitude do spec ("nomes finais com quem constrói")

- `ve_surface_options_create` (o repositório usa `_create`, não `_new`).
- Saídas do `ve_surface` em views separadas (`ve_surface_vol`, `_coverage`, `_option_counts`, `_expiry_counts`, `_atm`, `_rr25`, `_bf25`, `_tenor_days`, `_deltas`), no padrão `ve_sim_*`; contagens em `size_t`.
- Sem `VE_GREEK_COUNT` (a contagem 6 está no comentário); `VE_GREEK_*` são índices na saída greek-major.
- Máscara da admissão em `int32_t`.

## Review Focus

1. **Arrays de tamanhos diferentes no binding**: Python/C# recebendo colunas de comprimentos distintos devem levantar erro antes da chamada nativa (a C ABI só vê um `n`), nunca ler além do fim. Teste nas Tasks 5 e 6 (`test_mismatched_lengths_raise`, `MismatchedLengthsThrow`).
2. **Escalar onde se espera coluna (Python)**: `spot=30.0` com `strike` array deve funcionar por broadcast; dtype inteiro ou lista deve ser convertido para `float64` contíguo. Teste na Task 5 (`test_scalar_columns_broadcast`).
3. **Erro no meio do lote**: a opção 500 de 1000 inválida → status de erro, índice 500 na mensagem, saída do chamador intocada (o C ABI não escreve parcial). Teste na Task 2 (`CapiOptions.ErrorNamesTheIndexAndWritesNothing`).
4. **`n = 0` e superfície vazia**: preço/gregas/vol de lote vazio devolvem arrays vazios; `fit` de zero entradas devolve grade toda NaN e contagens zero nos três bindings. Testes nas Tasks 2, 3, 5, 6.
5. **Handle usado depois de liberado / opções compartilhadas entre threads**: `ve_surface_options` é só lido por `admit`/`fit` (const), então chamadas concorrentes com o mesmo handle são seguras; o guia diz isso. Teste na Task 3 (`CapiSurface.OptionsAreReadOnlyAcrossThreads`: 8 `std::thread` fazendo `fit` com o mesmo handle dão resultados iguais).

---

### Task 1: Ajustes do núcleo para a ABI (menores adiados do plano A)

**Files:**
- Modify: `src/options/surface.hpp`, `src/options/surface.cpp`, `src/options/admission.hpp`, `src/options/admission.cpp` (linha 21), `src/options/implied_vol.cpp` (linha longa)
- Test: `tests/unit/options/surface_test.cpp`, `tests/unit/options/parity_test.cpp`

**Interfaces:**
- Produces: `Surface::options` e `Surface::expiries` passam a `std::vector<std::size_t>`; `kernel_input_error` recusa spans de tamanhos diferentes (índice 0, mensagem "the surface input columns must have the same length").

- [ ] **Step 1: Testes que falham** — em `surface_test.cpp`:

```cpp
TEST(SurfaceTest, OutputIsBitwiseIndependentOfInputOrder) // 300 inputs (12 expiries x 25 deltas, two per expiry with equal
                                                          // delta and different vol), shuffled 5 ways: vol and coverage
                                                          // EXPECT_EQ bit for bit (not NEAR), counts equal
TEST(SurfaceTest, ColumnsOfDifferentLengthAreRefused)     // vega one shorter: kernel_input_error non-null
```
  e trocar os tipos `std::int32_t` das contagens nos testes existentes e no `parity_test.cpp` por `std::size_t`.

- [ ] **Step 2: Rodar e ver falhar** — `--gtest_filter='SurfaceTest.*'`. Esperado: falha de compilação (tipos) e, depois de trocar os tipos, `OutputIsBitwise…` e `ColumnsOfDifferent…` FAIL.

- [ ] **Step 3: Implementar** — ordenar com `std::ranges::sort` pela chave completa `(expiry, call_delta, log_days, vol, vega)` (comparação lexicográfica via `std::tie`); checagem de tamanho no início de `kernel_input_error`; contagens `std::size_t`; comentário de `admit` lista `bracket_error(rules.bracket) == nullptr` nas pré-condições; quebrar as linhas acima de 110 colunas em `src/options/` e `tests/unit/options/*_test.cpp`.

- [ ] **Step 4: Rodar e ver passar** — `--gtest_filter='Black76Test.*:ImpliedVolTest.*:AdmissionTest.*:SurfaceTest.*:ParityTest.*'` PASS (paridade continua até 1e-12).

- [ ] **Step 5: Commit** — `git commit -m "refactor(options): order-independent kernel sums, size_t counts, length check of the kernel columns"`

---

### Task 2: C ABI — preço, gregas, vol implícita

**Files:**
- Modify: `include/volengine/volengine.h` (seção nova antes de `#ifdef __cplusplus` final), `include/volengine/volengine.abi` (gerado), `CMakeLists.txt` (fonte no alvo SHARED `volengine`, ao lado de `src/capi/risk/risk_api.cpp`; teste na lista de `volengine_tests`)
- Create: `src/capi/options/option_api.cpp`
- Test: `tests/unit/capi/options/option_test.cpp`

**Interfaces:**
- Consumes: plano A (`ve::options::price`, `greeks`, `implied_vol`, validadores).
- Produces (C):

```c
#define VE_OPTION_CALL 0
#define VE_OPTION_PUT 1
#define VE_GREEK_DELTA 0
#define VE_GREEK_GAMMA 1
#define VE_GREEK_VEGA 2
#define VE_GREEK_VEGA_UNIT 3
#define VE_GREEK_THETA 4
#define VE_GREEK_RHO 5
#define VE_IV_OK 0
#define VE_IV_EXPIRED 1
#define VE_IV_BELOW_INTRINSIC 2
#define VE_IV_ABOVE_BOUND 3
#define VE_IV_NO_CONVERGENCE 4
VE_API ve_status ve_option_price(size_t n, const int32_t* side, const double* spot, const double* strike,
                                 const double* t, const double* tau, const double* rate, const double* vol, double* out);
/* out holds 6 * n doubles, greek-major: out[VE_GREEK_x * n + i]. dt and dtau per option. */
VE_API ve_status ve_option_greeks(size_t n, const int32_t* side, const double* spot, const double* strike,
                                  const double* t, const double* tau, const double* rate, const double* vol,
                                  const double* dt, const double* dtau, double* out);
VE_API ve_status ve_option_implied_vol(size_t n, const int32_t* side, const double* spot, const double* strike,
                                       const double* t, const double* tau, const double* rate, const double* premium,
                                       double low, double high, double* vol, double* vega_unit, int32_t* reason);
```

  Comentários no header com as fórmulas, os relógios e as recusas, no estilo da seção de risco. O header compila em C11 (`c_header_check.c`).

- [ ] **Step 1: Testes que falham** (`tests/unit/capi/options/option_test.cpp`, suíte `CapiOptions`):

```cpp
TEST(CapiOptions, PriceMatchesTheCore)              // 6 contracts both sides: out[i] == ve::options::price(...) bit for bit
TEST(CapiOptions, GreeksAreGreekMajor)              // n = 3: out[VE_GREEK_THETA * 3 + 1] == core greeks(contract 1).theta, all six
TEST(CapiOptions, ImpliedVolReturnsVolVegaAndReason) // ok, expired, below_intrinsic, above_bound, no_convergence in one batch;
                                                     // NaN vol/vega where refused
TEST(CapiOptions, ErrorNamesTheIndexAndWritesNothing) // 1000 options, spot[500] = 0: VE_INVALID_ARGUMENT,
                                                      // ve_last_error() starts with "option 500:", out still holds its sentinel 7.0
TEST(CapiOptions, GreeksRefuseExpiredAndNegativeSteps) // t = 0 -> VE_INVALID_ARGUMENT ("option 0:"); dtau = -1 -> same
TEST(CapiOptions, ImpliedVolRefusesBadPremiumOrBracket) // premium NaN; low = 0; low >= high -> VE_INVALID_ARGUMENT
TEST(CapiOptions, EmptyBatchIsFine)                 // n = 0 with all pointers null -> VE_OK for the three functions
TEST(CapiOptions, NullArraysAreRefused)             // n = 1 with strike null, or out null -> VE_INVALID_ARGUMENT
TEST(CapiOptions, UnknownSideIsRefused)             // side 2 -> VE_INVALID_ARGUMENT
```

- [ ] **Step 2: Rodar e ver falhar** — `--gtest_filter='CapiOptions.*'`. Esperado: não compila (funções inexistentes).

- [ ] **Step 3: Implementar** `src/capi/options/option_api.cpp`: um helper interno que monta o `Contract` de índice `i` a partir das colunas, um que checa os ponteiros (`n > 0` e algum nulo → erro), e um laço de validação que roda inteiro antes de escrever qualquer saída (validar tudo, depois calcular). Mensagem `"option " + std::to_string(i) + ": " + reason`.

- [ ] **Step 4: Gerar o contrato e rodar** — `python scripts/abi_contract.py write`; `cmake --build --preset gcc-release && ctest --preset gcc-release -R "abi_contract|style|CapiOptions" -j 8`. Esperado: PASS.

- [ ] **Step 5: Commit** — `git commit -m "feat(capi): European option prices, greeks and implied vols over arrays"`

---

### Task 3: C ABI — opções da superfície, admissão, kernel

**Files:**
- Modify: `include/volengine/volengine.h`, `include/volengine/volengine.abi`, `src/capi/handles.hpp`, `CMakeLists.txt`
- Create: `src/capi/options/surface_api.cpp`
- Test: `tests/unit/capi/options/surface_test.cpp`

**Interfaces:**
- Consumes: Task 1 (`Surface` com contagens `size_t`), plano A (`admit`, `fit_surface`, `AdmissionRules`, `KernelSettings`).
- Produces:

```c
typedef struct ve_surface_options ve_surface_options;
typedef struct ve_surface ve_surface;
VE_API ve_status ve_surface_options_create(ve_surface_options** out);   /* the defaults of the spec */
VE_API ve_status ve_surface_options_set_admission(ve_surface_options* o, double min_premium,
                                                  double max_relative_spread, double min_days);
VE_API ve_status ve_surface_options_set_vol_bracket(ve_surface_options* o, double low, double high);
VE_API ve_status ve_surface_options_set_grid(ve_surface_options* o, const double* tenor_days, size_t tenors,
                                             const double* deltas, size_t delta_count);
VE_API ve_status ve_surface_options_set_kernel(ve_surface_options* o, double tenor_bandwidth, double delta_bandwidth,
                                               double min_coverage);
VE_API void ve_surface_options_free(ve_surface_options* o);
/* options NULL = defaults. admitted[i] 1 or 0; call_delta[i] NaN where refused. A forward that is not finite and
   positive is an error; any other bad field refuses the quote. */
VE_API ve_status ve_surface_admit(const ve_surface_options* options, size_t n, const int32_t* side,
                                  const double* strike, const double* forward, const double* t, const double* days,
                                  const double* mid, const double* spread, const double* vol, const double* vega,
                                  int32_t* admitted, double* call_delta);
VE_API ve_status ve_surface_fit(const ve_surface_options* options, size_t n, const double* days,
                                const double* call_delta, const double* vol, const double* vega,
                                const int64_t* expiry, ve_surface** out);
/* Views valid until the surface is freed. Grids are tenors x deltas, a row per tenor; a null point is NaN. */
VE_API ve_status ve_surface_vol(const ve_surface* s, const double** data, size_t* len);
VE_API ve_status ve_surface_coverage(const ve_surface* s, const double** data, size_t* len);
VE_API ve_status ve_surface_option_counts(const ve_surface* s, const size_t** data, size_t* len);
VE_API ve_status ve_surface_expiry_counts(const ve_surface* s, const size_t** data, size_t* len);
VE_API ve_status ve_surface_atm(const ve_surface* s, const double** data, size_t* len);
VE_API ve_status ve_surface_rr25(const ve_surface* s, const double** data, size_t* len);
VE_API ve_status ve_surface_bf25(const ve_surface* s, const double** data, size_t* len);
VE_API ve_status ve_surface_tenor_days(const ve_surface* s, const double** data, size_t* len);
VE_API ve_status ve_surface_deltas(const ve_surface* s, const double** data, size_t* len);
VE_API void ve_surface_free(ve_surface* s);
```

  `handles.hpp`: `struct ve_surface_options { ve::options::AdmissionRules rules; ve::options::KernelSettings kernel; };` e `struct ve_surface { ve::options::Surface surface; std::vector<double> tenor_days; std::vector<double> deltas; };`.

- [ ] **Step 1: Testes que falham** (suíte `CapiSurface`):

```cpp
TEST(CapiSurface, DefaultsMatchTheSpec)             // fit of 0 inputs with default options: 8 tenor_days {30..365}, 17 deltas k/20,
                                                    // vol all NaN, counts 0, atm/rr25/bf25 8 NaN each
TEST(CapiSurface, FitMatchesTheCore)                // the 3-input case of SurfaceTest.CoverageCountsOnlyRelevantWeights through the ABI
                                                    // with set_kernel(0.05, 0.005, 0.5): vol/coverage/counts == core bit for bit
TEST(CapiSurface, AdmitMatchesTheCore)              // DataPanel's row cases (call 32 admitted, call 28 refused, put 28 admitted),
                                                    // NULL options and created options give the same output
TEST(CapiSurface, AdmitRefusesAMalformedForward)    // forward[1] = 0 -> VE_INVALID_ARGUMENT "quote 1:", outputs untouched
TEST(CapiSurface, FitRefusesMalformedInputs)        // days[2] = 0 -> VE_INVALID_ARGUMENT "input 2:", *out stays nullptr
TEST(CapiSurface, SettersValidateAndKeepTheOldValue) // set_vol_bracket(0, 1), set_grid with delta 1.1 or 0 tenors,
                                                     // set_kernel(0, ...), set_admission(NaN, ...) -> VE_INVALID_ARGUMENT,
                                                     // and a later fit still uses the previous settings
TEST(CapiSurface, CustomGridShapesTheViews)         // set_grid({30, 90}, {0.25, 0.5, 0.75}): vol len 6, atm len 2
TEST(CapiSurface, NullHandlesAndOutputs)            // NULL surface -> VE_INVALID_HANDLE; NULL data/len -> VE_INVALID_ARGUMENT;
                                                    // ve_surface_free(NULL) and ve_surface_options_free(NULL) are no-ops
TEST(CapiSurface, OptionsAreReadOnlyAcrossThreads)  // Review Focus 5: 8 std::thread fit the same 300 inputs with one options
                                                    // handle: every vol view equal bit for bit
```

- [ ] **Step 2: Rodar e ver falhar** — `--gtest_filter='CapiSurface.*'`: não compila.

- [ ] **Step 3: Implementar** `src/capi/options/surface_api.cpp` no padrão de `src/capi/results/sim_api.cpp` (views por ponteiro de membro, um helper `read_view` para `double` e outro para `size_t`); `ve_surface_fit` valida colunas com `kernel_input_error` (prefixo `"input <i>: "`) e só então aloca; `ve_surface_admit` valida todos os forwards antes de escrever.

- [ ] **Step 4: Contrato e testes** — `python scripts/abi_contract.py write`; `ctest --preset gcc-release -R "abi_contract|style|CapiSurface|CapiOptions" -j 8` PASS; `ctest --preset gcc-release -j 8` (suíte inteira) PASS.

- [ ] **Step 5: Commit** — `git commit -m "feat(capi): surface options, quote admission and the IvyDB kernel"`

---

### Task 4: Wrapper C++

**Files:**
- Create: `cpp/include/volengine/options.hpp`, `cpp/tests/options_test.cpp`
- Modify: `cpp/include/volengine/volengine.hpp` (include), `cpp/tests/CMakeLists.txt` (lista de `volengine_cpp_tests`)

**Interfaces:**
- Produces (namespace `ve::options`):
  - `enum class Side : std::int32_t { call = VE_OPTION_CALL, put = VE_OPTION_PUT };` `enum class IvReason : std::int32_t { ok = VE_IV_OK, ... };`
  - `struct Contracts { std::span<const Side> side; std::span<const double> spot, strike, t, tau, rate; };` (mesmo comprimento; o wrapper checa e devolve `Error{Status::invalid_argument, ...}` se diferirem).
  - `Result<std::vector<double>> price(const Contracts&, std::span<const double> vol);`
  - `struct Greeks { std::vector<double> delta, gamma, vega, vega_unit, theta, rho; };` `Result<Greeks> greeks(const Contracts&, std::span<const double> vol, std::span<const double> dt, std::span<const double> dtau);`
  - `struct ImpliedVols { std::vector<double> vol, vega_unit; std::vector<IvReason> reason; };` `Result<ImpliedVols> implied_vol(const Contracts&, std::span<const double> premium, double low = 0.001, double high = 5.0);`
  - `struct SurfaceOptions { double min_premium = 0.01, max_relative_spread = 0.5, min_days = 7.0, low = 0.001, high = 5.0; std::vector<double> tenor_days{...}, deltas{...}; double tenor_bandwidth = 0.1, delta_bandwidth = 0.01, min_coverage = 0.5; };` com `make_handle()` como `SimOptions`.
  - `struct Quotes { std::span<const Side> side; std::span<const double> strike, forward, t, days, mid, spread, vol, vega; };` `struct Admission { std::vector<bool> admitted; std::vector<double> call_delta; };` `Result<Admission> admit(const Quotes&, const SurfaceOptions& = {});`
  - `struct KernelInputs { std::span<const double> days, call_delta, vol, vega; std::span<const std::int64_t> expiry; };` `struct Surface { std::vector<double> tenor_days, deltas, vol, coverage; std::vector<std::size_t> option_counts, expiry_counts; std::vector<double> atm, rr25, bf25; };` `Result<Surface> fit_surface(const KernelInputs&, const SurfaceOptions& = {});` (copia as views e libera o handle).

- [ ] **Step 1: Testes que falham** em `cpp/tests/options_test.cpp`: preço do Hull (4,76/0,81); gregas greek-major desempacotadas; vol implícita ida e volta; erro com índice (`error().message` começa com `"option 1:"`); colunas de tamanhos diferentes → `invalid_argument` sem chamar a C ABI; `admit` dos casos do DataPanel; `fit_surface` de zero entradas (grade NaN) e do caso de 3 entradas com `SurfaceOptions{.tenor_bandwidth = 0.05, .delta_bandwidth = 0.005}`.

- [ ] **Step 2: Rodar e ver falhar** — conforme `cpp/README.md#building-and-testing` (biblioteca do `gcc-release` em `VOLENGINE_NATIVE_LIB`, PowerShell com ucrt64 no `PATH`). Esperado: não compila.

- [ ] **Step 3: Implementar** `options.hpp` no estilo de `risk/measures.hpp` e `simulation.hpp`.

- [ ] **Step 4: Rodar** os testes do wrapper e `python cpp/scripts/check_abi_coverage.py` — PASS, nenhuma função `ve_option_*`/`ve_surface_*` faltando.

- [ ] **Step 5: Commit** — `git commit -m "feat(cpp): options and volatility surface in the C++ wrapper"`

---

### Task 5: Python

**Files:**
- Create: `python/src/volengine/options/__init__.py` (subpacote como `risk/`), `python/tests/options/test_options.py`, `python/tests/options/test_options_oracles.py`
- Modify: `python/src/volengine/_native.py` (protótipos; um leitor de view `size_t` → `NDArray[np.uintp]` copiado, ao lado de `read_checkpoints`), `python/tests/typing_cases.py`

**Interfaces:**
- Produces (`volengine.options`):
  - `class Side(IntEnum): CALL = 0; PUT = 1` e `class IvReason(IntEnum): OK = 0; EXPIRED = 1; BELOW_INTRINSIC = 2; ABOVE_BOUND = 3; NO_CONVERGENCE = 4`.
  - `@dataclass(frozen=True) class Contracts: side; spot; strike; t; tau; rate` (array-likes; `np.broadcast_arrays` para o mesmo formato 1D, `float64`/`int32` contíguos; levanta `ValueError` se não broadcastarem).
  - `price(contracts: Contracts, vol: ArrayLike) -> NDArray[np.float64]`
  - `class Greeks(NamedTuple): delta, gamma, vega, vega_unit, theta, rho` (arrays); `greeks(contracts, vol, *, dt: ArrayLike, dtau: ArrayLike) -> Greeks`
  - `class ImpliedVols(NamedTuple): vol, vega_unit, reason` (`reason` `NDArray[np.int32]`); `implied_vol(contracts, premium, *, low=0.001, high=5.0) -> ImpliedVols`
  - `@dataclass(frozen=True) class SurfaceOptions` (campos e padrões do C++ `SurfaceOptions`; `tenor_days`/`deltas` tuplas).
  - `@dataclass(frozen=True) class Quotes: side; strike; forward; t; days; mid; spread; vol; vega`; `admit(quotes: Quotes, options: SurfaceOptions | None = None) -> tuple[NDArray[np.bool_], NDArray[np.float64]]`
  - `@dataclass(frozen=True) class KernelInputs: days; call_delta; vol; vega; expiry` (`expiry` `int64`); `fit_surface(inputs: KernelInputs, options: SurfaceOptions | None = None) -> Surface`
  - `@dataclass(frozen=True) class Surface: tenor_days, deltas (1D); vol, coverage (2D tenors × deltas, NaN nulo); option_counts, expiry_counts (2D int); atm, rr25, bf25 (1D)` — cópias; o handle nativo é liberado dentro de `fit_surface`.

- [ ] **Step 1: Testes que falham**
  - `test_options.py`: `test_price_matches_hull`, `test_greeks_unpack_greek_major`, `test_implied_vol_round_trip_and_reasons`, `test_error_names_the_index` (`VolEngineError` com `"option 1:"`), `test_mismatched_lengths_raise` (Review Focus 1: `ValueError` antes da chamada), `test_scalar_columns_broadcast` (Review Focus 2: `spot=30.0`, `strike=[25, 30, 35]`, `side=Side.CALL`), `test_integer_and_list_inputs` (`strike=[30, 35]` ints), `test_empty_batch` (Review Focus 4), `test_surface_defaults` (grade 8×17 NaN para zero entradas), `test_surface_options_validate` (`SurfaceOptions(low=0)` → `VolEngineError` ao chamar `fit_surface`), `test_threads_give_the_same_surfaces` (4 pregões, `ThreadPoolExecutor(4)` igual ao laço serial, bit a bit).
  - `test_options_oracles.py`: lê `tests/reference/fixtures/datapanel_options.json` e repete as cinco comparações de `tests/unit/options/parity_test.cpp` (mesmas tolerâncias, `conditioned`, `null` ↔ NaN), cada uma numa chamada vetorizada por seção.
  - `typing_cases.py`: `assert_type(price(...), NDArray[np.float64])`, `assert_type(greeks(...).theta, NDArray[np.float64])`, `assert_type(fit_surface(...), Surface)`.

- [ ] **Step 2: Rodar e ver falhar** — `uv run --project python pytest python/tests/options -q`: `ModuleNotFoundError`.

- [ ] **Step 3: Implementar.** Protótipos no `PROTOTYPES` (arrays como `_HANDLE`, `int64` incluso); colunas por `np.ascontiguousarray`; `admitted` lido como `int32` e convertido para `bool`; `SurfaceOptions` vira handle por `create_handle` + setters dentro de um `with`.

- [ ] **Step 4: Rodar** — `pytest python/tests -q` inteiro (inclui `test_abi_coverage`, `test_typing`, docs) e `python tests/style/check_style.py`. Esperado: PASS exceto os testes do C# ainda não feitos (fora do pytest).

- [ ] **Step 5: Commit** — `git commit -m "feat(python): volengine.options for prices, greeks, implied vols and the volatility surface"`

---

### Task 6: C#

**Files:**
- Create: `csharp/src/VolEngine/Interop/Native/NativeMethods.Options.cs`, `csharp/src/VolEngine/Options/OptionPricing.cs`, `csharp/src/VolEngine/Options/OptionTypes.cs`, `csharp/src/VolEngine/Options/VolatilitySurface.cs`, `csharp/tests/VolEngine.Tests/Options/OptionTests.cs`, `csharp/tests/VolEngine.Tests/Options/SurfaceTests.cs`
- Modify: `csharp/src/VolEngine/Interop/Handles.cs` (`SurfaceOptionsHandle`, `SurfaceHandle`), `csharp/src/VolEngine/Interop/NativeReads.cs` (leitura de view `size_t`), `csharp/src/VolEngine/PublicAPI.Unshipped.txt`, `csharp/tests/VolEngine.Tests/Support/ContractCheck.cs` (`int64_t` → `long` em `Scalars`; `Prefixes` com `VE_OPTION_` → `OptionSide`, `VE_IV_` → `ImpliedVolReason`, `VE_GREEK_` → `Greek`)

**Interfaces:**
- Produces (namespace `VolEngine`):
  - `public enum OptionSide { Call = 0, Put = 1 }`, `public enum ImpliedVolReason { Ok, Expired, BelowIntrinsic, AboveBound, NoConvergence }`, `public enum Greek { Delta, Gamma, Vega, VegaUnit, Theta, Rho }`.
  - `public sealed record OptionContracts(OptionSide[] Side, double[] Spot, double[] Strike, double[] T, double[] Tau, double[] Rate)` (construtor valida comprimentos iguais → `ArgumentException`).
  - `public static class OptionPricing`: `double[] Price(OptionContracts, double[] vol)`, `OptionGreeks Greeks(OptionContracts, double[] vol, double[] dt, double[] dtau)`, `ImpliedVols ImpliedVol(OptionContracts, double[] premium, double low = 0.001, double high = 5.0)`.
  - `public sealed record OptionGreeks(double[] Delta, double[] Gamma, double[] Vega, double[] VegaUnit, double[] Theta, double[] Rho)`; `public sealed record ImpliedVols(double[] Vol, double[] VegaUnit, ImpliedVolReason[] Reason)`.
  - `public sealed record SurfaceOptions` (propriedades `init` com os padrões; `TenorDays`/`Deltas` `IReadOnlyList<double>`).
  - `public sealed record SurfaceQuotes(OptionSide[] Side, double[] Strike, double[] Forward, double[] T, double[] Days, double[] Mid, double[] Spread, double[] Vol, double[] Vega)`; `public sealed record SurfaceInputs(double[] Days, double[] CallDelta, double[] Vol, double[] Vega, long[] Expiry)`.
  - `public static class VolatilitySurface`: `SurfaceAdmission Admit(SurfaceQuotes, SurfaceOptions? options = null)` → `record SurfaceAdmission(bool[] Admitted, double[] CallDelta)`; `SurfaceGrid Fit(SurfaceInputs, SurfaceOptions? options = null)` → `sealed record SurfaceGrid(double[] TenorDays, double[] Deltas, double[,] Vol, double[,] Coverage, int[,] OptionCounts, int[,] ExpiryCounts, double[] Atm, double[] Rr25, double[] Bf25)` (NaN = nulo, documentado no XML doc).

- [ ] **Step 1: Testes que falham** — `OptionTests`: Hull, gregas desempacotadas, ida e volta da vol, `VolEngineException` com `"option 1:"`, `MismatchedLengthsThrow` (Review Focus 1), lote vazio; paridade com `ReferenceData.Fixture("datapanel_options.json")` nas seções `price`, `greeks`, `implied_vol`. `SurfaceTests`: padrões, admissão dos casos do DataPanel, paridade nas seções `admission` e `surface`, `Parallel.For` sobre 4 pregões igual ao serial.

- [ ] **Step 2: Rodar e ver falhar** — `dotnet test --solution csharp/VolEngine.slnx -c Release`: não compila; e `ContractCheck`/`CoverageTests` falhando pelas 21 funções novas sem declaração.

- [ ] **Step 3: Implementar** no padrão de `Risk/Risk.cs` (`fixed`, `Library.EnsureLoaded()`, `Calls.Check`), handles `SafeHandle` só internos; acrescentar cada membro público a `PublicAPI.Unshipped.txt`.

- [ ] **Step 4: Rodar** — `dotnet test` inteiro PASS (inclui `ContractCheck`, `CoverageTests`); `pytest python/tests -q` PASS (cobertura da ABI agora completa).

- [ ] **Step 5: Commit** — `git commit -m "feat(csharp): OptionPricing and VolatilitySurface"`

---

### Task 7: Guias, CHANGELOG, arquitetura

**Files:**
- Modify: `docs/guide/python.md`, `docs/guide/csharp.md`, `docs/guide/cpp.md` (seção "Options and volatility surface" depois de "Risk measures"), `csharp/tests/VolEngine.Tests/Guide/GuideSnippetsTests.cs` (bloco `// BEGIN guide: options` copiado do guia), `CHANGELOG.md` (`## [Unreleased]` com `### Added`: C ABI, C++, C#, Python, na ordem do 1.3.0), `ARCHITECTURE.md` (linha `src/capi/options/`), `docs/guide/validation.md` (seção "Options": os bindings repetem a paridade)

- [ ] **Step 1: Escrever os guias.** Cada um mostra: preço e gregas de um lote; vol implícita com motivos; o pipeline de um pregão (vol → admissão → kernel) sobre dados sintéticos de 3 vencimentos que rodam como estão; três avisos: (a) os relógios `t` e `τ` e os passos `dt`, `dtau` são do chamador (exemplo com a convenção 252/365,25 como escolha do usuário, não da biblioteca); (b) formar `mid` e spread a partir de decimais ou ticks (um `ask − bid` em double pode ficar acima de `0,5·mid` na fronteira); (c) as funções são seguras entre threads e o ctypes solta o GIL: exemplo com `ThreadPoolExecutor` (Python) e `Parallel.For` (C#) sobre vários pregões.
- [ ] **Step 2: Rodar** — `pytest python/tests/docs -q` (executa os blocos do `python.md`) e `dotnet test` (snippets) PASS.
- [ ] **Step 3: Commit** — `git commit -m "docs: options and volatility surface in the three guides"`

---

### Task 8: Versão 1.4.0 (sem tag)

**Files:** os 11 do release 1.3.0 (`git show --stat 765ae9a`): `CHANGELOG.md` (`[Unreleased]` → `[1.4.0] - <data do dia>`), `CITATION.cff` (versão e `date-released`), `CMakeLists.txt`, `CONTRIBUTING.md`, `README.md`, `cpp/README.md`, `cpp/scripts/ci_check.sh`, `docs/guide/cpp.md`, `python/pyproject.toml`, `python/uv.lock`, e `csharp/src/VolEngine/VolEngine.csproj` (`PackageValidationBaselineVersion` vai para 1.3.1, o último no nuget.org).

- [ ] **Step 1:** Trocar `1.3.1` por `1.4.0` nesses arquivos (`grep -rn "1\.3\.1"` não deve sobrar fora de CHANGELOG e do baseline).
- [ ] **Step 2: Rodar** — `ctest --preset gcc-release -j 8`, `pytest python/tests -q`, `dotnet test` PASS; `ve_version` informa 1.4.0 (teste existente de versão).
- [ ] **Step 3: Commit** — `git commit -m "release: 1.4.0"` — sem tag e sem push: o autor decide.

---

### Task 9: Revisões de fim de plano (CLAUDE.md)

- [ ] **Step 1: `ponytail:ponytail-review`** sobre o diff do plano.
- [ ] **Step 2: Auditoria de performance:** medir um pregão (`BM_SurfaceSession` equivalente) pela C ABI direta, pelo Python e pelo C# (`csharp/benchmarks`), e a carga de 267 mil pregões sintéticos em Python serial e com `ThreadPoolExecutor(8)`; procurar cópias evitáveis nos bindings (broadcast, `ascontiguousarray` de arrays já contíguos, cópia das views); registrar em `docs/performance/benchmarks.md`.
- [ ] **Step 3: Relatório ao autor**; correções só com OK, cada uma em commit próprio.
