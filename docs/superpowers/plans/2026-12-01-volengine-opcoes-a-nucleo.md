# Opções A — núcleo `src/options/` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Black-76 com dois relógios, gregas, vol implícita com motivo, admissão e kernel IvyDB como funções C++ internas em `src/options/`, provadas contra testes independentes e contra a implementação atual do DataPanel.

**Architecture:** Módulo novo `src/options/`, ao lado da pilha (como `src/linalg`): depende só da biblioteca padrão. Funções puras por opção (preço, gregas, inversão, admissão) e uma por pregão (kernel). A validação de entradas fica em funções do núcleo que devolvem a mensagem do erro, para o plano B (C ABI + bindings) reusar. Este plano não toca `volengine.h`: os testes de cobertura da ABI do C++ e do C# continuam verdes.

**Tech Stack:** C++23, GoogleTest, Google Benchmark, .NET 11 file-based app (só o gerador da fixture).

**Spec:** `docs/superpowers/specs/2026-12-01-volengine-opcoes-design.md` (aprovado; ler antes de cada tarefa).

**Plano B (depois deste):** C ABI (`ve_option_*`, `ve_surface_*`), wrapper C++, Python, C#, guias, CHANGELOG, 1.4.0. Fica separado porque `cpp/scripts/check_abi_coverage.py` e `csharp/tests/.../Interop/CoverageTests.cs` exigem que toda função do contrato seja chamada pelos bindings: a ABI e os três bindings entram juntos.

## Global Constraints

- Nenhuma convenção brasileira no núcleo: nada de 252, 365,25, calendário. Os relógios `t`, `τ` e os passos `dt`, `dtau` vêm do chamador.
- Fórmulas e constantes exatamente como na seção "Definições" do spec; constantes fixas: `1e-12` (folga do piso, passo do Newton), `1e-9` (resolução do valor no tempo), `1e-14` (precisão do Brent), 50 e 200 iterações, `0,01` (peso relevante), `1e-9` (busca do delta na grade).
- Padrões: intervalo da vol `[0.001, 5.0]`; admissão `min_premium = 0.01`, `max_relative_spread = 0.5`, `min_days = 7`; prazos `{30, 60, 91, 122, 152, 182, 273, 365}`; deltas `k / 20.0`, `k = 2..18`; `h_T = 0.1`, `h_Δ = 0.01`; `min_coverage = 0.5`.
- `N(x) = 0.5 * std::erfc(-x / std::numbers::sqrt2)`, `n(x) = std::exp(-0.5 * x * x) / std::sqrt(2π)`. Sem MathNet portado.
- STYLEGUIDE: nunca `else`, função ≤ 60 linhas, ≤ 5 parâmetros, aninhamento ≤ 3, ≤ 8 módulos por pasta, comentários sem medições (vão para `docs/`). Agrupe parâmetros em structs quando passar de 5.
- Testes no preset `gcc-release`. No Windows, `/c/msys64/ucrt64/bin` primeiro no `PATH` antes de rodar `volengine_tests`.
- Paridade com o DataPanel: `≤ 1e-12` (relativo para grandezas de ordem ≥ 1, absoluto abaixo) em preço, gregas e vol bem condicionada; vol mal condicionada comparada pelo preço na vol devolvida; motivos, máscaras e contagens exatos.
- Commits com prefixo convencional, sem `Co-Authored-By`. Sem push.

## Review Focus

1. **Taxa negativa** (`r < 0`, `D > 1`): o teto da put é `D K > K` e `F < S`; preço, inversão e admissão OTM devem usar `F`, não `S`. Teste na Task 2 (`ImpliedVolTest.NegativeRateRoundTrips`) e na Task 3 (`AdmissionTest.OutOfTheMoneyAgainstForwardNotSpot`).
2. **Relógios desencontrados**: `t ≤ 0` com `τ > 0` (preço é o limite descontado, gregas erram) e `t > 0` com `τ = 0` (`D = 1`). Teste na Task 1 (`Black76Test.ClocksMismatch`).
3. **Ordem e repetição dos vencimentos no kernel**: entradas com ids de vencimento intercalados e fora de ordem dão as mesmas contagens e (até `1e-15` relativo) a mesma vol que as ordenadas. Teste na Task 3 (`SurfaceTest.InputOrderDoesNotChangeTheSurface`).
4. **Grade sem 0,25/0,50/0,75 ou banda minúscula**: resumo NaN quando o delta falta; `h_T = 1e-6` com prazos longe dos dados dá cobertura 0 e ponto NaN, nunca `0/0` virando número. Teste na Task 3 (`SurfaceTest.SummaryWithoutItsDeltasIsNull`, `SurfaceTest.UnderflowedCoverageIsNull`).
5. **Linha ruim na admissão**: spread, vol ou vega NaN/infinito, `mid` NaN, `K ≤ 0` recusam sem lançar. Teste na Task 3 (`AdmissionTest.NonFiniteFieldsRefuse`).

---

### Task 1: Black-76 — preço, gregas, validação

**Files:**
- Create: `src/options/black76.hpp`, `src/options/black76.cpp`
- Modify: `CMakeLists.txt` (lista de fontes da `volengine_core`, depois de `src/model/...`, ordem alfabética; lista de testes, depois de `tests/unit/optim/...`)
- Test: `tests/unit/options/black76_test.cpp`

**Interfaces:**
- Produces (namespace `ve::options`):
  - `enum class Side : std::int32_t { call = 0, put = 1 };`
  - `struct Contract { Side side; double spot; double strike; double t; double tau; double rate; };`
  - `struct Step { double dt; double dtau; };`
  - `struct Greeks { double delta; double gamma; double vega; double vega_unit; double theta; double rho; };`
  - `double discount(const Contract&)` → `exp(-rate * tau)`; `double forward(const Contract&)` → `spot / discount`.
  - `double payoff(Side, double underlying, double strike)`.
  - `double d1_of(double forward, double strike, double spread)` → `(log(forward / strike) + spread * spread / 2) / spread` (mesma ordem de operações do DataPanel).
  - `double price(const Contract&, double vol)`; `double vega_unit(const Contract&, double vol)` (exige `t > 0`); `Greeks greeks(const Contract&, double vol, Step)`.
  - `const char* contract_error(const Contract&)` → `nullptr` se válido; senão mensagem: `spot`/`strike` finitos `> 0`, `t` finito, `tau` finito `≥ 0`, `rate` finito, `side` ∈ {call, put}.
  - `const char* vol_error(double vol)` → `nullptr` se finita `> 0`.
  - `const char* step_error(Step)` → `nullptr` se `dt`, `dtau` finitos `≥ 0`.

- [ ] **Step 1: Testes que falham** em `tests/unit/options/black76_test.cpp`:

```cpp
// Hull: S=42, K=40, r=0.10, t=tau=0.5, vol=0.20.
TEST(Black76Test, CallAndPutMatchHull)
{   // EXPECT_NEAR(price(call), 4.76, 0.005); EXPECT_NEAR(price(put), 0.81, 0.005);
}
// Hull: S=49, K=50, r=0.05, t=tau=0.3846, vol=0.20, Step{1.0/252, 1.0/365}.
TEST(Black76Test, GreeksMatchHull)
{   // delta 0.522 ±0.001, gamma 0.066 ±0.001, vega 0.121 ±0.001, rho 0.0891 ±0.0005, vega_unit == 100*vega ±1e-12
}
TEST(Black76Test, PutCallParityOnTheForward)   // call - put == D (F - K) ±1e-10, S=30, K in {20,30,45}, t=0.5, tau=0.725, r=0.1375
TEST(Black76Test, GreeksMatchFiniteDifferences) // both sides, two clocks (tau = 1.45 t): delta/gamma by bumping S (h = 1e-4 S),
                                                // vega_unit by vol (h = 1e-6), rho by rate (h = 1e-6, /100),
                                                // theta = -(V(t) - V(t - dt, tau - dtau)) with dt = 1/252, dtau = 3/365.25: relative 1e-5
TEST(Black76Test, ExpiredPriceIsTheDiscountedPayoff) // t = 0 and t = -0.1: D max(F-K,0) / D max(K-F,0), exact
TEST(Black76Test, ClocksMismatch)                    // Review Focus 2: t <= 0 with tau = 1 gives the discounted payoff; t = 0.5, tau = 0 gives D = 1 Black-Scholes on F = S
TEST(Black76Test, ValidationNamesTheBadField)        // contract_error non-null for spot 0, strike -1, NaN t, tau -1e-300, inf rate, side 7; vol_error(0), vol_error(NaN); step_error({-1,0}); all null for a valid contract
```

`greeks` com `t ≤ 0` é pré-condição violada (o chamador checa; o plano B devolve erro): não testar aqui.

- [ ] **Step 2: Rodar e ver falhar** — `cmake --build --preset gcc-release && build/gcc-release/volengine_tests --gtest_filter='Black76Test.*'`. Esperado: não compila (`options/black76.hpp` não existe).

- [ ] **Step 3: Implementar** `src/options/black76.{hpp,cpp}` com as fórmulas do spec. `theta = -(S n(d1) vol / (2 √t)) * dt - dtau_term * dtau`, onde `dtau_term` é `rate * D * K * N(d2)` (call) ou `-rate * D * K * N(-d2)` (put). `vega = S n(d1) √t / 100` e `vega_unit = S n(d1) √t` calculados separadamente. `N` e `n` privados no `.cpp` (anonymous namespace).

- [ ] **Step 4: Rodar e ver passar** — mesmo comando. Esperado: 7 testes PASS. Rodar também `python tests/style/check_style.py` (sem saída).

- [ ] **Step 5: Commit** — `git add src/options tests/unit/options CMakeLists.txt && git commit -m "feat(options): Black-76 on two clocks with its greeks"`

---

### Task 2: Vol implícita

**Files:**
- Create: `src/options/implied_vol.hpp`, `src/options/implied_vol.cpp`
- Modify: `CMakeLists.txt` (fonte e teste)
- Test: `tests/unit/options/implied_vol_test.cpp`

**Interfaces:**
- Consumes: Task 1 (`Contract`, `price`, `vega_unit`, `discount`, `forward`, `payoff`).
- Produces:
  - `enum class IvReason : std::int32_t { ok = 0, expired = 1, below_intrinsic = 2, above_bound = 3, no_convergence = 4 };` (os valores serão os `VE_IV_*` do plano B).
  - `struct Bracket { double low = 0.001; double high = 5.0; };`
  - `struct ImpliedVol { double vol; double vega_unit; IvReason reason; };` — `vol` e `vega_unit` NaN quando `reason != ok`.
  - `ImpliedVol implied_vol(const Contract&, double premium, Bracket)` — pré-condições: `contract_error == nullptr`, `premium` finito, `bracket_error == nullptr`.
  - `const char* bracket_error(Bracket)` → `nullptr` se `0 < low < high`, ambos finitos.

- [ ] **Step 1: Testes que falham** em `tests/unit/options/implied_vol_test.cpp`:

```cpp
TEST(ImpliedVolTest, RoundTrips)              // calls and puts, S=30, K in {15,24,30,36,60}, t in {7/252, 0.5, 2}, tau = 1.45 t,
                                              // r = 0.1375, vol in {0.05, 0.3, 1.2}: when reason == ok,
                                              // |price(vol_hat) - P| <= 1e-12 * P and |vol_hat - vol| <= 1e-9 where vega_unit >= 1e-3 * P;
                                              // vega_unit output == vega_unit(contract, vol_hat) exactly
TEST(ImpliedVolTest, NegativeRateRoundTrips)  // Review Focus 1: S=30, t=tau=1, r=-0.02 (D>1, F<S): call and put at K=29.5, vol 0.3
                                              // round-trip; a put premium P = K + (D K - K)/2 (above K, below the ceiling D K)
                                              // has reason != above_bound
TEST(ImpliedVolTest, ReasonsInOrder)          // Hull call S=42 K=40 r=0.1 t=tau=0.5: t=0 -> expired; P = floor - 1e-9 -> below_intrinsic;
                                              // P = S -> above_bound; P = floor + 1e-12 -> no_convergence; vol and vega_unit NaN in each
TEST(ImpliedVolTest, TimeValueLostToRoundingPinsNoVol) // deep ITM call S=100 K=1 t=tau=0.01: premium = floor + 1e-8*100*0.5 -> no_convergence
TEST(ImpliedVolTest, PremiumOutsideTheBracketPinsNoVol) // P = price(vol=6) with Bracket{0.001,5} -> no_convergence;
                                                        // P = price(vol=0.0005) -> no_convergence
TEST(ImpliedVolTest, CustomBracketIsHonoured)  // Bracket{0.1, 0.5}: P = price(0.3) -> ok; P = price(0.6) -> no_convergence
TEST(ImpliedVolTest, BracketValidation)        // bracket_error non-null for {0,1}, {0.5,0.5}, {1,0.5}, {NaN,1}, {0.1,inf}; null for defaults
```

- [ ] **Step 2: Rodar e ver falhar** — `--gtest_filter='ImpliedVolTest.*'`. Esperado: não compila.

- [ ] **Step 3: Implementar** `implied_vol` seguindo `ImpliedVolatility.Solve` do DataPanel (caminho `BlackScholes`) na ordem do spec:
  1. `t ≤ 0` → `expired`.
  2. `floor = D * payoff(side, F, K)`; `ceiling = S` (call) ou `D * K` (put).
  3. `P < floor - 1e-12` → `below_intrinsic`; `P >= ceiling` → `above_bound`; `P - floor < 1e-9 * max(S, D * K)` → `no_convergence`.
  4. `price(low) - P >= -1e-12` ou `price(high) - P < 0` → `no_convergence`.
  5. Newton a partir de `clamp(sqrt(2 * |log(S / D / K)| / t), low, high)` com o laço exato do DataPanel (`ImpliedVolatility.Newton`: gap 0 devolve; estreita `low`/`high` pelo sinal do gap; `next = vol - gap / vega_unit(vol)`; `|next - vol| <= 1e-12` devolve `next`; `!(next > low && next < high)` desiste; 50 iterações).
  6. Se Newton desistiu: Brent clássico sobre `(price(σ) - P) / P` no intervalo estreitado, precisão `1e-14`, até 200 iterações, com os critérios de parada do `MathNet.Numerics.RootFinding.Brent.TryFindRoot` (5.x): para com `|xMid| <= 2.220446049250313e-16·|root| + 0.5·accuracy` (`Precision.PositiveDoublePrecision`; confirmar lendo o fonte MIT do MathNet, sem copiar) ou `|f(root)| < accuracy`; falha se `xMid` não muda entre iterações, se os extremos não trocam de sinal ou se acabam as iterações. Brent num helper do anonymous namespace de `implied_vol.cpp`.
  7. `vega_unit` da saída = `vega_unit(contract, vol_hat)`.

- [ ] **Step 4: Rodar e ver passar** — `--gtest_filter='ImpliedVolTest.*'`: 7 PASS; `check_style.py` limpo.

- [ ] **Step 5: Commit** — `git commit -m "feat(options): implied vol with the reason it has none"`

---

### Task 3: Admissão e kernel da superfície

**Files:**
- Create: `src/options/admission.hpp`, `src/options/admission.cpp`, `src/options/surface.hpp`, `src/options/surface.cpp`
- Modify: `CMakeLists.txt`
- Test: `tests/unit/options/admission_test.cpp`, `tests/unit/options/surface_test.cpp`

**Interfaces:**
- Consumes: Task 1 (`Side`, `d1_of`), Task 2 (`Bracket`).
- Produces:
  - `struct AdmissionLimits { double min_premium = 0.01; double max_relative_spread = 0.5; double min_days = 7.0; };`
  - `struct Quote { Side side; double strike; double forward; double t; double days; double mid; double spread; double vol; double vega; };`
  - `struct AdmissionRules { AdmissionLimits limits; Bracket bracket; };`
  - `std::optional<double> admit(const Quote&, const AdmissionRules&)` → `N(d1_of(F, K, vol √t))` quando admitida. Pré-condição: `forward` finito `> 0` (`forward_error(double)` → `const char*`, para o plano B). Qualquer outro campo não finito recusa.
  - `struct KernelSettings { std::vector<double> tenor_days{30,60,91,122,152,182,273,365}; std::vector<double> deltas /* k/20, k=2..18 */; double tenor_bandwidth = 0.1; double delta_bandwidth = 0.01; double min_coverage = 0.5; };` com `KernelSettings default_kernel_settings()` se o inicializador de `deltas` não couber num membro.
  - `struct KernelColumns { std::span<const double> days, call_delta, vol, vega; std::span<const std::int64_t> expiry; };` (spans de mesmo tamanho).
  - `struct Surface { std::vector<double> vol, coverage; std::vector<std::int32_t> options, expiries; std::vector<double> atm, rr25, bf25; };` — grades `tenor_days.size() × deltas.size()`, linha por prazo; nulos NaN.
  - `Surface fit_surface(const KernelColumns&, const KernelSettings&)`.
  - `const char* kernel_input_error(const KernelColumns&, std::size_t& index)` → `nullptr` ou mensagem com o índice da primeira entrada fora de: `days` finito `> 0`, `call_delta ∈ [0,1]`, `vol` finita `> 0`, `vega` finito `≥ 0`.
  - `const char* kernel_settings_error(const KernelSettings&)` → grade não vazia, prazos finitos `> 0`, deltas em `[0,1]`, bandas finitas `> 0`, cobertura finita `≥ 0`; `const char* admission_limits_error(const AdmissionLimits&)` → finitos e `≥ 0`.

- [ ] **Step 1: Testes que falham.** `admission_test.cpp` porta `AdmitKeepsOnlyOutOfTheMoney`, `AdmitDropsShortCheapUnpricedAndTreeRows` (sem o caso da árvore), `AdmitKeepsOnlyMidsOfTightOffers` do `SurfaceKernelTests.cs` do DataPanel, mais:

```cpp
TEST(AdmissionTest, OutOfTheMoneyAgainstForwardNotSpot) // Review Focus 1: F = 31 (S = 30, r < 0 not needed): call K = 30.5 refused, K = 31 admitted; put K = 30.5 admitted
TEST(AdmissionTest, BoundariesAreInclusive)             // mid == 0.01, spread == 0.5*mid, days == 7, vol == 0.001, vol == 5 admitted; mid 0.0099, spread -1e-15, days 6.999, t 0 refused
TEST(AdmissionTest, NonFiniteFieldsRefuse)              // Review Focus 5: NaN spread, inf vol, NaN vega, NaN mid, strike 0 -> nullopt, no throw
TEST(AdmissionTest, DeltaIsTheForwardCallDeltaForBothSides) // put admitted: value == N(d1_of(F, K, vol*sqrt(t))) exactly, in (0,1)
TEST(AdmissionTest, ForwardValidation)                  // forward_error non-null for 0, -1, NaN, inf
```

`surface_test.cpp` porta os testes de kernel de `SurfaceKernelTests.cs` (`GridIsEveryTenorByEveryDelta` … `FitRejectsMalformedInputs`, `DefaultBandwidthsComeFromTheLimits`) com os mesmos números, mais:

```cpp
TEST(SurfaceTest, InputOrderDoesNotChangeTheSurface)  // Review Focus 3: 3 expiries ids {9, 2, 9, 5, 2, ...} shuffled vs sorted: counts equal, vol within 1e-15 relative
TEST(SurfaceTest, SummaryWithoutItsDeltasIsNull)      // Review Focus 4: deltas {0.1, 0.5, 0.9}: atm finite, rr25 and bf25 NaN
TEST(SurfaceTest, UnderflowedCoverageIsNull)          // Review Focus 4: tenor_bandwidth 1e-6, all inputs at 7 days: points at 365 days NaN, coverage 0
TEST(SurfaceTest, SettingsValidation)                 // kernel_settings_error non-null for empty tenors, tenor 0, delta 1.1, bandwidth 0, coverage -1; admission_limits_error for NaN
```

- [ ] **Step 2: Rodar e ver falhar** — `--gtest_filter='AdmissionTest.*:SurfaceTest.*'`. Esperado: não compila.

- [ ] **Step 3: Implementar.** `admission.cpp`: os testes do spec, nesta leitura. `surface.cpp`: copia as colunas para observações `{log(days), call_delta, vol, vega, expiry}`, ordena por `expiry` (`std::ranges::sort`), calcula os pesos de delta uma vez (delta-major, como `SurfaceKernel.DeltaWeights`) e os de prazo por prazo; acumula `Σ Φ`, `Σ vega Φ σ`, `Σ vega Φ`, e conta opções e vencimentos (mudança de id entre relevantes, `Φ ≥ 0.01`); ponto NaN se `coverage < min_coverage`, `Σ vega Φ <= 0` ou vol não finita; resumos por índice do delta achado com `|d − alvo| < 1e-9`, NaN se ausente ou se um ponto usado for NaN. Laço sem alocação por ponto.

- [ ] **Step 4: Rodar e ver passar** — mesmo filtro, todos PASS; `check_style.py` limpo (pasta `src/options` fica com 4 módulos).

- [ ] **Step 5: Commit** — `git commit -m "feat(options): surface admission and the IvyDB kernel"`

---

### Task 4: Fixture de paridade com o DataPanel

**Files:**
- Create: `tests/reference/oracle_datapanel_options.cs` (app .NET de arquivo único: `#:project ../../../../Projects/DataPanel/src/DataPanel.Api/DataPanel.Api.csproj`; comentário no topo diz que o caminho supõe o DataPanel ao lado e como mudá-lo)
- Create (gerados, commitados): `tests/reference/fixtures/datapanel_options.json` (para os bindings do plano B), `tests/unit/options/datapanel_cases.inc` (para o gtest; o C++ dos testes não lê JSON)
- Create: `tests/unit/options/parity_test.cpp`
- Modify: `CMakeLists.txt`, `tests/reference/README.md` (seção do oráculo novo: requisito .NET 11 e checkout do DataPanel, comando, commit do DataPanel usado), `docs/guide/validation.md` (seção "Options" ao lado de "Risk measures": oráculo, tolerâncias, regra do mal condicionado)

**Interfaces:**
- Consumes: Tasks 1–3.
- Produces: `datapanel_options.json` com `{"datapanel_commit": str, "price": [...], "greeks": [...], "implied_vol": [...], "admission": [...], "surface": [...]}`; cada caso guarda as entradas na forma das funções do núcleo (`side` 0/1, `spot`, `strike`, `t`, `tau`, `rate`, `vol`, `dt`, `dtau`, `premium`, campos de `Quote`, colunas do kernel) e as saídas do DataPanel (`null` para nulo); `implied_vol` tem `"conditioned": bool` = `vega_unit ≥ 1e-3 · premium`. O `.inc` tem os mesmos casos como arrays `inline constexpr` de structs com números em `G17`.

- [ ] **Step 1: Escrever o gerador.** Chama `Black76.Price`, `Black76.Greeks` (com `ThetaRateStep = dtau`; o DataPanel usa `dt = 1/252` fixo, então os casos gravam `dt = 1.0/252`), `ImpliedVolatility.Solve(…, OptionModel.BlackScholes)`, `SurfaceKernel.Admit` (montando `OptionGreeksRow` com `Model = BlackScholes`, `PriceSource = Mid`) e `SurfaceKernel.Fit`. Grade mínima:
  - preço/gregas: os dois lados × `S/K ∈ {0.5, 0.8, 0.95, 1, 1.05, 1.25, 2}` × `t ∈ {1/252, 7/252, 0.25, 1, 3}` × `τ ∈ {t, 1.45 t}` × `r ∈ {−0.02, 0, 0.1375, 0.5}` × `σ ∈ {0.05, 0.3, 1.5}`, mais `t ∈ {0, −0.1}` só no preço;
  - vol implícita: prêmios desses casos em `σ ∈ {0.01, 0.2, 0.8, 4.0}`, mais ao menos 5 casos por motivo de recusa, longe dos limiares `1e-12` e `1e-9` por pelo menos 10 vezes o limiar (casos rentes ficam fora, como manda o spec);
  - admissão: ao menos 200 linhas com cada regra recusando sozinha ao menos 5 vezes;
  - superfície: 6 pregões sintéticos com semente fixa (`new Random(20261201)`), 3 a 8 vencimentos de 7 a 400 dias, 10 a 30 strikes por vencimento, vols de um sorriso `0.3 + 0.2 (ln(K/F))²`, passados pelo `Admit` e pelo `Fit`; mais o pregão vazio e um de um vencimento só.

- [ ] **Step 2: Gerar** — `dotnet run tests/reference/oracle_datapanel_options.cs` (a partir da raiz). Esperado: os dois arquivos escritos e uma linha com as contagens por seção.

- [ ] **Step 3: Teste de paridade** `tests/unit/options/parity_test.cpp`: um `TEST` por seção (`ParityTest.Price`, `.Greeks`, `.ImpliedVol`, `.Admission`, `.Surface`). Tolerância: `|a − b| ≤ 1e-12 · max(1, |b|)`. Em `ImpliedVol`, motivo exato; se `conditioned`, vol até `1e-12`; senão `|price(σ̂) − P| ≤ 1e-12 · P`. Em `Greeks`, `vega_unit` não está no oráculo: checar `vega_unit == 100 · vega` até `1e-12` relativo. Em `Admission`, máscara exata e delta até `1e-12`. Em `Surface`, vol, cobertura, `atm`, `rr25`, `bf25` até `1e-12`, NaN ↔ `null`, contagens exatas.

- [ ] **Step 4: Rodar** — `--gtest_filter='ParityTest.*'`. Esperado: PASS. Se um caso divergir acima de `1e-12`, investigar a causa (ordem de operação, critério do Brent) antes de qualquer mudança de tolerância; uma divergência que reste vai para "Observed differences" de `validation.md` com o motivo, e o caso sai da paridade estrita (comparação pelo preço), nunca a tolerância global.

- [ ] **Step 5: Commit** — `git commit -m "test(options): parity with DataPanel's option pricing and surface"`

---

### Task 5: Benchmarks e arquitetura

**Files:**
- Create: `tests/benchmarks/options_benchmarks.cpp`
- Modify: `CMakeLists.txt` (`add_executable(volengine_benchmarks tests/benchmarks/fit_benchmarks.cpp tests/benchmarks/options_benchmarks.cpp)`), `ARCHITECTURE.md` (camada `src/options` ao lado de `linalg`, sem dependências; linha na tabela de responsabilidades), `docs/performance/benchmarks.md` (seção nova com máquina e medianas)

**Interfaces:**
- Consumes: Tasks 1–3.

- [ ] **Step 1: Benchmarks** — `BM_OptionPrice` (1000 contratos variados por iteração), `BM_OptionGreeks` (idem), `BM_ImpliedVol` (1000 prêmios: 80% ok, 20% recusas variadas; contador `items_per_second`), `BM_SurfaceSession` (100 opções, 6 vencimentos: admissão + kernel com os padrões). Dados determinísticos (sem `rand` não semeado).

- [ ] **Step 2: Rodar** — `cmake --preset gcc-bench && cmake --build --preset gcc-bench && build/gcc-bench/volengine_benchmarks --benchmark_filter='BM_Option|BM_ImpliedVol|BM_Surface' --benchmark_repetitions=5 --benchmark_report_aggregates_only=true`. Esperado: roda sem erro; registrar medianas e a estimativa da carga inicial (267 mil pregões × `BM_SurfaceSession` + 27 milhões × custo por inversão) em `docs/performance/benchmarks.md`.

- [ ] **Step 3: Commit** — `git commit -m "perf(options): benchmarks of pricing, inversion and one session's surface"`

---

### Task 6: Revisões de fim de plano (CLAUDE.md)

- [ ] **Step 1: `ponytail:ponytail-review`** sobre o diff do plano (base = commit anterior à Task 1). Listar os achados ao autor.
- [ ] **Step 2: Auditoria de performance** de `src/options/`: procurar alocação em laço, cópias evitáveis, `exp`/`log`/`erfc` repetidos que possam ser compartilhados (por exemplo `N(d1)` e `n(d1)` entre gregas; `exp` dos pesos do kernel), trabalho por elemento que só depende do lote; medir com os benchmarks da Task 5 e anotar a fração do tempo de cada suspeito em `docs/performance/` (perfil com `perf`/uProf só se o benchmark não explicar).
- [ ] **Step 3: Relatório ao autor** com os achados das duas revisões; correções só depois do OK, cada uma em commit próprio, com `ParityTest.*` verde antes e depois.
