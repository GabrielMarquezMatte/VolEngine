# Verificação A — correção das opções e sanitizers no CI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `ve_option_price` e `ve_option_greeks` nunca devolvem `VE_OK` com resultado não finito, e o núcleo inteiro passa a rodar sob ASan+UBSan e TSan no CI.

**Architecture:** O núcleo (`src/options/black76.cpp`) marca com NaN o que não é representável; a C ABI calcula num buffer, checa e só então escreve, então `out` fica intacto na recusa. Os sanitizers entram por uma opção de CMake (`VE_SANITIZE`) com dois presets, um script que roda a suíte em shards paralelos e um workflow próprio que dispara na `develop`.

**Tech Stack:** C++23, GoogleTest, Google Benchmark, CMake presets, GCC 14 (sanitizers), GitHub Actions, pytest.

**Spec:** `docs/superpowers/specs/2026-12-22-volengine-verificacao-design.md` (aprovado em 2026-12-22), seções "Correção das opções", "Plano a" e "Registro".

**Depois deste:** plano b (fuzzing), escrito com os resultados daqui; plano c (provas).

## Global Constraints

- Sem mudança de ABI: nenhuma assinatura nem enum muda; `python scripts/abi_contract.py check` passa sem regravar `volengine.abi`.
- Resultados que continuam aceitos não mudam em nenhum bit.
- `ve_option_implied_vol` não muda de comportamento; a checagem nova fica fora de `contract_error`.
- Nenhuma supressão de sanitizer em código nosso; nenhum teste pulado ou afrouxado.
- STYLEGUIDE: nunca `else` (a regra não vale para CMake), função ≤ 60 linhas, ≤ 5 parâmetros, aninhamento ≤ 3, ≤ 8 módulos por pasta, medições só em `docs/`.
- Código e documentação pública em inglês; `docs/superpowers/` em português.
- Commits com prefixo convencional, sem `Co-Authored-By`, na `develop`. Push só com OK do autor.
- MinGW não tem ASan nem TSan: os presets novos são para Linux. A Task 1 roda em qualquer preset.

## Review Focus

1. **Uma opção ruim no meio de um lote bom:** a mensagem nomeia o índice dela e nada é escrito, nem as opções anteriores. Teste na Task 1 (`OverflowNamesTheOptionAndWritesNothing`).
2. **Extremos legítimos continuam aceitos:** opção quase vencida e fora do dinheiro (`d1` enorme) tem preço no limite, não recusa. Teste na Task 1 (`Black76Test.TinySpreadIsNotRefused`).
3. **Put vencida com desconto que zera** (`t = 0`, `r = 1000`, `tau = 50`): o preço 0 é o limite certo e segue `VE_OK`. Teste na Task 1 (`ExpiredPutWithAVanishingDiscountIsZero`).
4. **Coluna de vols implícitas com uma linha extrema:** a chamada segue `VE_OK`, a linha ruim tem motivo e as outras têm vol. Teste na Task 1 (`ImpliedVolKeepsTheColumnBesideAnOverflow`).
5. **Preset de sanitizer que compila sem instrumentar a biblioteca:** passaria sempre. A Task 2 checa o símbolo do sanitizer na `libvolengine.so` e um erro plantado.

---

### Task 1: Opções — resultado não finito nunca sai com `VE_OK`

**Files:**
- Modify: `src/options/black76.hpp`, `src/options/black76.cpp`, `src/options/admission.hpp`, `src/options/admission.cpp`
- Modify: `src/capi/options/option_api.cpp`, `include/volengine/volengine.h` (só comentários)
- Modify: `docs/guide/python.md`, `docs/guide/cpp.md`, `docs/guide/csharp.md`, `docs/performance/benchmarks.md`, `CHANGELOG.md`
- Test: `tests/unit/options/black76_test.cpp`, `tests/unit/options/admission_test.cpp`, `tests/unit/capi/options/option_test.cpp`, `python/tests/options/` (arquivo que já testa `price`), `tests/benchmarks/options_benchmarks.cpp`

**Interfaces:**
- Consumes: `ve::options::{Contract, Greeks, VolFreeTerms, price, greeks, admit}`, `ve::capi::{guard, set_error}`.
- Produces: as mesmas assinaturas, com contrato novo: `price` e `greeks` devolvem NaN (em `greeks`, os seis campos) quando, com `t > 0`, `ln(F/K)` ou `vol² t` não é finito. Mensagem da C ABI: `option <i>: the result is not finite (an input overflows)`.

**Uma regra mais larga que o spec:** o spec recusa `vol² t` infinito. Checar também `ln(F/K)` finito cobre com um só teste `D` ou `F` zero ou infinito e a razão `F/K` que zera, que daria call 0 em vez de `S`, um valor finito e errado.

- [ ] **Step 1: Benchmarks pela C ABI, antes da mudança.** Em `options_benchmarks.cpp`, `BM_OptionPriceApi` e `BM_OptionGreeksApi`: uma chamada de `ve_option_price` / `ve_option_greeks` por iteração, com os mesmos 1000 contratos de `contracts()` em colunas montadas fora do laço, `dt = 1/252`, `dtau = 1/365.25`, `SetItemsProcessed` como nos vizinhos.

- [ ] **Step 2: Medir a base.**

Run: `cmake --preset gcc-bench && cmake --build --preset gcc-bench && build/gcc-bench/volengine_benchmarks --benchmark_filter='BM_Option|BM_ImpliedVol' --benchmark_repetitions=5 --benchmark_report_aggregates_only=true`
Expected: medianas dos cinco benchmarks. Guardar o executável como `build/gcc-bench/benchmarks_base` para o A/B do Step 9.

- [ ] **Step 3: Testes que falham no núcleo.**

`black76_test.cpp`:
```cpp
TEST(Black76Test, VanishingSpreadPricesAtTheLimit)
{   // t = 1e-300, vol = 1e-300, tau = 0, r = 0, S = 30: vol sqrt(t) == 0
    // K = 30: call 0, put 0. K = 24: call 6, put 0. K = 36: call 0, put 6. Exact (EXPECT_EQ).
}
TEST(Black76Test, OverflowIsNanNeverAWrongNumber)
{   // price is NaN for both sides, and so are the six greeks, in each of:
    //   vol = 1e200, S = K = t = 1, tau = 0, r = 0        (vol^2 t overflows; the call read 0)
    //   r = -1000, tau = 50, S = K = 30, t = 1, vol = 0.3 (D infinite)
    //   r = 1000, tau = 50, same                          (D zero)
    //   S = 1e-300, K = 1e300, t = 1, vol = 100, r = 0    (F / K zero)
}
TEST(Black76Test, TinySpreadIsNotRefused)
{   // S = 30, t = 1e-8, vol = 1e-3, tau = 0, r = 0:
    // K = 36: call 0, put 6 (EXPECT_DOUBLE_EQ). K = 24: call 6, put 0.
}
```
`admission_test.cpp`:
```cpp
TEST(AdmissionTest, UndefinedDeltaRefusesTheQuote)
{   // rules.bracket = {1e-300, 5}; row(Side::call, 30.0) with vol = 1e-300, t = 1e-300: K = F and vol sqrt(t) == 0
    EXPECT_FALSE(ve::options::admit(quote, rules).has_value());
}
```

- [ ] **Step 4: Testes que falham na C ABI**, em `option_test.cpp`, com `six()` e `kUntouched`:
```cpp
TEST(CapiOptionPricing, OverflowNamesTheOptionAndWritesNothing)
{   // six() with vol 0.35, and option 3 changed, one case at a time:
    //   rate = -1000, tau = 50;  vol = 1e200;  spot = strike = 1e-300, t = 1e-20, tau = 0, rate = 0 (gamma only)
    // price (first two) and greeks (all three): VE_INVALID_ARGUMENT, every out == kUntouched, and
    EXPECT_EQ(std::string(ve_last_error()), "option 3: the result is not finite (an input overflows)");
}
TEST(CapiOptionPricing, VanishingSpreadPricesButHasNoGreeks)
{   // S = K = 30, t = vol = 1e-300, tau = 0, r = 0: ve_option_price VE_OK with out == 0; ve_option_greeks refused
}
TEST(CapiOptionPricing, ExpiredPutWithAVanishingDiscountIsZero)
{   // put, t = 0, rate = 1000, tau = 50: VE_OK, out == 0
}
TEST(CapiOptionPricing, ImpliedVolKeepsTheColumnBesideAnOverflow)
{   // six() at its own premiums for vol 0.35, option 3 with rate = -1000, tau = 50:
    // VE_OK; reason[3] != VE_IV_OK and isnan(vol[3]); the other five reasons VE_IV_OK, vol 0.35 to 1e-9
}
```
O terceiro caso dá hoje gamma infinita e as outras cinco gregas finitas; o preço dele é finito e continua aceito.

- [ ] **Step 5: Teste em Python** `test_price_refuses_a_result_that_overflows`: `price` de um lote de dois contratos, o segundo com `rate=-1000`, `tau=50`, levanta o erro da biblioteca com `match="option 1: the result is not finite"`.

- [ ] **Step 6: Rodar e ver falhar.**

Run: `cmake --preset gcc-release && cmake --build --preset gcc-release && build/gcc-release/volengine_tests --gtest_filter='Black76Test.*:AdmissionTest.*:CapiOptionPricing.*'`
Expected: falham os testes novos, menos `TinySpreadIsNotRefused`, `ExpiredPutWithAVanishingDiscountIsZero` e `ImpliedVolKeepsTheColumnBesideAnOverflow`, que travam comportamento atual.

- [ ] **Step 7: Implementar.**
  - `black76.cpp`: `price` com `t > 0` calcula `vol_free_terms` uma vez; se `vol * sqrt_t == 0`, devolve `discount * payoff(side, forward, strike)`; se `log_moneyness` ou o quadrado do spread não é finito, NaN; senão o prêmio de hoje. A ordem importa: com `D` não finito e spread zero, o limite dá NaN ou infinito e a C ABI recusa. `greeks` tem a mesma checagem de finitude e devolve os seis campos NaN. `price_and_vega` e `vega_unit` não mudam.
  - `admission.cpp`: `admit` devolve `std::nullopt` quando `d1` é NaN.
  - `option_api.cpp`: preço e gregas calculam num `std::vector<double>`; um helper `ve_status publish(const std::vector<double>& results, std::size_t n, double* out)` procura a primeira opção `i` com algum `results[g * n + i]` não finito, devolve o erro ou copia tudo para `out`.
  - Comentários de `black76.hpp`, `admission.hpp` e do cabeçalho público dizem o contrato novo. No `volengine.h`, no bloco de `ve_option_*`: `A result that is not finite (an input overflows) fails the call the same way.`, e no de `ve_surface_admit`: `a quote whose delta is undefined is refused`.

- [ ] **Step 8: Rodar tudo.**

Run: `ctest --preset gcc-release -j 8` e `VOLENGINE_LIB=$PWD/build/gcc-release/libvolengine.so uv run --project python pytest python/tests -q`
Expected: tudo passa, com `parity_test` e `abi_contract` incluídos.

- [ ] **Step 9: A/B na mesma sessão.** Recompilar `gcc-bench` e rodar `benchmarks_base` e o novo, um logo após o outro, com o filtro do Step 2.
Expected: `BM_ImpliedVol` dentro do ruído. Registrar as medianas, a máquina e o commit em `docs/performance/benchmarks.md`, seção "Options". Se preço ou gregas pela C ABI ficarem mais de 5% mais lentos, registrar a causa e levar ao autor antes de seguir.

- [ ] **Step 10: Documentação e commit.** Meia frase nos três guias, junto de "An invalid option": também falha a opção cujo resultado estoura. `CHANGELOG.md`, `## [Unreleased]` / `### Fixed`: preço e gregas recusam com `VE_INVALID_ARGUMENT` o que devolviam como NaN, infinito ou número errado (e que por isso um lote antes aceito pode passar a falhar), o preço no limite quando `vol sqrt(t)` zera, e a cotação sem delta que `ve_surface_admit` admitia.

```bash
git add src/options src/capi/options include/volengine/volengine.h tests python/tests docs/guide docs/performance/benchmarks.md CHANGELOG.md
git commit -m "fix(options): a premium or greek that overflows is refused, never returned with VE_OK"
```

---

### Task 2: `VE_SANITIZE`, presets e script de shards

**Files:**
- Modify: `CMakeLists.txt` (logo antes de `include(FetchContent)`, para instrumentar também Highway e GoogleTest), `CMakePresets.json`
- Create: `scripts/run_test_shards.sh`
- Modify: `CONTRIBUTING.md`, `CLAUDE.md` (bloco "Commands")

**Interfaces:**
- Produces: opção `VE_SANITIZE` (`""`, `address`, `thread`); presets de configuração e build `gcc-asan` e `gcc-tsan`, em `build/gcc-asan` e `build/gcc-tsan`; `bash scripts/run_test_shards.sh <binário> <n>`.

- [ ] **Step 1: CMake.** `address` aplica `-fsanitize=address,undefined -fno-sanitize-recover=all`; `thread` aplica `-fsanitize=thread`; os dois definem `_GLIBCXX_ASSERTIONS`, por `add_compile_options`, `add_link_options` e `add_compile_definitions`. Outro valor, ou MSVC com valor não vazio, é `FATAL_ERROR`.

- [ ] **Step 2: Presets** herdando `gcc-base`: `CMAKE_BUILD_TYPE=RelWithDebInfo`, `CMAKE_CXX_FLAGS_RELWITHDEBINFO` e `CMAKE_C_FLAGS_RELWITHDEBINFO` iguais a `-O1 -g1` (sem `-DNDEBUG`, para os `assert` ficarem ligados), e `VE_SANITIZE`. Build presets com os mesmos nomes.

- [ ] **Step 3: `scripts/run_test_shards.sh`.** Roda `n` processos do binário em paralelo com `GTEST_TOTAL_SHARDS`, `GTEST_SHARD_INDEX` e `--gtest_brief=1`, cada um com log próprio num diretório temporário. No fim imprime o log inteiro dos shards que falharam e a linha de resumo dos outros; sai com 1 se algum falhou, e com 2 se faltar argumento ou o binário não existir.

- [ ] **Step 4: Conferir que a instrumentação chega à biblioteca.**

Run: `for k in asan tsan; do cmake --preset gcc-$k -DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14 && cmake --build --preset gcc-$k --target volengine_tests; done; nm -D build/gcc-asan/libvolengine.so | grep -c __asan; nm -D build/gcc-tsan/libvolengine.so | grep -c __tsan`
Expected: as duas contagens maiores que 0.

- [ ] **Step 5: Erro plantado.** Sem commit: ler `data[offset + 1000000]` em `PanelView::at` e rodar `CapiPanel.*:CapiCov*` em `gcc-asan`; trocar o `std::scoped_lock` de `LazyValues::get` por nada e rodar em `gcc-tsan` os testes de `tests/unit/capi/dcc_test.cpp` que leem a covariância acumulada de um handle por duas `std::jthread`.
Expected: os dois sanitizers acusam. Desfazer com `git checkout -- src` e conferir `git status`.

- [ ] **Step 6: Suíte inteira nos dois presets.**

Run: `bash scripts/run_test_shards.sh build/gcc-asan/volengine_tests 4` e, depois, `bash scripts/run_test_shards.sh build/gcc-tsan/volengine_tests 4`
Expected: saída 0 nos dois. No protótipo foram 5276 testes aprovados e 20 pulados; agora mais os novos. Achado aqui vira correção com teste, em commit próprio.

- [ ] **Step 7: Documentação e commit.** `CONTRIBUTING.md`: seção "Sanitizers (Linux)" com os comandos dos Steps 4 e 6. `CLAUDE.md`: uma linha por preset em "Commands".

```bash
git add CMakeLists.txt CMakePresets.json scripts/run_test_shards.sh CONTRIBUTING.md CLAUDE.md tests
git commit -m "test: presets that run the core under ASan, UBSan and TSan"
```

---

### Task 3: Workflow de verificação e registro público

**Files:**
- Create: `.github/workflows/verification.yml`
- Modify: `docs/guide/validation.md` (seção "Verification", depois de "Options" e antes de "Numerical settings")

**Interfaces:**
- Consumes: presets `gcc-asan` e `gcc-tsan`, `scripts/run_test_shards.sh`.
- Produces: workflow ao qual o plano b acrescenta os jobs de fuzzing; tabela à qual os planos b e c acrescentam linhas.

- [ ] **Step 1: Workflow.** Nome `Verification`; dispara em `push` na `develop`, `pull_request` para `main` e `master`, e `workflow_dispatch`; `concurrency` e `permissions: contents: read` como no `ci.yml`. Um job em matriz (`gcc-asan`, `gcc-tsan`, `fail-fast: false`, `timeout-minutes: 45`) em `ubuntu-24.04`: instala `g++-14` e `ninja-build`, roda `sudo sysctl vm.mmap_rnd_bits=28` (sem isso o TSan pode abortar na inicialização, já na descoberta dos testes durante o build), configura com `gcc-14`/`g++-14`, compila `volengine_tests` e chama o script com 4 shards.

- [ ] **Step 2: Validar o YAML.**

Run: `python -c "import yaml,sys; d=yaml.safe_load(open('.github/workflows/verification.yml')); print(list(d['jobs']))"`
Expected: a lista com o job. A execução real só é vista depois do push autorizado: conferir então os dois jobs verdes antes de dar o plano por concluído.

- [ ] **Step 3: Seção "Verification"** em `validation.md`, em inglês: uma frase dizendo que a biblioteca **não** é formalmente verificada, os níveis (`proved`, `fuzzed`, `tested`, `assumed`; os dois primeiros ainda sem linhas) e uma tabela propriedade / nível / hipóteses / onde:
  - *tested*: sem erro de memória nem comportamento indefinido, na suíte sob ASan+UBSan; sem corrida de dados, na suíte sob TSan (vale para os caminhos que a suíte percorre); números contra os oráculos; gradientes à mão contra AD; preço e gregas aceitos são sempre finitos.
  - *assumed*: compilador, biblioteca padrão, Boost.Math, Highway, pool de threads, e que o chamador passa ponteiros do tamanho declarado e handles vivos.

- [ ] **Step 4: Commit.**

```bash
git add .github/workflows/verification.yml docs/guide/validation.md
git commit -m "ci: the core under ASan, UBSan and TSan on develop, and what is verified in the guide"
```

---

## Fim do plano

Pelo `CLAUDE.md`, antes de dar o plano por concluído: revisão `ponytail:ponytail-review` sobre o diff (base: o commit anterior à Task 1; se a skill não existir no ambiente, a mesma revisão à mão, dito ao autor) e auditoria de performance (o A/B do Step 9 da Task 1 e a busca por alocação em laço; o buffer novo é uma alocação por chamada, não por opção). Os achados vão ao autor antes de qualquer correção.
