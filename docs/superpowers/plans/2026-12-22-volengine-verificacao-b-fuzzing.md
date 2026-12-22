# Verificação B — fuzzing da C ABI e dos mapas de parâmetros Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Quatro alvos de fuzzing cobrem a C ABI e os mapas de parâmetros, rodam no CI, e cada falha que acham vira correção, teste com nome e entrada de corpus.

**Architecture:** Cada alvo é um arquivo com `LLVMFuzzerTestOneInput`, que lê bytes como uma sequência de chamadas e aborta quando uma propriedade falha. O mesmo arquivo compila de dois jeitos: com libFuzzer (Clang, preset `clang-fuzz`) para procurar, e com um `main` próprio, em qualquer compilador, para reexecutar o corpus versionado no `ctest`.

**Tech Stack:** C++23, libFuzzer + ASan + UBSan (Clang 19), CMake presets, GoogleTest, GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-12-22-volengine-verificacao-design.md` (aprovado em 2026-12-22), seções "Plano b: fuzzing" e "Registro".

**Antes deste:** plano a (concluído, `39505b8`). **Depois deste:** plano c (provas).

## O que os protótipos já mostraram

Protótipos descartáveis dos quatro alvos, fora do repositório, neste contêiner (4 núcleos), cerca de 3 minutos por alvo. O núcleo compila com Clang 19 e libFuzzer sem mudança no código.

| Alvo | Execuções/s | Corpus | Reexecução em release | Achados |
|---|---|---|---|---|
| funções planas | 33 a 90 | 378 | 5,7 s | 1 |
| univariado | 130 a 650 | 1.062 | 3,0 s | 1 |
| DCC e cópulas | 41 a 43 | 237 | 0,3 s | 0 |
| mapas | 3.000 a 7.300 | 1.255 | 0,2 s | 2 |

Os quatro achados, todos em entrada extrema e nenhum visto em ajuste realista:

1. **Risco, erro interno.** `ve_risk_parametric` com ged e `shape = DBL_MAX` devolve `VE_INTERNAL_ERROR`: `gamma_q_inv` lança em `src/dist/cdf.cpp:253`. Com `shape = 1.7e308` o resultado sai certo (VaR 1,69741 a 99%).
2. **Univariado, assert violado.** Uma série não constante cuja variância some no `double` (escala `1e-160` ou menor) chega a `to_unconstrained` com escala 0. Em release o ajuste termina `VE_FIT_FAILED`, que é a resposta certa, mas só por sorte: o núcleo roda com uma precondição quebrada.
3. **Mapa do iGARCH.** Com beta perto de 0, os alphas somam `1 + 2,2e-16`: `is_valid` recusa o ponto e o beta derivado sai `-1,1e-16`. O comentário de `is_valid` promete que toda estimativa passa. Em 200 mil pontos, 849 com `|u| <= 50` e nenhum com `|u| <= 20`; em 300 ajustes iGARCH(2,1) simulados, nenhum beta negativo.
4. **Mapa do ALLGARCH.** Com `kappa` subnormal, `to_natural` devolve alpha 0 em vez de NaN: `is_valid` recusa e a verossimilhança aceita.

## Global Constraints

- Sem mudança de ABI: nenhuma assinatura nem enum muda. O texto do header muda (Task 2) e `python scripts/abi_contract.py check` continua passando; se acusar, regravar com `write` e conferir que só comentários mudaram.
- Resultados finitos que a biblioteca já devolve não mudam em nenhum bit, fora os casos dos achados.
- Nenhuma supressão de sanitizer em código nosso; nenhum teste pulado ou afrouxado.
- Uma propriedade só é relaxada com o motivo escrito no alvo e no relatório final. Falha não se resolve estreitando o gerador.
- Os alvos respeitam o que a C ABI não pode checar: tamanho dos ponteiros e handles vivos.
- Um thread por contexto nos alvos, para a falha se repetir.
- STYLEGUIDE: nunca `else` (a regra não vale para CMake), função ≤ 60 linhas, ≤ 5 parâmetros, aninhamento ≤ 3, ≤ 8 módulos por pasta, medições só em `docs/`.
- Código e documentação pública em inglês; `docs/superpowers/` em português.
- Commits com prefixo convencional, sem `Co-Authored-By`, na `develop`. Push só com OK do autor.
- libFuzzer é só para Linux aqui; a reexecução do corpus roda em todos os presets, MinGW e MSVC inclusive.

## Desvios do design

- **DCC com T de 100 a 116**, não até 64: a biblioteca recusa DCC com menos de 100 observações (`src/dcc/panel.cpp:15`). O univariado segue com T até 64.
- **Mapas com `|u| <= 700`**, não qualquer vetor finito. Além disso `exp(u)` estoura ou some por definição (`delta = exp(u) = 0`), e o par "checagem recusa, verossimilhança aceita" aparece sem que haja erro a corrigir. Também só entram specs cujo ponto `u = 0` é válido: um parâmetro fixado fora do domínio é recusado antes de otimizar.
- **O agendamento semanal só começa quando o workflow chegar à `master`**, no próximo release: o GitHub lê agendamentos só do branch padrão. Até lá, o disparo manual faz o mesmo.

## Review Focus

1. **Corpus corrompido no Windows:** com `autocrlf`, o Git trocaria bytes `0A` e o caso deixaria de reproduzir a falha em silêncio. `.gitattributes` marca o corpus como binário; conferido na Task 1.
2. **Alvo que não testa nada:** quase toda entrada recusada na validação daria um CI verde e vazio. A Task 5 mede quantas entradas do corpus chegam a um ajuste ou resultado com `VE_OK`.
3. **Reexecução com pasta vazia ou errada:** tem de falhar, não passar. Teste na Task 1.
4. **Falha sem nome no CI:** o log precisa dizer o arquivo de entrada e a propriedade. Teste na Task 1.
5. **Correção que muda resultado comum:** os mapas passam por toda estimativa. As Tasks 2 e 4 comparam os ajustes antes e depois, bit a bit.

---

### Task 1: infraestrutura, alvo das funções planas e correção do risco

**Files:**
- Create: `tests/fuzz/input.hpp`, `tests/fuzz/properties.hpp`, `tests/fuzz/replay.cpp`, `tests/fuzz/flat_fuzz.cpp`, `tests/fuzz/corpus/flat/`, `.gitattributes`, `tests/scripts/test_fuzz_replay.py`
- Modify: `CMakeLists.txt`, `CMakePresets.json`, `src/dist/cdf.cpp`, `CHANGELOG.md`
- Test: `tests/unit/capi/risk/risk_test.cpp`

**Interfaces — Produces:**
- `ve::fuzz::Input(const std::uint8_t* data, std::size_t size)`: `std::uint8_t byte()` (0 quando acabam), `int pick(int count)` em `[0, count)`, `double bounded()` em `[-8, 8)`, `double any()` (sorteia entre valores especiais, bits crus, `bounded` com escala `1e-20..1e20` e `bounded`).
- `properties.hpp`: `[[noreturn]] void fail(const char* format, ...)` (imprime `PROPERTY: ...` e aborta); `void check_status(const char* call, ve_status status)`, que falha em `VE_INTERNAL_ERROR`, em `VE_OUT_OF_MEMORY` e em erro sem mensagem; `constexpr double kUntouched = 7.25`; `bool untouched(std::span<const double>)`; `bool all_finite(std::span<const double>)`; `bool has_nan(std::span<const double>)`.
- CMake: `ve_add_fuzz_target(name library)` cria `volengine_fuzz_<name>` de `tests/fuzz/<name>_fuzz.cpp` e o teste `fuzz_replay_<name>`; alvo agregado `volengine_fuzz`.

- [ ] **Step 1: teste da reexecução (falha).** `tests/scripts/test_fuzz_replay.py`, unittest, compila `replay.cpp` com um alvo de brinquedo que aborta quando o primeiro byte é `X`:
  - `test_replays_every_file`: pasta com 3 arquivos → saída `replayed 3 inputs`, exit 0;
  - `test_failing_input_is_named`: um arquivo `X` → exit ≠ 0 e o nome do arquivo em stderr;
  - `test_empty_or_missing_folder_fails`: exit 2 nos dois casos.

  Run: `python3 -m unittest discover -s tests/scripts` — Expected: FAIL, `replay.cpp` não existe.
- [ ] **Step 2: `replay.cpp`.** `main(folder)` lê cada arquivo em modo binário, em ordem de nome, imprime o nome em stderr antes de executar. Repetir o comando: PASS.
- [ ] **Step 3: CMake e preset.** `VE_SANITIZE` ganha o valor `fuzzer`: `-fsanitize=fuzzer-no-link,address,undefined -fno-sanitize-recover=all`, erro de configuração se o compilador não for Clang. Nesse modo o alvo liga com `-fsanitize=fuzzer`; nos outros, com `replay.cpp` e registra `fuzz_replay_<name>`. Preset `clang-fuzz`, filho de `gcc-sanitize`, com `clang-19`/`clang++-19`. `.gitattributes`: `tests/fuzz/corpus/** binary`; conferir com `git check-attr text tests/fuzz/corpus/flat/x` → `text: unset`.
- [ ] **Step 4: `flat_fuzz.cpp`.** O primeiro byte escolhe o grupo; lotes de até 5 elementos. Propriedades:

  | Grupo | Além de `check_status` em toda chamada |
  |---|---|
  | preço e gregas | `VE_OK` → tudo finito e preço ≥ 0; erro → saída intacta |
  | vol implícita | `VE_IV_OK` → vol dentro do intervalo pedido e vega finita; outro motivo → os dois NaN; erro → saída intacta |
  | superfície | admitida → delta em `[0, 1]`; recusada → NaN; handle não nulo só com `VE_OK`; vol e resumos nunca infinitos; cobertura finita e ≥ 0 |
  | risco | `VE_OK` → VaR e ES finitos e ES ≥ VaR, folga de `1e-6` da escala no paramétrico e `1e-9` no empírico; erro → saída intacta |
  | painel e covariância | strides negativos e zero dentro do buffer; `VE_OK` → matriz finita, simétrica bit a bit, diagonal ≥ 0, shrinkage em `[0, 1]`; erro → saída intacta |

- [ ] **Step 5: ver o alvo achar o bug conhecido.**
  Run: `cmake --preset clang-fuzz && cmake --build --preset clang-fuzz --target volengine_fuzz && build/clang-fuzz/volengine_fuzz_flat -max_total_time=60 -max_len=512`
  Expected: para com `PROPERTY: ve_risk_parametric: status 5 ... numeric overflow`. Se não achar em 60 s, o gerador do risco está errado.
- [ ] **Step 6: teste com nome (falha).** `CapiRisk.LargestGedShapeIsFinite`: ged, `shape = DBL_MAX`, `mu = 0`, `sigma = 1`, confiança 0,01 e 0,99 → `VE_OK`, e VaR e ES iguais aos de `shape = 1e308` a `1e-12` relativo. Expected: FAIL com status 5.
- [ ] **Step 7: corrigir em `src/dist/cdf.cpp`.** O ramo em logaritmos logo abaixo de `gamma_q_inv` já é o certo para `power` grande; a política da chamada passa a não lançar em overflow. Se `gamma_q_inv` devolver um valor que não caia naquele ramo, escolher o ramo antes, pelo logaritmo do argumento. Expected: o teste passa e `risk_test`, `cdf_test` e o resto da suíte seguem verdes.
- [ ] **Step 8: corpus.** 60 s sem falha; depois `-set_cover_merge=1` e copiar os 64 maiores arquivos, mais o caso do Step 5 com o nome `ged-largest-shape`. Run: `ctest --preset gcc-release -R fuzz_replay` — Expected: PASS em menos de 5 s.
- [ ] **Step 9: `CHANGELOG` (`Fixed`) e commits:** `test(fuzz): replay harness and flat functions target`, `fix(risk): ged with the largest shape`.

---

### Task 2: alvo univariado, escala que some e infinito no header

**Files:**
- Create: `tests/fuzz/univariate_fuzz.cpp`, `tests/fuzz/corpus/univariate/`
- Modify: `src/fit/fit.cpp`, `include/volengine/volengine.h`, `CMakeLists.txt`, `CHANGELOG.md`
- Test: `tests/unit/fit/fit_test.cpp`, `tests/unit/capi/results/sim_test.cpp`

**Interfaces — Consumes:** `Input`, `properties.hpp`, `ve_add_fuzz_target` (Task 1).

- [ ] **Step 1: o alvo.** Um spec (15 modelos, 8 distribuições, ordens 0 a 3, ARMA até 2, ARCH-M, ARFIMA, variance targeting, até 3 valores fixos ou iniciais), painel com até 2 séries de T até 64, com strides e ranges, 0 a 2 regressores de média e de variância, 1 a 8 iterações, erros-padrão em 1 de cada 4. Depois: todos os acessores, critérios, diagnósticos, previsão com h até 6 e simulação de até 3 caminhos, com e sem checkpoints. Propriedades, além de `check_status`:
  - handle não nulo se e só se `VE_OK`, e nenhum handle parcial no erro do lote;
  - `VE_FIT_CONVERGED` ou `VE_FIT_MAX_ITER` → estimativas, loglik e sigma finitos, sigma > 0, tamanho igual ao do range;
  - previsão, simulação e acumulados com `VE_OK` → nenhum NaN; infinito é aceito;
  - NaN em erros-padrão, t, p e diagnósticos é aceito: o header documenta.
- [ ] **Step 2: ver o alvo achar o caso conhecido.** Run: `build/clang-fuzz/volengine_fuzz_univariate -max_total_time=60 -max_len=1024`. Expected: assert `standardization.scale > 0.0` em `parameter_map.cpp:729`.
- [ ] **Step 3: teste com nome (falha sob ASan).** `Fit.SeriesWhoseVarianceVanishesFails`: 60 valores não constantes de ordem `1e-160`, sGARCH → `FitStatus::Failed`, estimativas NaN. Em release ele já passa, porque os asserts estão desligados: o RED é no preset `gcc-asan`. Expected: FAIL por assert.
- [ ] **Step 4: corrigir em `src/fit/fit.cpp`.** Com parâmetro livre, `estimate` devolve `Failed` quando a escala não é positiva, antes de otimizar. Sem parâmetro livre a escala não é usada e nada muda. Expected: PASS nos dois presets.
- [ ] **Step 5: infinito documentado.** Teste `CapiSimCumulative.OverflowIsInfinite`: `ve_simulate_spec_with_cancel` com `mu = 1e308`, `omega = 0.05`, `alpha1 = 0.05`, `beta1 = 0.9` fixos e checkpoints `{1, 2}` → `VE_OK`, primeiro valor finito, segundo `+inf` (é o comportamento atual). No header, uma frase em `ve_forecast_create`, `ve_simulate_fit_with_cancel` e `ve_simulate_spec_with_cancel`: `A value that overflows double is infinite; none is NaN.` Mesma frase nos equivalentes DCC, depois que a Task 3 a confirmar.
- [ ] **Step 6: nada mudou no resto.** Ajustar 2.000 séries simuladas (todos os modelos e distribuições) com a biblioteca de `39505b8` e a nova: estimativas, loglik e sigma idênticos bit a bit.
- [ ] **Step 7: corpus** como na Task 1 (`vanishing-variance`), 60 s sem falha, `CHANGELOG`, commits `test(fuzz): univariate target`, `fix(fit): refuse a series whose variance underflows`, `docs(abi): forecasts and simulations may overflow to infinity`.

---

### Task 3: alvo DCC e cópulas

**Files:**
- Create: `tests/fuzz/dcc_fuzz.cpp`, `tests/fuzz/corpus/dcc/`
- Modify: `include/volengine/volengine.h`, `CMakeLists.txt`

**Interfaces — Consumes:** `Input`, `properties.hpp`, `ve_add_fuzz_target` (Task 1).

- [ ] **Step 1: o alvo.** 2 ou 3 séries, T de 100 a 116, geradas de uma semente lida dos bytes, com até 5 valores trocados por `Input::any` finito. Margens com 4 iterações ou totalmente fixas. Os 4 modelos, 3 distribuições, 3 cópulas, 3 métodos estáticos, ordens até 2, grupos válidos e inválidos, até 2 parâmetros fixos ou iniciais. Depois: acessores, erros-padrão pelas duas vias, previsão com h até 4, `ve_dcc_future` com e sem painel, simulação com e sem correlações e checkpoints. Propriedades, além de `check_status`:
  - handle não nulo se e só se `VE_OK`;
  - ajuste utilizável → estimativas e loglik finitos, `|R_ij| <= 1 + 1e-9`, diagonal de R a `1e-9` de 1, H sem NaN;
  - previsão e simulação com `VE_OK` → nenhum NaN.
- [ ] **Step 2: conferir que o alvo pega erro.** Plantar `r[0] = 2` no fim de `reported_loglik` (`src/dcc/likelihood.cpp:184`), quando `r` não é vazio, rodar 30 s, ver `PROPERTY`, reverter. Expected: `git diff --stat src` vazio depois.
- [ ] **Step 3: rodar 10 minutos** em segundo plano, com `-max_len=512`. O protótipo não achou nada em cerca de 7 mil execuções, então o que aparecer é novo: vale o ciclo da Task 5, Step 2.
- [ ] **Step 4: header DCC** com a frase da Task 2, corpus e commit `test(fuzz): DCC and copula target`.

---

### Task 4: alvo dos mapas e as duas correções

**Files:**
- Create: `tests/fuzz/maps_fuzz.cpp`, `tests/fuzz/corpus/maps/`
- Modify: `src/model/parameter_map.cpp` (e `src/model/weight_terms.hpp`, se a correção couber melhor lá), `CMakeLists.txt`, `CHANGELOG.md`
- Test: `tests/unit/model/parameter_map_test.cpp`

**Interfaces — Consumes:** `Input`, `ve::fuzz::fail`, `ve_add_fuzz_target` (Task 1), ligado a `volengine_core`. De `src/`: `model::{spec_problem, layout_of, to_natural, is_valid, to_unconstrained, loglik}` e os equivalentes de `dcc`.

- [ ] **Step 1: o alvo.** Univariado em 2 de cada 3 entradas, DCC nas outras (m = 3). `u` com `|u_i| <= 700`, com peso para as bordas (±18,42, ±37, ±700). Para todo spec aceito e válido em `u = 0`:
  - `is_valid(to_natural(u))` → `to_unconstrained` finito;
  - recusado → `loglik<double>` (24 observações fixas) ou `objective<double>` do DCC não finito.
- [ ] **Step 2: ver o alvo achar os dois casos.** 60 s, `-max_len=512`, `-fork=1 -ignore_crashes=1`. Expected: `PROPERTY` com iGARCH e, em mais tempo, com ALLGARCH. O do iGARCH precisa aparecer; o do ALLGARCH está no Step 3 de qualquer modo.
- [ ] **Step 3: testes com nome (falham).** Os dois sem média, `Standardization{0.01, 1.3}`:
  - `ParameterMap.IGarchWeightsNeverExceedOne`: ordem (2, 1), norm, `u = {3.144775390625, 508.2275390625, 512.060546875, 683.7158203125}` → `is_valid`, `theta[derived] >= 0`; e 200 mil pontos com `|u| <= 50`, os mesmos dois requisitos;
  - `ParameterMap.AlphaOfASubnormalMomentIsNaN`: ALLGARCH (2, 3), nig, `u = {-2.6357421875, -700, -274.90234375, 2.26123046875, -2.6982421875, -2.75, -194.580078125, 25, 700, 0, 0, 0, 0}` → `theta[alpha_begin()]` NaN e `loglik` não finito.
- [ ] **Step 4: corrigir.**
  - iGARCH: o peso derivado tem piso 0 no valor, com a derivada intacta nos `Dual`, e `is_valid` aceita soma até `1 + n * epsilon`, com n o número de pesos. O comentário do header interno passa a dizer isso.
  - ALLGARCH: a causa provável é o termo 0 voltar como 0 sem passar por `kappa`. Confirmar antes de mexer; o alpha passa a ser NaN sempre que `computable_moment` é NaN.
- [ ] **Step 5: nada mudou no resto.** O comparador da Task 2, Step 6, idêntico bit a bit, e os oráculos do Python verdes. Um ajuste que mude é relatado ao autor antes do commit.
- [ ] **Step 6: corpus** (`igarch-weights-above-one`, `allgarch-subnormal-moment`), 60 s sem falha, `CHANGELOG`, commits `test(fuzz): parameter map target`, `fix(model): ...` um por correção.

---

### Task 5: rodadas longas, CI e registro

**Files:**
- Modify: `.github/workflows/verification.yml`, `docs/guide/validation.md`, `CONTRIBUTING.md`, `CHANGELOG.md`

**Interfaces — Consumes:** os quatro alvos e corpora.

- [ ] **Step 1: 30 minutos por alvo**, os quatro ao mesmo tempo, em segundo plano, com `-fork=1 -ignore_crashes=1` para juntar todos os achados numa passada.
- [ ] **Step 2: cada achado novo segue o mesmo ciclo:** reproduzir em release e dizer o que o usuário recebe; decidir se é bug, promessa do header a corrigir ou propriedade errada; teste com nome que falha; correção; entrada no corpus; linha no `CHANGELOG`. Um achado que mude resultado comum, ou cuja correção não seja óbvia, vai ao autor antes.
- [ ] **Step 3: repetir o Step 1 sem `-ignore_crashes`** depois da última correção. Expected: os quatro terminam os 30 minutos com exit 0. É o critério de aceite do design.
- [ ] **Step 4: os alvos testam de fato.** Contar, no corpus versionado, quantas entradas chegam a um resultado `VE_OK` por família de chamada. Expected: pelo menos um quarto das entradas de cada alvo, e nenhuma família com zero. Registrar em `docs/performance/`, com as execuções/s e a máquina.
- [ ] **Step 5: CI.** Job `fuzz` em `verification.yml`, `clang-19` do apt: compila uma vez e roda os quatro alvos em paralelo, 60 s cada, a partir do corpus versionado. `schedule` semanal (`37 5 * * 0`) com checkout da `develop` e 1.800 s por alvo; limite do job de 90 minutos; `workflow_dispatch` ganha a entrada `fuzz_seconds`, padrão 60. Os quatro sempre terminam, e qualquer falha derruba o job. Em falha: `-minimize_crash=1` por até 60 s e upload do caso como artefato. O job `sanitizers` não roda no agendamento.
- [ ] **Step 6: provar que o job acusa.** Localmente, com o erro plantado da Task 3, os comandos do job saem com código ≠ 0 e deixam o caso reduzido. Reverter.
- [ ] **Step 7: registro.** Em `validation.md`, `Nothing is proved or fuzzed yet.` vira `Nothing is proved yet.`, e entram três linhas de nível *fuzzed*: propriedades da C ABI (tamanhos, tempo e alvos), mapas (`|u| <= 700`) e memória nos caminhos do fuzzing. `CONTRIBUTING.md` ganha a seção "Fuzzing (Linux)": rodar um alvo, reexecutar um caso, acrescentar ao corpus.
- [ ] **Step 8: suíte completa** em release, ASan e TSan, Python e wrapper C++; `check_style.py`; `abi_contract.py check`. Commits `ci: fuzz the C interface`, `docs: what is fuzzed`. Push só com OK do autor; depois dele, ver o workflow verde.
- [ ] **Step 9: fim de plano** (regra do `CLAUDE.md`): revisão de simplificação e auditoria de performance sobre o diff, relatadas ao autor antes de aplicar.

## Fora deste plano

- **ghyp lenta no risco:** `ve_risk_parametric` leva 63 ms com `skew = 0.99, shape = 0.05, ghlambda = 3`, contra cerca de 1 ms no uso comum, e até 0,58 s com `shape` perto de `1e-23`. O resultado está certo. Vai ao autor como item de performance.
- **Adiados do plano a** que nenhuma propriedade daqui enxerga, porque o valor é errado mas finito ou é uma recusa: vol implícita com teto acima de `1e154`, delta 0 em `ve_surface_admit` quando `F/K` some, call vencida cujo desconto some.
- **C# e Python:** os alvos chamam a C ABI direto; erro do binding não aparece aqui.
- **Corridas entre threads:** ficam com o TSan do plano a.
