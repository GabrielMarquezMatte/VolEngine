# Verificação C — provas pontuais e correção da cdf da ghyp Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Um conjunto pequeno de propriedades fica provado para qualquer entrada, com uma trava que falha quando o código provado muda; antes disso, a cdf da nig e da ghyp para de errar num pico estreito de skew forte.

**Architecture:** As provas são testes `pytest` em `tests/proof/`, sobre uma transcrição do C++ em Python: Z3 para a aritmética de 64 bits, SymPy para as derivadas. Cada prova declara as funções de origem, e o texto delas fica versionado: se mudar, o teste falha. Cada prova tem erros plantados que precisam ser detectados.

**Tech Stack:** Python 3.11+, `z3-solver`, `sympy`, `pytest`, `uv`; C++23 e GoogleTest só na Task 1; GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-12-22-volengine-verificacao-design.md` (aprovado em 2026-12-22), seções "Plano c: provas", "Registro" e "Critério de aceitação". A Task 1 não está no spec: veio do plano b.

**Antes deste:** planos a (`39505b8`) e b (`a27b1a0`), concluídos na `develop`. **Depois deste:** nada previsto.

## Para quem começa sem contexto

- Ler antes: `CLAUDE.md`, `STYLEGUIDE.md`, o spec, e a seção "Verification" de `docs/guide/validation.md`.
- Trabalhar na `develop`. Commits locais; **push só com OK explícito do autor**.
- Build: `cmake --preset gcc-release && cmake --build --preset gcc-release`, depois `ctest --preset gcc-release -j 8`. O GCC 14 basta (`-DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14`). A suíte tinha 5.302 testes em `a27b1a0`.
- Rodar as provas não exige compilar nada nem `VOLENGINE_LIB`:

```
uv run --project python --only-group proof pytest tests/proof -q
```

`--only-group` evita instalar o pacote `volengine`. Testado com Python 3.14, z3-solver 5.5.0.0, sympy 1.14.0 e pytest 9.2.0; há wheels para Windows, Linux e macOS.

## O que os protótipos já mostraram

Protótipos descartáveis, fora do repositório, em 2026-12-22, commit `a27b1a0`. **Toda prova deste plano já fechou uma vez**, menos o passo genérico da Task 4, Step 3, que só foi visto dentro do laço desenrolado. Todo erro plantado marcado com ✓ foi detectado. Se uma prova não fechar, a suspeita inicial é a transcrição, não o provador.

| Prova | Tempo | Resultado |
|---|---|---|
| Strides e intervalos do painel | 1,4 s | provados; a obrigação mais lenta, `row * stride_t`, 1,2 s |
| `check_extent` do wrapper C++ | 0,01 s | provada **só para `size <= 2^63`** |
| Gregas do Black-76, 5 gregas, call e put | 1,3 s | provadas, também com `tau = 0` |
| Derivadas de norm, std e ged, `e > 0` e `e < 0` | 0,1 s | provadas |
| Passo reverso de sGARCH, gjrGARCH e eGARCH, desenrolado, p = q = 2 | 1,3 s | provado |
| Passo reverso do ARMA, ordens 0 a 2, 5 observações | 0,2 s | provado |
| Regras da cadeia do iGARCH, do EWMA e da pré-amostra | cerca de 20 s | provadas; quase todo o tempo é a pré-amostra do eGARCH com 4 observações, então usar 3 |

**Achado:** sem a hipótese `size <= 2^63`, `check_extent` aceita um painel que sai do `span` (`size = 2^64 - 1`, `rows = 2`, `cols = 3`, `stride_rows = 3`, `stride_cols = 2^63 - 1`: a soma dá a volta). Nenhum `std::span<const double>` real passa de 2^60 elementos. Não é bug a corrigir: é uma hipótese a declarar.

## Global Constraints

- Sem mudança de ABI, de header público e de código de produção, fora a Task 1. Não reescrever produção para agradar ao provador.
- Se uma prova falhar porque **o código está errado**, parar essa prova, escrever o caso concreto como teste C++ que falha e relatar ao autor. Nunca enfraquecer a propriedade para fechar.
- `unknown` ou tempo esgotado é falha, nunca sucesso nem `skip`. Limite de 20 s por obrigação.
- As provas fecham em menos de 1 min no total.
- Toda prova diz no docstring a propriedade, as hipóteses e as funções do código.
- Provas 3 a 5 valem nos números reais: provam a fórmula, não o arredondamento. Nunca escrever "formally verified" sobre a biblioteca.
- Estilo (`python tests/style/check_style.py`): nunca `else`, até 60 linhas e 5 parâmetros por função, aninhamento até 3, até 8 módulos por pasta.
- Código, docs públicos e identificadores em inglês; este arquivo em português. Medições em `docs/`, nunca em comentário.
- Commits com prefixo (`fix`, `test`, `ci`, `docs`), sem `Co-Authored-By`.

## Review Focus

1. **Transcrição infiel:** a prova fecha sobre um modelo que não é o código. Comparar linha a linha cada transcrição com o C++; é o maior risco deste plano.
2. **Prova vazia:** hipóteses contraditórias provam qualquer coisa. Toda prova em Z3 também checa que as hipóteses são satisfatíveis.
3. **Trava incompleta:** muda uma função auxiliar ou constante que ninguém declarou, e a prova continua verde.
4. **Trava barulhenta:** muda só comentário ou formatação, e a prova falha.
5. **ghyp comum mudando:** a Task 1 mexe em resultado fora da região declarada.

---

### Task 1: a cdf da nig e da ghyp com pico estreito e skew forte

**O problema.** `ve_risk_parametric`, e tudo o que usa `cdf`, `quantile` e `QuantileTable` de nig e ghyp (margens de cópula inclusive), devolve `VE_OK` com valor errado quando `delta < 0.1` e o skew é forte. São duas causas, em `src/dist/cdf.cpp`:

1. `tail_edges` só afasta a troca para a integral de cauda quando `has_narrow_peak` (`delta < 1/1024`). Com `delta` maior e a posição do pico além de ±1, a integral de cauda passa por cima da borda da densidade.
2. `below_zero_mass` usa `below_zero_quadrature` fora desse caso, que erra a massa abaixo de zero de uma densidade estreita. Atinge também a nig.

Erro máximo contra referência independente, 13 lambdas × 7 skews × 9 shapes, VaR e ES a 95%:

| Região | cdf hoje | ES hoje | cdf corrigida | ES corrigido |
|---|---|---|---|---|
| `delta` 1/1024 a 0,03, posição além de ±1 | 1,2e-3 | 2,5e-2 | 5,6e-15 | 3,7e-10 |
| `delta` 0,03 a 0,1, posição dentro de ±1 | 3,4e-5 | 4,4e-4 | 1,4e-11 | 2,2e-8 |
| `delta` 0,03 a 0,1, posição além de ±1 | 3,2e-6 | 3,0e-5 | 7,7e-15 | 2,6e-14 |
| `delta` 0,1 a 0,3, posição além de ±1 | 2,1e-8 | 1,1e-7 | 1,7e-12 | 4,5e-11 |
| as outras seis | até 9,0e-11 | até 1,2e-7 | nenhuma piora | nenhuma piora |

O erro é maior do que o plano b relatou (1,3e-4): a grade de lá era mais grossa.

**Files:**
- Modify: `src/dist/cdf.cpp` (`tail_edges`, `below_zero_mass`), `CHANGELOG.md`, `docs/performance/fuzzing.md`
- Test: `tests/unit/dist/cdf_test.cpp`

- [ ] **Step 1: testes que falham.** Junto de `Cdf.EdgeBeyondTheTailSwitch`. Os valores esperados vêm da densidade integrada com 30 dígitos (mpmath), independente do nosso código:

```cpp
// The same edge where the density scale is just wide enough for equal pieces (delta = 0.0058 and 0.0020).
TEST(Cdf, EdgeBeyondTheTailSwitchOfAWiderPeak)
{
    const ve::dist::ShapeParameters<double> wide{.skew = 0.99, .shape = 0.1, .ghlambda = 1.5};
    EXPECT_NEAR(ve::dist::cdf(Dist::Ghyp, wide, -1.2), 0.004156461691727129, 1e-12);
    EXPECT_NEAR(ve::dist::cdf(Dist::Ghyp, wide, -1.05), 0.06566782448927323, 1e-12);
    const ve::dist::ShapeParameters<double> steep{.skew = 0.999, .shape = 0.1, .ghlambda = 1.2};
    EXPECT_NEAR(ve::dist::cdf(Dist::Ghyp, steep, -1.05), 0.0249337382122474, 1e-12);
    EXPECT_NEAR(ve::dist::cdf(Dist::Ghyp, steep, -1.0), 0.05755089990299472, 1e-12);
    // The location, -0.999, is within a delta of -1.
    const ve::dist::ShapeParameters<double> near{.skew = 0.995, .shape = 0.03, .ghlambda = 1.0};
    EXPECT_NEAR(ve::dist::cdf(Dist::Ghyp, near, -0.95), 0.04900472422648457, 1e-12);
    EXPECT_NEAR(ve::dist::cdf(Dist::Ghyp, near, -0.5), 0.3934200744780678, 1e-12);
}

TEST(Cdf, MassBelowZeroOfASkewedNig)
{
    const ve::dist::ShapeParameters<double> nig{.skew = 0.999, .shape = 0.5};
    EXPECT_NEAR(ve::dist::cdf(Dist::Nig, nig, -0.63), 0.05531075042312314, 1e-12);
    EXPECT_NEAR(ve::dist::cdf(Dist::Nig, nig, 0.0), 0.7135099042604655, 1e-12);
}
```

- [ ] **Step 2: ver falhar.** `build/gcc-release/volengine_tests --gtest_filter='Cdf.*'`. Expected: os dois testes novos falham e os 12 antigos passam. `wide` em -1.05 dá 0.0655781, `steep` em -1.05 dá 0.0259144, e a nig em 0 dá 0.7134764. O `steep` em -1.0 e os dois `near` já passam: protegem contra uma correção que só olhe `|location| > 1`, que piora o `near` para 5,9e-9.
- [ ] **Step 3: corrigir.** Testado no protótipo, com a suíte inteira verde (5.304 testes):
  - `tail_edges`: devolve ±1 só quando a densidade não é hiperbólica, ou quando `delta >= 0.1` e `|location| <= 1`; nos outros casos vale a fórmula atual, `min(-1, location - 1)` e `max(1, location + 1)`;
  - `below_zero_mass`: com `density_scale(integrand) < 0.1`, vale `tail_mass(integrand, lower, -1.0) + integrate_segment(integrand, lower, 0.0)`, com `lower = tail_edges(...).lower`. Isso já cobre o pico estreito e dispensa o ramo atual de `narrow_peak`.
- [ ] **Step 4: o resto não muda.** Programa descartável, fora do repositório, que carrega com `dlopen` a biblioteca de `a27b1a0` e a nova e compara bit a bit. `delta` e `location` saem de `dist::make_density`.
  - nig e ghyp com `delta >= 0.1` e `|location| <= 1`: VaR e ES idênticos (no protótipo, 434 casos, 0 diferentes);
  - `ve_risk_parametric` das outras distribuições, e ajustes univariados de todos os modelos: idênticos;
  - na região corrigida os resultados mudam (no protótipo, 216 de 322 casos, até 1,5e-3); onde a referência já era atingida, a mudança é só de arredondamento.

  Uma mudança fora da região é relatada ao autor antes do commit.
- [ ] **Step 5: custo.** `BM_DistQuantile/(nig|ghyp)` do preset `gcc-bench`, antes e depois na mesma sessão. Registrar em `docs/performance/fuzzing.md`, com a tabela de erro acima resumida.
- [ ] **Step 6: suíte, `CHANGELOG` e commit** `fix(dist): the cdf of a skewed nig or ghyp with a narrow peak`. No `CHANGELOG`, dizer que VaR e ES mudam nessa região e de quanto.

**Fora desta task:** `probability_below_zero` do gjrGARCH usa a mesma `below_zero_quadrature` (`src/dist/moments.hpp`), com os `TailMaps` da distribuição. Medir o erro na mesma grade e **só relatar**: corrigir mexe na verossimilhança e nas derivadas por AD.

---

### Task 2: infraestrutura e provas do painel

**Files:**
- Create: `tests/proof/prover.py`, `tests/proof/source_lock.py`, `tests/proof/sources.json`, `tests/proof/test_source_lock.py`, `tests/proof/test_panel.py`
- Modify: `python/pyproject.toml` (`proof = ["pytest", "sympy", "z3-solver"]` em `[dependency-groups]`), `python/uv.lock` (`uv lock --project python`)

**Interfaces — Produces:**

```python
# prover.py
def prove(hypotheses: list[z3.BoolRef], goal: z3.BoolRef) -> None
    # Fails unless the hypotheses are satisfiable and hypotheses + Not(goal) is unsat. 20 s; unknown is a failure.
def refute(hypotheses: list[z3.BoolRef], goal: z3.BoolRef) -> None
    # Fails unless Z3 finds a counterexample. Used on the planted errors.
def assert_zero(expression: sympy.Expr) -> None
    # Fails unless the expression simplifies to exactly 0.
def assert_nonzero(expression: sympy.Expr, point: dict[sympy.Symbol, float]) -> None
    # Fails unless |expression(point)| > 1e-6. Used on the planted errors.

# source_lock.py
def normalized(source: str, name: str) -> str
    # The text of the one function or constexpr constant called `name`, without comments and white space.
def check(proof: str, sources: dict[str, list[str]]) -> None
    # {path: [names]}. Fails with "proof <proof> describes code that changed: review it" and the names.
```

`python tests/proof/source_lock.py write` regrava `sources.json`, como `scripts/abi_contract.py write`. Cada módulo de prova declara `SOURCES` e tem um teste `test_sources_unchanged`; o `write` lê o `SOURCES` de cada módulo.

- [ ] **Step 1: testes da trava (falham).** Em `test_source_lock.py`, sobre textos curtos escritos no próprio teste:
  - mudar comentário, indentação ou quebra de linha: mesmo texto normalizado;
  - trocar um sinal, uma constante ou uma guarda: texto diferente;
  - `name` inexistente ou com duas definições: erro que diz o nome;
  - uma chamada ou uma declaração sem corpo não conta como definição;
  - acha uma função template, uma `inline`, um método `const` e uma `constexpr`;
  - texto mudado: `check` falha com o nome da prova na mensagem.
- [ ] **Step 2: implementar.** Tirar comentários, achar `name` seguido de lista de parâmetros e `{`, e casar as chaves. O protótipo achou exatamente uma definição para cada um dos 61 nomes das listas de `SOURCES` deste plano.
- [ ] **Step 3: provas do painel.** `SOURCES`: `src/capi/panel_api.cpp` (`kPtrMax`, `mul_overflows`, `add_overflows`, `magnitude`, `reach_of`, `check_strides`, `check_ranges`, `check_create`) e `src/core/panel.hpp` (`at`, `series_range`).

  A codificação que fecha é em **inteiros com as guardas explícitas**, não em vetores de 64 bits. Com `W = 2**64` e `M = 2**63 - 1`:

```python
def reach(stride, count, tag):
    """reach_of for count >= 1: (side conditions, accepted, reach), the product taken modulo 2^64."""
    quotient, wraps, value = z3.Ints(f"quotient_{tag} wraps_{tag} value_{tag}")
    span = z3.If(stride < 0, -stride, stride)
    division = z3.Implies(span != 0, z3.And(quotient * span <= W - 1, (quotient + 1) * span > W - 1))
    product = z3.And(value == span * (count - 1) - W * wraps, 0 <= value, value < W, wraps >= 0)
    overflows = z3.And(span != 0, count - 1 > quotient)
    return z3.And(division, product), z3.And(z3.Not(overflows), value <= M), value
```

  Provar em duas etapas, senão o `offset` não fecha rápido: primeiro que, aceito, `value == span * (count - 1)`; depois as propriedades abaixo, já com o alcance exato como hipótese. Hipóteses: `1 <= t, n < W`, `0 <= row < t`, `0 <= series < n`, strides em `[-2^63, 2^63)`.

| Teste | Propriedade |
|---|---|
| `test_reach_is_exact` | aceito ⇒ o produto não deu a volta |
| `test_casts_are_exact` | aceito ⇒ `row <= M` e `series <= M`, então os `static_cast<ptrdiff_t>` de `at` não mudam o valor |
| `test_offset_terms_fit` | aceito ⇒ `row * stride_t`, `series * stride_n` e a soma ficam em `[-M, M]` |
| `test_refuses_only_what_does_not_fit` | não vazio e sem stride zero, recusado ⇒ a soma dos alcances em módulo passa de `M` |
| `test_create_accepts_a_real_matrix` | `t * n <= M` ⇒ `check_create` aceita os strides `(n, 1)` |
| `test_ranges_stay_inside` | intervalo aceito ⇒ toda linha `starts <= x < starts + lengths` é `< t`; e só recusa quando a soma exata passa de `t` |

- [ ] **Step 4: erros plantados.** `refute` para cada um: sem a guarda de stride zero (os casts) ✓; sem `mul_overflows` ✓; sem o teste da soma dos alcances ✓; `check_ranges` sem `add_overflows` ✓.
- [ ] **Step 5: a trava de verdade.** Trocar `kPtrMax` ou um `>` em `reach_of` e rodar: `test_sources_unchanged` falha. Reverter. Mudar só um comentário: continua verde.
- [ ] **Step 6: o painel vazio.** `t == 0` ou `n == 0` não entra nas provas de alcance, porque não há elemento a ler. Dizer isso no docstring, e provar que um intervalo aceito com `t == 0` é vazio.
- [ ] **Step 7: estilo e commit** `test(proof): panel strides and ranges, and the source lock`.

---

### Task 3: extensão do painel no wrapper C++ e gregas

**Files:**
- Create: `tests/proof/test_greeks.py`
- Modify: `tests/proof/test_panel.py` (o wrapper é a mesma aritmética, e a pasta tem limite de 8 módulos)

**Interfaces — Consumes:** `prove`, `refute`, `assert_zero`, `assert_nonzero`, `check` (Task 2).

- [ ] **Step 1: `check_extent`.** `SOURCES`: `cpp/include/volengine/input.hpp` (`check_extent`, `create_strided`). Modelar as divisões inteiras pelo quociente, como na Task 2; `size - 1` vale `W - 1` quando `size == 0`; e a soma `(rows - 1) * row_span + (cols - 1) * col_span` módulo `W`.
  - `test_accepted_elements_are_inside_the_span`: `size <= 2^63` e aceito ⇒ `0 <= i * stride_rows + j * stride_cols < size` para todo `i < rows`, `j < cols`;
  - `test_the_size_hypothesis_is_needed`: `refute` da mesma propriedade com `size < 2^64` ✓. Fica como teste para que a hipótese não suma do registro;
  - erro plantado: sem os testes por termo ✓ (foi o bug real corrigido na 1.3.0).
- [ ] **Step 2: gregas.** `SOURCES`: `src/options/black76.cpp` (`normal_cdf`, `normal_pdf`, `d1_from`, `at`, `premium`, `greeks_at`, `discount`, `forward`, `vol_free_terms`, `evaluate`). Símbolos positivos, só `rate` real. `N(x) = erfc(-x / sqrt(2)) / 2`.

  O que cada campo afirma, para call e put, contra o preço `P`:

| Campo | Derivada |
|---|---|
| `delta` | `dP/dS` |
| `gamma` | `d²P/dS²` |
| `vega_unit`, `vega` | `dP/dvol`, e esse valor / 100 |
| `theta` | `-(dP/dt) dt - (dP/dtau) dtau` |
| `rho` | `dP/drate / 100` |

  Simplificação que fecha tudo, em `assert_zero`:

```python
expanded = sympy.powsimp(sympy.expand(expression.rewrite(sympy.erf)), force=True)
residual = sympy.simplify(sympy.expand_log(expanded, force=True))
```

- [ ] **Step 3: erros plantados nas gregas:** `delta` do put sem o `- 1` (somando 1) ✓; `theta` sem o termo de `rate` ✓; `gamma` sem `vol` ✓.
- [ ] **Step 4: hipóteses no docstring:** `t > 0`, `vol > 0`, `S > 0`, `K > 0`, `tau >= 0`; números reais. O caso `t <= 0` e o `spread` zero não são derivada de nada, e continuam só testados.
- [ ] **Step 5: estilo e commit** `test(proof): panel extent of the C++ wrapper and the option greeks`.

---

### Task 4: derivadas das densidades e passo reverso das recursões

**Files:**
- Create: `tests/proof/test_densities.py`, `tests/proof/test_recursions.py` (e `tests/proof/recursions.py` com as transcrições, se ficar grande: com ele a pasta chega a 8 módulos, o limite)

**Interfaces — Consumes:** `assert_zero`, `assert_nonzero`, `check` (Task 2).

- [ ] **Step 1: densidades.** `SOURCES`: `src/dist/symmetric.hpp` (`normal_term_adjoint`, `student_term_adjoint`, `ged_term_adjoint`, `term_adjoint`, `normal_log_density_at`, `student_log_density_at`, `ged_log_density_at`), `src/ad/dual.hpp` (`pow_slope`) e `src/simd/density_kernels.cpp` (`NormalTerm`, `StudentTerm`, `GedTerm`).

  Para norm, std e ged, as quatro parciais (`e`, `sigma2`, `scale`, `power`) do termo `log f(e / sigma) - log(sigma2) / 2`. `SOURCES` inclui o kernel SIMD para a trava, mas a prova é da forma escalar: o registro diz *formula proved, kernel tested against it*.

  Truque para `|e|`: escrever `e = sign * x`, com `x` positivo e `sign` em `(1, -1)`; a derivada em `e` é `sign * diff(term, x)`. Com um símbolo real e `Abs`, o SymPy não fecha. Fora da prova, no docstring: `e = 0` com ged de `power <= 1`, onde não há derivada e o código usa 0 por convenção. Para `power > 1`, provar que o limite é o que o código devolve.

  `pow_slope` tem dois ramos iguais nos reais (`p v / y` e `p y^(p-1)`): provar os dois.
- [ ] **Step 2: erros plantados:** sinal de `d/de` da ged em `e < 0` ✓; `w * u + 1/2` na std ✓; fator 1/4 trocado por 1/2 na ged ✓.
- [ ] **Step 3: um passo com defasagem genérica.** `SOURCES`: `src/garch/presample.hpp` (`intercept_at`, `lagged`, `lagged_square`), `src/garch/sgarch.hpp` (`sgarch_step`, `sgarch_variance`, `sgarch_variance_backward`), `src/garch/gjrgarch.hpp` (`gjr_shock`, `gjrgarch_step`, `gjrgarch_variance`, `gjr_shock_backward`, `gjrgarch_variance_backward`), `src/garch/egarch.hpp` (`egarch_step`, `egarch_variance`, `egarch_shock_backward`, `egarch_variance_backward`) e `src/mean/arma.hpp` (`arma_step_of`, `arma_recursion`, `arma_residuals`, `arma_residuals_backward`).

  Para cada modelo, a contribuição do termo de defasagem `i` ao estado `t` é `g` vezes a derivada desse termo, nos três casos: dentro da amostra, antes dela (`i > t`) e passo retido na pré-amostra (`t < held`). No gjrGARCH e no eGARCH, com `e > 0` e `e < 0`.
- [ ] **Step 4: o laço inteiro, desenrolado.** O passo genérico não vê erro de ordem do laço. Transcrever ida e volta como funções Python sobre listas de símbolos, definir `L = sum(A_t * sigma2_t)` com pesos `A_t` simbólicos e comparar o gradiente todo com `sympy.diff`:

| Modelo | Tamanho que fechou | Variações |
|---|---|---|
| sGARCH | 4 observações, p = q = 2 | `held` 0, 1 e 2 |
| gjrGARCH | 4 observações, p = q = 2 | idem, dois padrões de sinal |
| eGARCH | 3 observações, p = q = 2 | idem; adjunto em `h = log sigma2`, e o da pré-amostra em `log b` |
| ARMA | 5 observações, ordens 0 a 2 | `L = sum(A_t * e_t)`; `mu`, AR e MA |

  Aqui basta `expand`; `simplify` só quando sobra resíduo. `inverse_sigma` é `exp(-h / 2)`.
- [ ] **Step 5: regras da cadeia.** `SOURCES`: `src/model/likelihood/adjoint.cpp` (`chain_igarch_beta`, `chain_ewma_alpha`, `variance_backward`, `sgarch_backward`, `gjrgarch_backward`, `egarch_backward`, `mean_backward`) e `src/model/likelihood/parameters.hpp` (`igarch_beta`, `ewma_parameters`).
  - iGARCH: `beta_q = 1 - sum(alpha) - sum(beta_j, j < q)`, ordens (1,1), (2,1), (1,2) e (2,2); o `beta_q` guardado tem derivada 0;
  - EWMA: `omega = 0` e `alpha_1 = 1 - lambda`; `omega` e `alpha_1` guardados têm derivada 0;
  - pré-amostra em `VarInit::Sample`: `b = sum(e_t^2) / T` soma `2 e_t / T` vezes o adjunto de `b`; no eGARCH, `d/db = (d/dlog b) / b`.
- [ ] **Step 6: erros plantados nas recursões:** `gamma` da pré-amostra sem o 1/2 no gjrGARCH ✓; `ar_sum` sem o `- 1` no ARMA ✓; eGARCH sem o termo `-z / 2` em `h` ✓; laço de volta em ordem crescente ✓ (só o Step 4 pega).
- [ ] **Step 7: estilo e commit** `test(proof): density partials and the reverse pass of the recursions`.

---

### Task 5: CI, registro e fim de plano

**Files:**
- Modify: `.github/workflows/verification.yml`, `docs/guide/validation.md`, `CONTRIBUTING.md`, `CLAUDE.md` (o comando, em "Commands"), `ARCHITECTURE.md` (linha de `tests/proof` na tabela de testes), `CHANGELOG.md`

- [ ] **Step 1: job `proofs`** em `verification.yml`: `ubuntu-24.04`, `actions/checkout@v4`, `astral-sh/setup-uv@v6` e o comando do início deste plano com `--python 3.14`; limite de 10 minutos; não roda no agendamento semanal (`if: github.event_name != 'schedule'`, como o `sanitizers`).
- [ ] **Step 2: medir.** Expected: `tests/proof` inteiro em menos de 1 min, com a mais lenta anotada (`--durations=5`). Rodar cinco vezes: nenhuma prova pode oscilar entre provada e `unknown`.
- [ ] **Step 3: registro.** Em `validation.md`, tirar `Nothing is proved yet.` e pôr quatro linhas de nível *proved*:
  - strides e intervalos do painel: para todo `t`, `n` e stride de 64 bits; o deslocamento é aritmética de elementos, e os ponteiros continuam *assumed*;
  - extensão do painel no wrapper C++: `size <= 2^63`;
  - gregas: nos reais, `t > 0`, `vol > 0`;
  - derivadas das densidades e passo reverso: nos reais, fora de `e = 0`, laço inteiro só nos tamanhos da tabela da Task 4.

  O texto diz que as provas são sobre uma transcrição, com a trava. A linha "Hand-written gradients match automatic differentiation" continua *tested* e passa a citar o que ficou fora: DCC (`src/simd/cholesky_kernels.cpp`, `src/dcc/likelihood/gradient.cpp`) e o arredondamento. Z3 e SymPy entram na linha *assumed*.
- [ ] **Step 4: `CONTRIBUTING.md`**, seção "Proofs": rodar, o que fazer quando a trava acusa (reler o código, corrigir a transcrição, só então `source_lock.py write`), e como acrescentar uma prova com o seu erro plantado.
- [ ] **Step 5: tudo de novo:** suíte C++ em release, `fuzz_replay`, `check_style.py`, `abi_contract.py check`, Python e wrapper C++ (`cpp/scripts/ci_check.sh`). Por causa da Task 1, também ASan e 60 s do alvo `flat`.
- [ ] **Step 6: commits** `ci: run the proofs`, `docs: what is proved`. Push só com OK do autor; depois dele, ver o `Verification` verde, com o job novo.
- [ ] **Step 7: fim de plano** (`CLAUDE.md`): `ponytail:ponytail-review` sobre o diff (à mão se a skill não existir, dizendo isso) e auditoria de performance da Task 1, relatadas ao autor antes de aplicar.

## Critério de aceite

- Toda obrigação das tabelas provada, nenhuma `unknown`, menos de 1 min no total.
- Todo erro plantado detectado, e a trava acusa mudança de código e ignora comentário.
- Os testes da Task 1 verdes, a suíte inteira verde e nenhum resultado mudado fora da região declarada.
- `validation.md` diz, por propriedade, o que é provado e sob quais hipóteses.

## Fora deste plano

- Gradiente à mão da DCC e o arredondamento das fórmulas: continuam *tested*.
- Convergência do otimizador, quadraturas e Bessel: não-objetivo do spec.
- **Adiados do plano b, para o autor decidir:** persistência do gjrGARCH com ghyp de `shape` abaixo de 1e-11; cdf da nig e da ghyp NaN para `|z|` acima de 1e155; nenhum ajuste univariado do fuzzing converge (limite de 8 iterações); `ve_cancel_*`, `ve_fit_options_set_tolerance`, `ve_spec_validate` e `ve_nyblom_critical` sem alvo; `run_fuzzers.sh` só reduz entradas de crash; o CI perde as entradas se o job estourar o tempo; comentário desatualizado sobre `<format>` no `ci.yml`.
