# Opções europeias e superfície de vol — desenho

Data: 2026-12-01. Versão alvo: 1.4.0 (ABI 1, aditiva). Pedido de origem: `DataPanel/docs/bibliotecas/volengine-opcoes.md`
(item 8 de `volengine-propostas.md`).

## Intenção

O DataPanel calcula a superfície de vol em dois lugares que têm de dar o mesmo número: a API, em C#
(`src/DataPanel.Api/Services/Options`), e o batch noturno, em Python, que vai guardar a vol ATM de cada ativo-objeto e
pregão para o VaR da carteira com a variação histórica da vol. Com o apreçamento europeu, a vol implícita, a admissão
e o kernel no VolEngine, os dois lados chamam a mesma implementação pela C ABI.

Terceiro módulo fora do GARCH: pasta própria (`src/options/`), prefixos próprios (`ve_option_*`, `ve_surface_*`).

## Objetivos

- Black-76 com dois relógios, gregas, vol implícita com motivo de recusa, admissão e kernel IvyDB, todos vetorizados
  (um lote de opções por chamada), na C ABI e nos bindings C++, Python e C#.
- Bater com a implementação atual do DataPanel até `1e-12` em preço, gregas e vol bem condicionada (ver Testes).
- Servir a carga inicial (267 mil superfícies, ordem de 27 milhões de inversões) e o batch noturno (dezenas de milhares
  de opções) sem que o binding seja o gargalo.

## Não-objetivos

- A árvore de Leisen-Reimer da put americana: fica no DataPanel. A inversão americana dele continua lá e passa a
  partir da vol europeia da biblioteca.
- Calendário, curva de juros, leitura de cotações: o chamador entrega `S`, `K`, `t`, `τ`, `r`, `mid` e o spread prontos.
- O pré-filtro `MayAdmit` do DataPanel (as regras da admissão que não precisam de vol): continua no DataPanel como
  atalho; a decisão final é sempre a da admissão da biblioteca.
- Dividendos, taxa de carregamento separada, americanas, outras superfícies (SVI, SABR), interpolação da grade.
- SIMD e threads: laço escalar. Medir antes de otimizar; a carga inicial roda uma vez.

## Anti-objetivos

- Qualquer convenção brasileira como padrão: 252, 365,25, dias úteis. Os dois relógios (`t` da vol, `τ` do desconto)
  e os dois passos do theta (`Δt`, `Δτ`) são sempre do chamador.
- NaN como resposta de entrada inválida no preço e nas gregas. Nulo (NaN) só onde o resultado é legitimamente ausente:
  vol recusada, ponto da superfície sem cobertura.
- Uma struct com layout congelado na ABI: só arrays planos e handles opacos, como o resto da ABI.

## Abordagens

Granularidade da superfície (decidido pelo autor: **A**):

- **A. Três etapas vetorizadas** — vol implícita em lote; admissão em lote, que devolve máscara e delta; kernel de um
  pregão. A API C# já precisa da vol de cada linha da cadeia e reusa a primeira etapa; o batch compõe as três com
  numpy (3 chamadas por pregão: a vol implícita já devolve o vega que a admissão usa).
- B. Uma chamada de cotações brutas até a grade: batch mais simples, mas a API recalcularia a vol que já tem e a função
  acoplaria admissão e inversão. Descartada.

Forma da ABI (decidido pelo autor: **1**):

- **1. Arrays planos por coluna, handle de opções `ve_surface_options`, handle de resultado `ve_surface`** — o padrão
  de `ve_risk_*`, `ve_fit_options`/`ve_fit`, `ve_sim_options`. Colunas de numpy e `Span` do C# passam sem cópia.
  Custo: assinaturas longas, com `NOLINTNEXTLINE(readability-function-size)` como em `src/capi/risk/risk_api.cpp`.
- 2. Handle de entrada com setter por coluna (como `ve_panel`): aceita colunas novas sem quebrar a ABI, ao custo de
  mais chamadas e código nos três bindings por uma extensão que ninguém pediu. Descartada.
- 3. Array de structs POD: primeira struct de layout congelado na ABI e exigiria array estruturado no numpy.
  Descartada.

Theta (decidido pelo autor): `Δt` e `Δτ` dados pelo chamador, o que remove o `/252` fixo do pedido de origem.

## Definições

Por opção: lado (call, put), `S > 0`, `K > 0`, `t` (relógio da vol, anos), `τ ≥ 0` (relógio do desconto, anos), `r`
(taxa zero contínua até o vencimento, fração ao ano), todos finitos.

- `D = exp(−r τ)`, `F = S / D`, `d1 = [ln(F/K) + σ² t / 2] / (σ √t)`, `d2 = d1 − σ √t`. `N` e `n` são a cdf e a
  densidade normal padrão (`N(x) = erfc(−x/√2)/2`).
- **Preço**, `σ > 0` finita: call `D [F N(d1) − K N(d2)]`, put `D [K N(−d2) − F N(−d1)]`. Com `t ≤ 0`, o limite
  `D max(F − K, 0)` ou `D max(K − F, 0)`.
- **Gregas**, `S` como variável de estado, `t > 0` obrigatório (senão erro):
  - `delta`: `N(d1)` na call, `N(d1) − 1` na put; `gamma = n(d1) / (S σ √t)`.
  - `vega` por ponto percentual `S n(d1) √t / 100` e `vega_unit` por unidade de vol `S n(d1) √t` (calculada direto, não
    como 100 × vega).
  - `theta` por passo: `−(∂V/∂t) Δt − (∂V/∂τ) Δτ`, com `∂V/∂t = S n(d1) σ / (2 √t)` e `∂V/∂τ` igual a `r D K N(d2)` na
    call e `−r D K N(−d2)` na put. `Δt`, `Δτ` por opção (arrays), finitos e `≥ 0`: a calculadora do DataPanel com
    prazos em anos dá um `Δτ = (1/252)·(τ/t)` diferente por opção (`OptionCalculator.ClockOf`); na cadeia de um
    pregão o chamador repete o mesmo valor.
  - `rho` por ponto percentual: `K τ D N(d2) / 100` na call, `−K τ D N(−d2) / 100` na put.
- **Vol implícita** do prêmio `P` (finito), no intervalo `[lo, hi]` (padrão `[0,001; 5]`, `0 < lo < hi` finitos):
  - Piso `D max(F − K, 0)` na call e `D max(K − F, 0)` na put; teto `S` na call e `D K` na put.
  - Ordem dos motivos, como em `ImpliedVolatility.Solve`: `expired` com `t ≤ 0`; `below_intrinsic` com
    `P < piso − 1e-12`; `above_bound` com `P ≥ teto`; `no_convergence` com `P − piso < 1e-9 · max(S, D K)`, ou
    `preço(lo) − P ≥ −1e-12`, ou `preço(hi) − P < 0`, ou nem Newton nem Brent fecham.
  - Newton no `vega_unit` a partir de `σ₀ = clamp(√(2 |ln(F/K)| / t), lo, hi)`, estreitando `[lo, hi]` pelo sinal do
    gap a cada passo; para com `|passo| ≤ 1e-12` (devolve o novo ponto) ou gap exatamente 0; desiste com passo fora do
    intervalo estreitado, não finito, ou 50 iterações. Então Brent no intervalo estreitado sobre o gap relativo
    `(preço(σ) − P) / P`, precisão `1e-14`, até 200 iterações.
  - Constantes `1e-12`, `1e-9`, `1e-14`, 50 e 200 fixas (não são parâmetros).
  - Devolve também `vega_unit` na vol encontrada (NaN quando recusada): Newton já o calcula, e a admissão precisa de
    um vega por opção sem uma chamada de gregas, que recusaria o lote inteiro por causa das vols NaN.
- **Admissão** de uma opção num pregão. Entradas por opção: lado, `K`, `F`, `t`, dias corridos até o vencimento,
  `mid`, spread (venda − compra), vol e vega. Admitida se e só se, nesta ordem de leitura (o resultado não depende
  dela):
  - `mid ≥ min_premium` (padrão `0,01`) e `0 ≤ spread ≤ max_relative_spread · mid` (padrão `0,5`); spread não finito
    (oferta ausente) recusa;
  - `dias ≥ min_days` (padrão 7) e `t > 0`;
  - `K > 0`; vol finita em `[lo, hi]` (padrão `[0,001; 5]`); vega finito e `> 0`;
  - fora do dinheiro contra o forward: call com `K ≥ F`, put com `K < F`.
  - A coordenada da admitida é `N(d1)` no forward, na vol da própria opção e no `t` dado, para os dois lados.
  - `F` não finito ou `≤ 0` é erro da chamada; as demais entradas não finitas recusam a opção (não são erro): o filtro
    existe para descartar linhas ruins.
  - O vega pode vir em qualquer escala positiva (por ponto percentual, como a API tem, ou `vega_unit`, como a vol
    implícita devolve): a admissão só testa o sinal, e o kernel usa razões de somas ponderadas pelo vega.
- **Kernel** de um pregão (OptionMetrics IvyDB). Entradas por opção: dias corridos até o vencimento (`> 0`), delta da
  call em `[0, 1]`, vol finita `> 0`, vega finito `≥ 0`, e um identificador inteiro do vencimento (`int64`, só para
  contar vencimentos distintos). Fora disso, erro da chamada.
  - Peso no ponto `(T₀, Δ₀)`: `Φ = exp(−(ln T − ln T₀)² / (2 h_T)) · exp(−(Δ − Δ₀)² / (2 h_Δ))`; `h_T`, `h_Δ` são
    **variâncias**.
  - Vol do ponto `Σ vega Φ σ / Σ vega Φ`; cobertura `Σ Φ`; opções e vencimentos do ponto, os de `Φ ≥ 0,01`.
  - Ponto nulo (NaN) com cobertura `< min_coverage`, `Σ vega Φ ≤ 0` ou vol não finita. Lote vazio: tudo nulo, contagens
    zero.
  - Por prazo: `atm = σ(0,50)`, `rr25 = σ(0,25) − σ(0,75)`, `bf25 = (σ(0,25) + σ(0,75)) / 2 − atm`; nulos quando um
    ponto de que dependem é nulo ou não está na grade (comparação com tolerância `1e-9`, como `IndexOfDelta`).
  - Padrões: prazos `[30, 60, 91, 122, 152, 182, 273, 365]` dias; deltas de 0,10 a 0,90 de 0,05 em 0,05 (calculados
    como `k/20`, `k = 2..18`, como no DataPanel); `h_T = 0,1`; `h_Δ = 0,01`; `min_coverage = 0,5`.
  - O constante `0,01` de relevância é fixo.

## C ABI

Esboço; nomes finais com quem constrói, desde que a forma fique esta. Tamanhos `size_t n`; lado como `int32_t`.

```c
/* ---- European options (ve_option_*) ---- Since 1.4.0. */
#define VE_OPTION_CALL 0
#define VE_OPTION_PUT 1
/* Black-76 premiums of n options into out[n]. Any invalid input: VE_INVALID_ARGUMENT, ve_last_error names the first
   bad index, out unchanged. */
VE_API ve_status ve_option_price(size_t n, const int32_t* side, const double* spot, const double* strike,
                                 const double* t, const double* tau, const double* rate, const double* vol,
                                 double* out);
/* Greeks into out[VE_GREEK_COUNT * n], greek-major: out[g * n + i]. */
#define VE_GREEK_DELTA 0
#define VE_GREEK_GAMMA 1
#define VE_GREEK_VEGA 2       /* per percentage point */
#define VE_GREEK_VEGA_UNIT 3  /* per unit of vol */
#define VE_GREEK_THETA 4      /* per step dt, dtau */
#define VE_GREEK_RHO 5        /* per percentage point */
#define VE_GREEK_COUNT 6
VE_API ve_status ve_option_greeks(size_t n, const int32_t* side, const double* spot, const double* strike,
                                  const double* t, const double* tau, const double* rate, const double* vol,
                                  const double* dt, const double* dtau, double* out);
#define VE_IV_OK 0
#define VE_IV_EXPIRED 1
#define VE_IV_BELOW_INTRINSIC 2
#define VE_IV_ABOVE_BOUND 3
#define VE_IV_NO_CONVERGENCE 4
/* vol[i] and vega_unit[i] = NaN when reason[i] != VE_IV_OK. */
VE_API ve_status ve_option_implied_vol(size_t n, const int32_t* side, const double* spot, const double* strike,
                                       const double* t, const double* tau, const double* rate, const double* premium,
                                       double low, double high, double* vol, double* vega_unit, int32_t* reason);

/* ---- Surface (ve_surface_*) ---- Since 1.4.0. */
typedef struct ve_surface_options ve_surface_options;  /* defaults above */
VE_API ve_status ve_surface_options_new(ve_surface_options** out);
VE_API ve_status ve_surface_options_set_admission(ve_surface_options* o, double min_premium,
                                                  double max_relative_spread, double min_days);
VE_API ve_status ve_surface_options_set_vol_bracket(ve_surface_options* o, double low, double high);
VE_API ve_status ve_surface_options_set_grid(ve_surface_options* o, const double* tenor_days, size_t tenors,
                                             const double* deltas, size_t deltas_len);
VE_API ve_status ve_surface_options_set_kernel(ve_surface_options* o, double tenor_bandwidth,
                                               double delta_bandwidth, double min_coverage);
VE_API void ve_surface_options_free(ve_surface_options* o);
/* admitted[i] = 1/0; call_delta[i] = N(d1) when admitted, NaN otherwise. NULL options = defaults. */
VE_API ve_status ve_surface_admit(const ve_surface_options* o, size_t n, const int32_t* side, const double* strike,
                                  const double* forward, const double* t, const double* days, const double* mid,
                                  const double* spread, const double* vol, const double* vega,
                                  uint8_t* admitted, double* call_delta);
typedef struct ve_surface ve_surface;
VE_API ve_status ve_surface_fit(const ve_surface_options* o, size_t n, const double* days, const double* call_delta,
                                const double* vol, const double* vega, const int64_t* expiry, ve_surface** out);
/* Views valid until the surface is freed; grids tenors x deltas, row-major; null points NaN. */
VE_API ve_status ve_surface_vol(const ve_surface* s, const double** data, size_t* len);
VE_API ve_status ve_surface_coverage(const ve_surface* s, const double** data, size_t* len);
VE_API ve_status ve_surface_counts(const ve_surface* s, const int32_t** options, const int32_t** expiries,
                                   size_t* len);
VE_API ve_status ve_surface_summary(const ve_surface* s, const double** atm, const double** rr25,
                                    const double** bf25, size_t* len);
VE_API ve_status ve_surface_grid(const ve_surface* s, const double** tenor_days, size_t* tenors,
                                 const double** deltas, size_t* deltas_len);
VE_API void ve_surface_free(ve_surface* s);
```

- Ponteiro nulo de entrada ou saída com `n > 0`: `VE_INVALID_ARGUMENT`. `n = 0` é válido (nada escrito; kernel
  devolve superfície toda nula). Handle nulo onde é obrigatório: `VE_INVALID_HANDLE`.
- Setters validam: limites finitos, `min_premium ≥ 0`, `max_relative_spread ≥ 0`, `min_days ≥ 0`, `0 < low < high`,
  prazos finitos `> 0`, deltas em `[0, 1]`, grade não vazia, bandas finitas `> 0`, cobertura finita `≥ 0`. Recusa
  deixa o handle como estava.
- As funções não tomam `ve_context`: são puras e de uma thread, como `ve_risk_*`.
- Contrato: `volengine.abi` cresce com as funções e constantes (`scripts/abi_contract.py write`).

## Núcleo

- `src/options/`: Black-76 (termos, preço, gregas), inversão (Newton + Brent próprios; Boost.Math pode ser usado se
  reproduzir o Brent do MathNet dentro de `1e-12`), admissão, kernel. Funções puras sobre spans, sem alocação no
  laço de preço.
- `src/capi/options/`: validação e handles.

## Bindings

- C++ (`cpp/include/volengine/options.hpp`): `enum class OptionSide`, struct de spans das seis colunas comuns,
  `price`, `greeks` (devolve as 6 colunas), `implied_vol` (vol + motivo), `SurfaceOptions` (RAII), `admit`,
  `Surface` (RAII, `std::expected`).
- Python, subpacote `volengine.options`. O checador limita funções a 5 parâmetros, então as seis colunas comuns
  (lado, `S`, `K`, `t`, `τ`, `r`) vão num objeto (`Options`/`Market`, nome com quem constrói) e as da admissão num
  segundo: `price(options, vol)`, `greeks(options, vol, *, dt, dtau)` (seis arrays nomeados), `implied_vol(options,
  premium, *, low=0.001, high=5.0)` → `(vol, reason)`, `SurfaceOptions`, `admit(quotes, options=None)` →
  `(admitted, call_delta)`, `fit_surface(days, call_delta, vol, vega, expiry, options=None)` → `Surface` com arrays
  numpy. Lado aceita os inteiros `CALL`/`PUT`. Os motivos ficam expostos como constantes com os nomes do pedido
  (`expired`, `below_intrinsic`, `above_bound`, `no_convergence`).
- C#: classe estática `Options` (ou nome equivalente dentro das regras do binding) espelhando o Python, com
  `ReadOnlySpan<double>`/arrays e `SurfaceOptions`/`Surface` `IDisposable`. Pontos nulos como `double?` nas visões
  por ponto e NaN nos arrays brutos: quem constrói decide, documentando. `PublicAPI.Unshipped.txt` cresce.
- Vetorizado nos três: uma chamada nativa por lote, nunca uma por opção.

## Testes

- **Oráculo de paridade: a implementação atual do DataPanel.** Um programa C# descartável (fora do repo) chama
  `Black76`, `ImpliedVolatility.Solve(…, BlackScholes)`, `SurfaceKernel.Admit` e `SurfaceKernel.Fit` numa grade de
  casos (lados, moneyness, prazos de 1 dia a 3 anos, taxas negativas e altas, prêmios na borda de cada motivo) e grava
  `tests/reference/fixtures/datapanel_options.json`, com o commit do DataPanel e o gerador anotados em
  `tests/reference/README.md`. Os testes comparam preço, gregas e vol até `1e-12` (absoluto ou relativo, a escolher
  por grandeza), motivos e máscaras exatos.
- **Sem cópia do MathNet.** `N` vem de `std::erfc` e o Brent é próprio (ou Boost); não se porta o `Erfc` nem o `Brent`
  do MathNet bit a bit. Onde a vol é mal condicionada (vega pequeno diante do prêmio: muito dentro do dinheiro perto do
  corte de `1e-9`, prazos de poucos dias), um ulp no preço move a vol mais que `1e-12`: esses casos comparam o preço
  na vol devolvida (`|preço(σ̂) − P| ≤ 1e-12 · P`), não a vol. Casos a menos de uma margem dos limiares `1e-12` e
  `1e-9` dos motivos ficam fora da fixture. É o que o pedido de origem prevê: divergência no último dígito ajusta a
  tolerância no DataPanel, com o motivo escrito no teste.
- **Independentes** (não copiar peculiaridade do oráculo): preços publicados do Hull; gregas contra diferenças finitas;
  ida e volta preço → vol; paridade put-call no forward; os casos de `PricingTests.cs` e `SurfaceKernelTests.cs`
  portados como gtest.
- C ABI: cada recusa listada dá o status certo e não escreve na saída; `n = 0`; índice do primeiro erro na mensagem.
- Bindings: valores iguais à C ABI e à fixture.
- Benchmark (Google Benchmark e `tests/benchmarks/quick.py`): inversão por opção e um pregão típico (~100 opções)
  ponta a ponta pelo Python, para estimar a carga inicial.

## Documentação

- Os três guias ganham "Options and volatility surface", com o pipeline do batch (vol → admissão → kernel) em numpy.
- `docs/guide/validation.md` e `tests/reference/README.md`: o oráculo novo.
- `CHANGELOG.md`, `[Unreleased]`, Added; versão 1.4.0. Tag com o OK do autor.

## Decisões de quem escreveu o desenho (não do autor)

- `Δt`, `Δτ` por opção, não escalares (a calculadora do DataPanel tem passos por opção).
- Vol implícita devolve `vega_unit`, para o pipeline ficar em 3 chamadas.
- Paridade sem portar o MathNet; casos mal condicionados comparados pelo preço.
- `vega_unit` como saída própria das gregas, além do vega por ponto percentual.
- Admissão recusa (não erra) entradas não finitas, exceto `F`.
- Sem `ve_context`, sem SIMD, sem threads.

## Deixado para quem constrói

- Nomes finais das funções, tipos dos bindings e a divisão em arquivos dentro do limite de 8 módulos por pasta.
- A implementação do Brent (própria ou Boost), desde que bata com o oráculo.
- A forma exata da tolerância de paridade por grandeza (sempre ≤ `1e-12`).
- A divisão em planos (sugestão: núcleo + C ABI + C++; depois Python e C#).
