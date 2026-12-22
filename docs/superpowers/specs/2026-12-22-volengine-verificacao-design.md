# Verificação: sanitizers, fuzzing e provas pontuais — desenho

Data: 2026-12-22. Sem mudança de ABI (nenhuma função nova). Cobre a biblioteca inteira, não só o GARCH.

## Intenção

O autor quer duas coisas: achar mais bugs e poder afirmar, com evidência, o que na biblioteca está validado. Hoje a
correção numérica apoia-se nos oráculos (`docs/guide/validation.md`), e a segurança de memória e de threads apoia-se só
em testes comuns: o CI instrumenta apenas o wrapper C++, não o núcleo.

## Objetivos

- Toda a suíte do núcleo roda no CI sob ASan+UBSan, e sob TSan.
- A C ABI resiste a entradas arbitrárias que respeitem as pré-condições do cabeçalho.
- Um conjunto pequeno de propriedades fica **provado** para qualquer entrada, não testado em amostras.
- `docs/guide/validation.md` diz, por propriedade, se ela é provada, testada ou suposta, e sob quais hipóteses.

## Não-objetivos

- Provar convergência do L-BFGS, qualidade estatística, quadraturas ou Bessel: continuam com oráculos e testes.
- Limites formais de erro de arredondamento (Gappa e afins).
- Coq, Lean, anotações formais no código de produção.
- Fuzzing dos bindings Python e C# (bugs de tempo de vida e de conversão ali pedem outro desenho).

## Anti-objetivos

- Dizer que a biblioteca é "formalmente verificada". O texto público nomeia sempre a propriedade e a hipótese.
- Reescrever código de produção só para agradar a um provador.
- Uma prova que continua verde depois que o código que ela descreve mudou.
- Silenciar achado: nenhuma supressão de sanitizer sem o motivo escrito ao lado, e só para código de terceiros.

## O que foi medido antes de desenhar

Protótipos descartáveis, em 2026-12-22, commit `58eac67`, Linux x86-64 de 4 núcleos, g++ 14.2:

| Experimento | Resultado |
|---|---|
| Núcleo e suíte sob ASan+UBSan | 5276 testes passam, 20 pulados por eles mesmos, nenhum achado |
| Núcleo e suíte sob TSan | 5276 testes passam, 20 pulados por eles mesmos, nenhuma corrida |
| C ABI univariada com specs, séries e opções aleatórias, 35 s em 2 processos, sob ASan+UBSan | 3602 iterações, 1701 ajustes, nenhum achado |
| Preço e gregas de opções com entradas extremas aceitas | **achado**: NaN ou infinito com `VE_OK` (abaixo) |
| Aritmética de strides do painel em Z3, inteiros com as guardas de 2^64 | provada, menos de 2 s |
| A mesma propriedade no CBMC 5.95 | não lê o C++ do arquivo (`size_t{0}`); traduzida para C puro, passa de 55 s sem resposta |
| Gregas do Black-76 (5 gregas, call e put) em SymPy | provadas, 0,8 s |
| Derivadas de `TermAdjoint` (norm, std, ged; ramo `e > 0`) em SymPy | provadas, segundos |

O achado: `ve_option_price` e `ve_option_greeks` devolvem `VE_OK` com NaN ou infinito para entradas que o cabeçalho
declara válidas. As causas encontradas:

- `exp(-r tau)` ou o forward estoura ou zera (`r = -1000`, `tau = 50`);
- `vol * sqrt(t)` zera por underflow (`S = K`, `t = 1e-300`, `tau = 0`, `vol = 1e-300`);
- `vol^2 t` estoura (dá NaN, ou um valor finito e errado: `S = K = t = 1`, `vol = 1e200` dá call 0, e o limite é `S`);
- só nas gregas, um resultado sem representação em `double` (gamma com `S = 1e-300`).

São entradas extremas, longe do uso real, mas o desenho das opções tem como anti-objetivo devolver NaN no preço e nas
gregas. `ve_option_implied_vol` não tem o problema: 1,5 milhão de casos extremos, nenhum `VE_IV_OK` com vol ou vega ruim.

## Abordagens

Como provar (decidido pelo autor ao aceitar a ordem proposta; a escolha da ferramenta é minha, pelas medições):

- **A. Provas em Python sobre um modelo do código, com Z3 (inteiros) e SymPy (derivadas)** — rápidas, legíveis, rodam
  com `uv`. Custo: provam uma transcrição, então precisam de uma trava contra divergência (abaixo). **Escolhida.**
- B. Verificador de modelos sobre o próprio C++ (CBMC, ESBMC): sem transcrição, mas o CBMC não lê este código e não
  fecha a multiplicação de 64 bits. ESBMC não pôde ser baixado no ambiente do teste. Descartada.
- C. Só sanitizers e fuzzing: mais barato, mas não dá a garantia "para qualquer entrada". Descartada.

Como fazer fuzzing:

- **A. libFuzzer com clang no CI, e o mesmo alvo compilado sem libFuzzer para repetir o corpus no `ctest`** — a repetição
  funciona no MinGW do autor. **Escolhida.**
- B. AFL++: ganha pouco aqui e acrescenta uma ferramenta. C. Gerador aleatório próprio (o protótipo): sem guia por
  cobertura e sem redução automática do caso. Descartadas.

## Ordem

Três planos, cada um escrito depois dos resultados do anterior: **a** correção das opções e
sanitizers, **b** fuzzing, **c** provas. O registro em `validation.md` entra em cada plano, com o que ele acrescentou.

## Correção das opções (primeira tarefa do plano a)

Inclusão decidida pelo autor. A regra olha o **resultado**, não uma lista de entradas proibidas, porque as causas são
várias e uma lista deixaria buracos:

- Se o preço ou qualquer grega de uma opção não for finito, ou `vol^2 t` estourar, a chamada inteira falha com
  `VE_INVALID_ARGUMENT`, `ve_last_error` nomeia a primeira opção ruim e `out` fica intacto. É a regra que covariância e
  risco já seguem ("an input overflows").
- Exceção: com `t > 0` e `vol * sqrt(t)` igual a zero, o preço é o limite já documentado para `t <= 0`,
  `D max(±(F - K), 0)`. As gregas não têm limite finito no dinheiro e seguem a regra geral.
- `ve_surface_admit` tem a mesma divisão 0/0 e pode admitir uma cotação com delta NaN (bracket de vol muito baixo,
  `K = F`). Ali a cotação é recusada, sem falhar a chamada, como as outras linhas ruins.
- `ve_option_implied_vol` não muda. A checagem nova fica fora de `contract_error`, que as três funções compartilham,
  para uma linha extrema não derrubar uma coluna inteira de vols.
- Os resultados que continuam aceitos não mudam em nenhum bit. O custo em `ve_option_price` e `ve_option_greeks` é
  medido antes e depois na mesma sessão, pela C ABI (os benchmarks atuais chamam o núcleo direto e não veriam a mudança).
- Testes de regressão com um caso por causa, na C ABI. O comentário do cabeçalho passa a dizer a regra (assinaturas
  iguais), e o `CHANGELOG` registra em *Fixed* que entradas antes aceitas com lixo passam a ser recusadas.

## Plano a: sanitizers no núcleo

- Opção de CMake `VE_SANITIZE` (vazio, `address` ou `thread`; `address` inclui `undefined`), aplicada ao núcleo, à
  biblioteca e aos testes, com `-fno-sanitize-recover=all` e `_GLIBCXX_ASSERTIONS`. Presets `gcc-asan` e `gcc-tsan`.
- `assert` ligado nesses presets: o código o usa para pré-condições internas, e o build de release o remove.
- Jobs de verificação em workflow próprio, disparado em push na `develop` e em PR para `main`/`master`: o `ci.yml` de
  hoje só roda em `main`/`master`, e bugs seriam vistos só na hora do release.
- Dois jobs, em Linux, com a suíte dividida em shards. O job de TSan roda a suíte inteira, porque a
  batch, a DCC e a simulação usam o pool.
- Cada achado vira correção com teste de regressão próprio, em commit próprio.
- Os testes já existentes que comparam bits ou tempos e falhem só por causa da instrumentação são ajustados na
  tolerância de tempo, nunca pulados; se a causa for outra, é achado.

## Plano b: fuzzing

Alvos em `tests/fuzz/`, um arquivo por alvo, cada um lendo os bytes como uma sequência estruturada de chamadas:

1. **Univariado:** spec, painel com strides e intervalos, opções, ajuste, acessores, previsão, simulação.
2. **DCC e cópulas:** o mesmo para `ve_dcc_*`, incluindo futuros e erros-padrão.
3. **Funções planas:** opções, superfície, risco e covariância.
4. **Mapas de parâmetros** (interno, univariado e DCC): para todo vetor irrestrito finito, ou os parâmetros passam na
   checagem de validade e a volta ao espaço irrestrito é finita, ou a checagem os recusa e a verossimilhança também.
   Exigir validade sempre seria falso por construção (`2 + exp(u)` é 2 para `u < -37`), e o otimizador já trata o
   ponto inválido como passo recusado. É aqui que ficam os bugs de arredondamento da persistência, fora do alcance
   das provas.

Tamanhos pequenos (T até 64, até 3 séries, poucas iterações), para manter dezenas de execuções por segundo. Uma
thread, para o caso ser reprodutível.

O que conta como falha, além de crash e sanitizer:

- `VE_INTERNAL_ERROR` em qualquer chamada;
- saída alterada quando a chamada falha e o cabeçalho promete não alterar;
- `VE_OK` com NaN onde o cabeçalho não documenta NaN, e, em opções, risco e covariância, também com infinito. Em
  previsão e simulação o infinito por estouro é aceito, e o cabeçalho passa a dizer isso;
- ajuste `VE_FIT_CONVERGED` ou `VE_FIT_MAX_ITER` com estimativa, log-verossimilhança ou sigma não finitos.

Os alvos respeitam as pré-condições que a C ABI não tem como checar (ponteiros com o tamanho declarado, handles vivos).
Violá-las é erro do chamador, não achado.

- `tests/fuzz/corpus/<alvo>/`: corpus pequeno, versionado. Todo caso que falhou entra nele **e** vira teste no gtest
  com nome que diz o bug.
- `ctest` repete o corpus em todos os presets.
- CI: 60 s por alvo nos mesmos eventos dos sanitizers; semanal agendado de 30 min por alvo, com checkout da `develop`
  (o GitHub só agenda a partir da branch padrão), que publica o caso reduzido como artefato.

## Plano c: provas

Em `tests/proof/`, rodadas por `pytest` com um grupo de dependências próprio (`proof`: `z3-solver`, `sympy`) no
`python/pyproject.toml`, e um job no CI. Cada prova diz no docstring a propriedade, as hipóteses e a função do código.

1. **Painel** (`src/capi/panel_api.cpp`), para todo `t`, `n`, stride e índice de 64 bits: se a checagem aceita, nenhum
   termo do deslocamento nem a soma passa de `PTRDIFF_MAX`; num painel não vazio e sem stride zero, ela só recusa quando
   a soma dos alcances em módulo não cabe (é conservadora com strides de sinais opostos, e continua assim); intervalo
   aceito fica dentro das linhas.
2. **Extensão do painel no wrapper C++** (`check_extent`, `cpp/include/volengine/input.hpp`): se aceita, todo elemento
   está dentro do `span`. Foi onde houve um bug real, corrigido na 1.3.0.
3. **Gregas** do Black-76: cada fórmula é a derivada do preço, call e put.
4. **Derivadas das densidades:** `TermAdjoint` (norm, std, ged, nos dois ramos de `|e|`), em `src/dist/symmetric.hpp`.
   A produção usa a versão SIMD, que os testes comparam com essa: a trava cobre os dois arquivos, e a tabela pública
   diz "fórmula provada, kernel testado contra ela".
5. **Passo reverso das recursões** (sGARCH, gjrGARCH, eGARCH e ARMA) e as regras da cadeia do iGARCH e do EWMA: um
   passo com defasagem genérica, nos casos dentro da amostra, antes dela (`i > t`) e retido na pré-amostra. As ordens
   maiores são somas do mesmo termo.

Fica como *testado*, e assim entra na tabela, o gradiente à mão da DCC (`src/simd/cholesky_kernels.cpp`,
`src/dcc/likelihood/gradient.cpp`): é cálculo matricial, uma prova bem maior que as outras, e já é comparado com a AD.

As provas 3 a 5 valem nos números reais: provam a fórmula, não o arredondamento. O arredondamento segue coberto pelos
testes de AD contra diferenças finitas e pelos oráculos.

**Trava contra divergência.** Cada prova declara as funções de origem, e o teste guarda o texto delas (sem comentários e
espaços). Se o texto mudar, o teste falha com "a prova X descreve código que mudou: revise-a". Além disso, cada
prova é checada na direção contrária: uma versão com erro plantado (um sinal trocado, uma guarda removida) tem de falhar,
para que nenhuma prova passe por ser vazia.

Um provador que responde "não sei" ou estoura o tempo é falha, nunca sucesso.

## Registro

Seção nova "Verification" em `docs/guide/validation.md` (em inglês), uma tabela com propriedade, nível (*proved*,
*fuzzed*, *tested*, *assumed*), hipóteses e arquivo. *Assumed* lista o que não é checado: compilador, biblioteca padrão,
Boost.Math, Highway, os próprios provadores e os ponteiros do chamador. `CONTRIBUTING.md` ganha os comandos novos.

## Critério de aceitação

- Os presets novos passam na suíte inteira, sem supressão em código nosso.
- Os quatro alvos rodam 30 min cada sem achado aberto.
- As provas fecham em menos de 1 min no total, e cada erro plantado é detectado.
- Todo bug achado tem correção, teste de regressão e linha no `CHANGELOG`.

## Fica com quem constrói

Nomes de arquivos e funções, formato dos bytes de cada alvo, número de shards, versões de clang, z3 e sympy, texto das
mensagens, organização das pastas dentro do limite de 8 módulos.
