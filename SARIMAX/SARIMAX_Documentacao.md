# Documentação — `SARIMAX/1_sarimax.py`

Ajuste e avaliação de modelos SARIMAX sobre os dados produzidos por
`Tratamento/1_tratamento.py`, com o random walk como padrão de comparação.

```
Tratamento/1_tratamento.py  ──►  EURUSD_H4_tratado.csv  ──►  SARIMAX/1_sarimax.py  ──►  3 arquivos
```

---

## 1. O random walk — por que ele vem antes do modelo

A hipótese do passeio aleatório diz que o preço de amanhã é o de hoje mais um
choque imprevisível:

```
P[t+1] = P[t] + e[t+1],     com E[e] = 0
```

Duas consequências diretas:

- a melhor previsão possível do **preço** é o **último valor observado**;
- a melhor previsão possível da **variação** é **zero**.

Não há nada a estimar. É o modelo mais burro que existe — e em câmbio ele é
muito difícil de bater. **Meese e Rogoff (1983)** mostraram que modelos
estruturais de taxa de câmbio, com fundamentos macroeconômicos completos, não
superavam o passeio aleatório fora da amostra. O resultado se sustentou por
décadas e é o ponto de partida da literatura da área.

Para este trabalho isso significa uma coisa prática: **um RMSE isolado não diz
nada**. O número que informa é a razão.

```
razão = RMSE(modelo) / RMSE(random walk)

    < 1,0  o modelo bate o passeio aleatório
    = 1,0  empate — o modelo não acrescentou informação
    > 1,0  o modelo é pior que não modelar
```

### Implementação

Três variantes, todas em §9 do script:

| Baseline | Alvo em nível | Alvo em retorno |
|---|---|---|
| `random_walk` | `ŷ[t+h] = y[t]` | `ŷ = 0` |
| `rw_drift` | `ŷ[t+h] = y[t] + h·μ` | `ŷ = μ` |
| `media_movel` | média das últimas *n* | média das últimas *n* |

`μ` é a deriva média estimada **no treino**. A `media_movel` usa uma janela de
uma semana de barras.

Em código, o essencial são duas linhas:

```python
if natureza == "retorno":
    return pd.Series(0.0, index=y_teste.index)      # variação esperada é zero
return pd.concat([y_treino, y_teste]).shift(horizonte).reindex(y_teste.index)
```

O `.shift(horizonte)` é o que garante causalidade: a previsão para `t` usa o
valor de `t−h`, nunca o de `t`.

### A diferença é real ou é sorte?

Uma razão de 0,98 pode ser ruído amostral. O script roda o teste de
**Diebold-Mariano** (§12), que testa se a diferença de acurácia entre dois
modelos é estatisticamente significativa:

- H₀: os dois modelos têm a mesma acurácia preditiva
- estatística negativa favorece o modelo; `p < 0,05` indica diferença real
- a variância do diferencial de perda usa correção de Newey-West, porque o
  diferencial é autocorrelacionado

Sem esse teste, "0,98 contra 1,00" é uma opinião.

---

## 2. Estrutura do script

| Seção | Responsabilidade |
|---|---|
| §1 | Configuração e **blacklist de colunas** |
| §2 | Receitas A/B/C/D — alvo, `d`, exógenas |
| §3 | Carga e resolução de nomes de coluna |
| §4 | Features de calendário (Fourier + fração da semana) |
| §5 | Montagem de `y` e `X`, com **defasagem** |
| §6 | Divisão temporal com purga |
| §7 | Escalonamento ajustado só no treino |
| §8 | Diagnóstico ADF + KPSS |
| §9 | Baselines |
| §10 | Seleção de ordem por AIC |
| §11 | Ajuste e walk-forward |
| §12 | Métricas |
| §13 | Avaliação por RSI |
| §14 | Persistência |
| §15 | CLI |

### §1 — Por que o RSI está na blacklist

```python
COLUNAS_PROIBIDAS = {
    "rsi":         "base da métrica de avaliação — ver §13",
    "real_volume": "sempre zero em câmbio (mercado OTC)",
    "symbol":      "constante dentro de um modelo",
    "timeframe":   "constante dentro de um modelo",
}
```

O RSI é causal e seria legítimo como entrada. O problema é outro: ele é a base
da métrica. Se entrasse também como `X`, o modelo poderia aprender a reproduzir
o indicador em vez de prever o preço — e a métrica premiaria isso. Além disso,
na matriz de correlação do projeto o RSI aparece com **0,93** contra
`dist_sma_50` e **0,92** contra `bb_pct_20`: ele quase não acrescenta informação
e piora o condicionamento da verossimilhança.

A remoção é logada explicitamente a cada execução.

### §2 — As receitas

| Versão | Alvo | `d` | Natureza | Pergunta que responde |
|---|---|---|---|---|
| **A** | `close` | 1 | nível | O preço é previsível em nível? |
| **B** | `log_return` | 0 | retorno | O retorno tem estrutura explorável? |
| **C** | `amplitude` | 0 | nível | A volatilidade é previsível? |
| **D** | `log_return` | 0 | retorno | O diferencial de juros explica o câmbio? |

A receita é um dicionário. Trocar de versão não toca em uma linha de lógica.

> **Nota sobre a receita C.** O alvo é a **amplitude da barra**,
> `(high−low)/close`, e não um desvio-padrão móvel. Um desvio móvel de 50 barras
> compartilha 49 observações com o valor anterior: é quase uma série integrada, o
> random walk já é ótimo ali, e não sobra nada para o modelo explicar. A
> amplitude por barra não tem sobreposição, é ruidosa, e é um estimador de
> volatilidade da família Parkinson — é onde a previsão agrega de fato.

> **A receita D ainda não roda.** Depende de coletar BCE, BoE, SNB e RBA. O
> script detecta e encerra com mensagem clara.

### §3 — Resolução de nomes

A receita usa nomes **lógicos** (`sma_curta`, `vol_longa`), traduzidos em tempo de
execução para os nomes reais do arquivo. Com `sma_12` e `sma_50` presentes,
"curta" pega 12 e "longa" pega 50.

Serve para o script sobreviver à migração das janelas para `sma_dia`/`sma_semana`:
quando a coluna não é encontrada, ele avisa qual faltou em vez de quebrar com
`KeyError` no meio do ajuste.

### §4 — Sazonalidade por Fourier, não por ordem sazonal

Com `s = 24` em H1 ou `s = 48` em M30, a parte sazonal `(P,D,Q)ₛ` exigiria
estimar parâmetros no lag 48 — caro e de convergência ruim. A alternativa padrão
é usar **termos de Fourier como exógenas**:

```
sin(2πk·t/s),  cos(2πk·t/s)     para k = 1, 2, 3
```

- `k=1` capta um pico por ciclo
- `k=2` capta dois — em câmbio, as aberturas de Londres e de Nova York
- `k=3` refina a forma

Acrescenta-se `fracao_semana`, de 0 a 1: coluna única, contínua e periódica, cuja
descontinuidade cai na virada de sexta para domingo — quando o mercado está
fechado e não existe barra. A costura não custa nada.

**Em D1 o ciclo diário não é observável** (uma barra por dia) e só o semanal
entra. O script trata isso sozinho.

### §5 — A defasagem, que é o ponto mais importante

O SARIMAX usa `x[t]` para explicar `y[t]` e **não defasa nada por conta própria**.

Máxima, mínima, médias e indicadores de uma barra só existem **depois que ela
fecha**. Usá-los contemporaneamente produz um ajuste excelente e uma previsão
impossível — para prever o fechamento de `t` você precisaria da máxima de `t`.

Por isso:

| Bloco | Tratamento |
|---|---|
| Exógenas derivadas de preço | `.shift(horizonte)` |
| Exógenas de calendário | contemporâneas — são conhecidas no futuro |

É o erro que mais aparece em trabalhos de previsão financeira, e é silencioso:
o modelo não reclama, só reporta um resultado bom demais.

### §6 — Divisão temporal com purga

```
|---------- treino 70% ----------|  gap  |-- validação 15% --|  gap  |-- teste 15% --|
```

Nunca embaralhado: a ordem temporal é a informação. O **gap** de `horizonte`
barras entre blocos existe porque a última observação do treino e a primeira do
teste compartilham janelas de indicador — sem o vão, parte do teste já foi vista.

### §7 — Escalonamento só no treino

Média e desvio de cada exógena são estimados **apenas no bloco de treino** e
aplicados aos três. Ajustar na série inteira faria validação e teste
influenciarem a transformação aplicada ao treino.

### §8 — ADF e KPSS juntos

Os dois têm hipóteses nulas **opostas**, e é a combinação que informa:

| ADF | KPSS | Veredito |
|---|---|---|
| rejeita | não rejeita | estacionária |
| não rejeita | rejeita | não estacionária — diferenciar |
| ambos iguais | — | inconclusivo |

Se o alvo sai não estacionário com `d=0`, o script avisa.

### §11 — Walk-forward

```python
resultado = modelo.fit()                      # ajusta UMA vez, no treino
for i in range(len(teste)):
    previsao = resultado.forecast(steps=h, exog=X_futuro)
    resultado = resultado.append(y_real[i], exog=X[i], refit=False)
```

A cada passo o modelo prevê, e **só então** recebe a observação real. Reproduz a
situação de uso: em `t` só se conhece o passado.

`refit=False` mantém os coeficientes e apenas avança o estado do filtro de
Kalman. Reestimar a cada barra seria mais fiel, mas multiplicaria o tempo pelo
número de pontos de teste; com coeficientes estáveis a diferença é pequena.

> **Índice inteiro.** A série só tem dias úteis, o espaçamento é irregular, e o
> statsmodels recusa `forecast`/`append` com *"No supported index is available"*.
> O script converte para `RangeIndex` antes de ajustar e restaura as datas na
> saída. Tratar a **barra** como unidade de tempo é a convenção usual nesse caso
> — basta declará-la na metodologia.

### §12 — Métricas

| Métrica | O que diz |
|---|---|
| `rmse` | erro quadrático médio, na unidade do alvo |
| `mae` | erro absoluto médio |
| `mase` | MAE escalado pelo erro da previsão ingênua; 1,0 = empate com o ingênuo |
| `vies` | erro médio com sinal — detecta previsão sistematicamente alta ou baixa |
| `acuracia_direcional` | % de acerto do sinal |
| `razao_rmse` | **RMSE do modelo ÷ RMSE do random walk** |
| `dm_estatistica` / `dm_pvalor` | Diebold-Mariano |

MAPE **não** é calculado: com o retorno passando perto de zero, ele explode. O
MASE cumpre o mesmo papel sem o problema.

A acurácia direcional é reportada como `—` quando não se aplica: alvo que nunca
troca de sinal (amplitude, volatilidade) daria 100% sem significar nada, e um
baseline que prevê zero não faz chamada de direção nenhuma.

### §13 — Avaliação por RSI

O RSI é calculado **duas vezes** — sobre a trajetória real e sobre a prevista — e
as duas são comparadas.

Para alvo em retorno, o preço previsto é reconstruído assim:

```python
preco_previsto[t] = preco_real[t-1] * exp(retorno_previsto[t])
```

**Passo a passo, não acumulado.** Cada ponto parte do preço **real** anterior, não
do previsto. Acumular faria o erro compor e mediria deriva de trajetória, não
acurácia de previsão.

Saídas: `rsi_mae`, `rsi_rmse`, `rsi_correlacao` e `acerto_zona` — a concordância
na classificação sobrevenda (<30) / neutro / sobrecompra (>70).

---

## 3. Passo a passo

### Entrada

O script consome **apenas** o `*_tratado.csv` de `1_tratamento.py`. Não lê CSV
bruto do MT5.

```bash
# 1) tratar
cd Tratamento
python 1_tratamento.py --entrada "...\Dados\Moedas\4h\EURUSD_4h.csv" --saida dados_tratados

# 2) modelar
cd ..\SARIMAX
python 1_sarimax.py --entrada "..\Tratamento\dados_tratados\EURUSD_H4_tratado.csv" --versao B
```

### Parâmetros

| Flag | Padrão | Para quê |
|---|---|---|
| `--entrada` | obrigatório | arquivo `*_tratado.csv` |
| `--saida` | `resultados` | pasta de saída |
| `--versao` | `B` | receita: `A`, `B`, `C` ou `D` |
| `--horizonte` | `1` | barras à frente previstas a cada passo |
| `--fourier` | `2` | harmônicos do ciclo diário |
| `--auto` | desligado | busca `(p,q)` por AIC — **leva minutos** |
| `--ordem` | `1,0,1` | ordem fixa `p,d,q`; o `d` da receita prevalece |

### Saída

```
resultados/
├─ EURUSD_H4_B_resumo.txt       ← leia este primeiro
├─ EURUSD_H4_B_metricas.json    ← tudo, para a tabela da dissertação
└─ EURUSD_H4_B_previsoes.csv    ← série ponto a ponto, para gráfico
```

O `previsoes.csv` tem cinco colunas: `real`, `sarimax`, `random_walk`,
`rw_drift`, `media_movel` — já alinhadas, prontas para plotar.

---

## 4. Exemplo comentado

Execução sobre série **sintética** de H4 (7.602 barras, 2021–2025), gerada com
agrupamento de volatilidade. Os números abaixo servem para mostrar **como ler**
a saída, não como resultado do projeto.

```
  modelo                    RMSE           MAE     MASE   direção
  sarimax             0.00077593    0.00060452    0.783     0.494
  random_walk         0.00077333    0.00060073    0.778         —
  rw_drift            0.00077369    0.00060130    0.778     0.494
  media_movel         0.00078545    0.00060857    0.788     0.502

  Razão RMSE (sarimax / random walk) = 1.0034  ->  NÃO bate o random walk
  Diebold-Mariano: estat=0.9796 p=0.3273 -> diferença NÃO significativa
```

**Como ler.** A razão de 1,0034 diz que o SARIMAX ficou 0,3% pior. O
Diebold-Mariano com `p = 0,33` diz que essa diferença **não é estatisticamente
distinguível de zero**: o modelo empatou com o passeio aleatório. A acurácia
direcional de 49,4% é cara ou coroa.

**Isso não é um defeito do script.** É o resultado que a hipótese de eficiência
de mercado prevê para retorno de câmbio líquido. O `—` na linha do random walk
indica que ele prevê zero e portanto não faz chamada de direção.

Nas três receitas, sobre os mesmos dados:

| Versão | Alvo | Razão RMSE | DM `p` | Leitura |
|---|---|---|---|---|
| **A** | `close` | 1,0000 | 0,98 | com `d=1`, o SARIMAX **é** o random walk |
| **B** | `log_return` | 1,0034 | 0,33 | empate — retorno é quase ruído branco |
| **C** | `amplitude` | **0,7364** | **0,0000** | **bate por 26%, com significância** |

É esse contraste que vira discussão: **o nível do preço não é previsível, mas o
risco é.** Um trabalho que só reporta A e B termina em resultado negativo; com C,
termina com um achado.

A versão A merece atenção: a razão exatamente 1,0000 não é coincidência. Um
ARIMA(0,1,0) *é* a definição formal do passeio aleatório — o diagnóstico confirma
(ADF `p = 0,83`, KPSS `p = 0,01`, veredito *não estacionária*).

---

## 5. Como avaliar o que o modelo entrega

Na ordem.

**1. O diagnóstico está coerente com a receita?**
Alvo não estacionário com `d = 0` invalida o resto. O script avisa, mas não
impede.

**2. Quantas exógenas sobraram?**
O log lista as removidas e o motivo. Se o calendário for o único bloco restante,
o modelo está testando só sazonalidade.

**3. A razão RMSE.** O único número que importa de verdade.

**4. O p-valor do Diebold-Mariano.** Razão abaixo de 1 sem significância
estatística é empate, não vitória.

**5. O viés.** Viés muito diferente de zero indica previsão sistematicamente
alta ou baixa — geralmente erro de especificação, não de dado.

**6. A acurácia direcional**, quando se aplica. Acima de 50% consistentemente é
o que tem valor prático; 52% com 1.100 observações de teste já é relevante.

**7. O RSI.** `acerto_zona` alto com razão RMSE acima de 1 significa que o modelo
acompanha o regime do indicador sem prever o preço. São coisas diferentes e é
bom separá-las no texto.

### Armadilhas

| Sintoma | Causa provável |
|---|---|
| Razão RMSE muito abaixo de 1 em alvo de retorno | exógena não defasada entrou no `X` |
| Acurácia direcional acima de 60% | idem — desconfie |
| `n = 1` nas métricas | walk-forward interrompido; procure o aviso no log |
| Todas as exógenas removidas | nomes de coluna mudaram em `1_tratamento.py` |
| `--auto` sem terminar | normal: 8 ajustes completos, alguns minutos |

---

## 6. Limitações conhecidas

- **Heteroscedasticidade.** O SARIMAX assume variância de erro constante;
  retorno cambial não tem. O tratamento correto é um termo GARCH no erro
  (pacote `arch`). A receita C contorna o problema modelando a volatilidade em
  vez de ignorá-la.
- **`refit=False`.** Os coeficientes são estimados uma vez. Em regime
  instável, reestimar periodicamente seria mais fiel.
- **Horizonte maior que 1.** Suportado, mas as exógenas de preço continuam
  defasadas em `h`; confirme que todas são conhecidas no futuro antes de usar.
- **Receita D.** Bloqueada até a coleta de BCE, BoE, SNB e RBA.
- **Um par por execução.** SARIMAX é univariado por definição.

---

## 7. Correção aplicada em `Tratamento/1_tratamento.py`

Durante os testes, `bb_pct_20` saía **100% NaN**. Causa: em `main()`, a chamada
de `processar()` passava `args.parquet` na posição de `desvios`. Com
`desvios = False = 0`, as Bandas de Bollinger colapsavam
(`sup = inf = média`), a largura virava zero e o `%B` virava divisão por zero.

Corrigido com **argumentos nomeados** na chamada, que impede a recorrência. O
`1_sarimax.py` também ganhou defesa em §5: coluna 100% NaN é removida com aviso,
em vez de zerar o dataset inteiro no corte.
