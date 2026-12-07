# Documentação — Pasta `Tratamento`

Separação do antigo notebook `tratamento_dados.py` em dois scripts com
responsabilidades distintas: um que **transforma** dados e outro que os
**mostra**.

| Arquivo | Papel | Entrada | Saída |
|---|---|---|---|
| `tratamento_dados.py` | Notebook original do Colab, mantido como referência histórica | link do Google Drive | gráficos em tela |
| `1_tratamento.py` | Adapta, limpa e calcula indicadores. Não plota nada. | CSV de candles (qualquer formato) | `*_tratado.csv` + `*_qualidade.json` |
| `2_visualizacao.py` | Desenha os painéis. Não calcula nada. | `*_tratado.csv` | 11 arquivos PNG |

---

## Por que dois scripts

No notebook, carga, limpeza, cálculo e gráfico estavam entrelaçados num único
`df` global. Três consequências práticas:

1. Para recalcular um indicador era preciso reexecutar os gráficos junto.
2. Nada era gravado — a cada sessão, tudo recomeçava do zero.
3. Não havia como rodar o mesmo tratamento em outro par ou outro timeframe sem
   duplicar o arquivo.

Com a separação, `1_tratamento.py` roda uma vez por arquivo e grava o resultado;
`2_visualizacao.py` lê esse resultado quantas vezes for preciso. O contrato entre
os dois é o próprio CSV tratado — se uma coluna não existe nele, o painel
correspondente é pulado com aviso, e a correção é feita no script de tratamento,
nunca no de visualização.

---

## Fluxo

```
   CSV do terminal MT5  ─┐
                         ├─►  1_tratamento.py  ─►  EURUSD_M5_tratado.csv  ─►  2_visualizacao.py  ─►  11 PNG
   CSV da API MT5       ─┘                        EURUSD_M5_qualidade.json
```

```bash
# 1) Tratar
python 1_tratamento.py --entrada "...\Dados\Moedas\5min\EURUSD_5min.csv" --saida dados_tratados

# 2) Visualizar
python 2_visualizacao.py --entrada "dados_tratados\EURUSD_M5_tratado.csv" --saida graficos

# Em lote, para uma pasta inteira
python 1_tratamento.py  --entrada "...\Dados\Moedas\5min" --lote --saida dados_tratados
python 2_visualizacao.py --entrada dados_tratados --lote --saida graficos
```

Dependências obrigatórias: `pandas`, `numpy`, `matplotlib`.
Opcionais (o painel é pulado se faltarem): `statsmodels`, `PyWavelets`, `scipy`, `pyarrow`.

---

## `1_tratamento.py`

### §1 Configuração
Constantes no topo: contrato de colunas, minutos por timeframe, janelas padrão
dos indicadores e faixas horárias das sessões de mercado. Tudo que se ajusta com
frequência está reunido aqui ou exposto na linha de comando.

### §2 Adaptadores de entrada
O projeto tem **duas origens de candles com esquemas incompatíveis**:

| | Terminal MT5 | API MetaTrader5 |
|---|---|---|
| Tempo | `<DATE>` + `<TIME>`, formato `AAAA.MM.DD` | `time`, datetime único |
| Preço | `<OPEN> <HIGH> <LOW> <CLOSE>` | `open high low close` |
| Volume | `<TICKVOL>`, `<VOL>` | `tick_volume`, `real_volume` |

`detectar_formato()` identifica a origem pelo conjunto de colunas e despacha
para `adaptar_terminal()` ou `adaptar_api()`. Ambos devolvem exatamente o mesmo
contrato:

```
time · symbol · timeframe · open · high · low · close · tick_volume · spread · real_volume
```

A partir daí nenhuma outra função precisa saber de onde o dado veio. Em
exportações D1 o terminal omite a coluna `TIME`; o adaptador trata esse caso.

`inferir_metadados()` deduz o símbolo do nome do arquivo e **confirma o
timeframe pela mediana do espaçamento entre barras** — o dado real, não a
promessa do nome do arquivo.

### §3 Validação e qualidade
Mede e reporta, sem corrigir nada — o relatório descreve o dado **como chegou**.
Gera um JSON com: contagem de linhas, período coberto, nulos por coluna,
timestamps duplicados, ordenação, candles incoerentes (`high` menor que o máximo
das quatro pontas, ou `low` maior que o mínimo), preços não positivos, e a
classificação dos gaps.

Os gaps são separados em duas categorias, seguindo a decisão já registrada no
notebook original:

- **≥ 24 h** — fim de semana ou feriado. Legítimos, não devem ser preenchidos.
- **entre um passo e 24 h** — barras realmente ausentes na coleta.

O relatório inclui a estimativa de barras faltando, o percentual de cobertura e
os dez maiores buracos intra-semana, para inspeção manual.

### §4 Limpeza
Remove duplicatas (mantendo a última ocorrência), ordena, descarta candles
impossíveis e, se `--fuso-origem` for informado, converte o horário para UTC.

> O MT5 devolve o horário do **servidor da corretora**, não UTC. Sem a conversão,
> qualquer cruzamento futuro com dado macroeconômico fica deslocado em algumas
> horas, e as sessões de mercado da §6 apontam para o horário errado. O script
> emite aviso quando o parâmetro não é informado.

Gaps **não** são preenchidos. Inventar barras de fim de semana colocaria dado
sintético dentro do conjunto de treino.

### §5 Indicadores de preço
Implementados em pandas puro, sem `pandas_ta`. O notebook original dependia dessa
biblioteca, que quebra com `numpy >= 2.0` (`cannot import name 'NaN' from 'numpy'`).
Como só eram necessários RSI, MACD, Bollinger e ATR, reimplementá-los remove a
dependência e deixa a fórmula explícita — o que também facilita a defesa.

| Grupo | Colunas |
|---|---|
| Retorno | `log_close` `log_return` `retorno_simples` `amplitude` `corpo` `preco_tipico` |
| Tendência | `sma_12` `sma_50` `ema_12` `ema_50` `dist_sma_12` `dist_sma_50` `cruzamento_12_50` |
| Volatilidade | `desvio_12` `desvio_50` `vol_realizada_12` `vol_realizada_50` `atr_14` `atr_pct_14` `bb_sup_20` `bb_inf_20` `bb_pct_20` `bb_largura_20` |
| Momento | `rsi_14` `macd` `macd_sinal` `macd_hist` |

Todos são **causais**: cada valor usa apenas informação até a própria barra.
Nenhum usa `center=True`. RSI e ATR usam suavização de Wilder (média exponencial
com `alfa = 1/período`), que é a definição original dos dois indicadores.

### §6 Features de calendário
Componentes de data/hora (`hora`, `minuto`, `dia_semana`, `dia`, `mes`,
`trimestre`), codificação cíclica em seno e cosseno (`hora_sin/cos`,
`diasemana_sin/cos`, `mes_sin/cos`), marcadores de fim de mês e de trimestre, e
as quatro sessões de mercado (`sessao_sydney`, `sessao_toquio`,
`sessao_londres`, `sessao_ny`) mais `sobreposicao_londres_ny` e
`sessoes_abertas`.

A codificação cíclica existe porque, sem ela, o modelo enxerga 23 h e 0 h como
pontos distantes quando são vizinhos.

Estas são as únicas features **conhecidas no futuro** — `time_varying_known_reals`
na linguagem do TFT. Sabe-se hoje que terça que vem às 14 h será terça às 14 h.

`marcar_descontinuidade()` acrescenta `barras_desde_anterior` e `pos_gap`:
indicadores de janela calculados logo após um fim de semana misturam sexta e
segunda, e essas colunas permitem descartar ou ponderar essas barras no treino.

### §7 Transformações com ajuste — deliberadamente fora do pipeline
`ajustar_escalonador()`, `aplicar_escalonador()` e `reverter_escalonador()`
existem mas **não são chamadas** por `processar()`.

Escalonamento e Box-Cox precisam estimar parâmetros a partir dos dados (mínimo,
máximo, média, desvio, lambda). No notebook original eles eram ajustados sobre a
série inteira — o que faz validação e teste influenciarem a transformação
aplicada ao treino. Isso é vazamento, e infla a métrica dos três modelos.

O lugar correto dessas funções é **depois** do corte treino/validação/teste:
ajustar no treino, aplicar nos demais. `reverter_escalonador()` é necessária
para reportar o erro na escala original (em pips).

### §8 Persistência
Grava `{SIMBOLO}_{TIMEFRAME}_tratado.csv` (separador tab, UTF-8, mesmo esquema
já usado no projeto) e `{SIMBOLO}_{TIMEFRAME}_qualidade.json`. Com `--parquet`,
grava também em Parquet — cerca de dez vezes menor e com os tipos preservados.

### §9 Orquestração
`processar()` executa o pipeline para um arquivo; `main()` trata um arquivo ou
uma pasta inteira com `--lote`, contabilizando sucessos e falhas sem interromper
o lote quando um arquivo quebra.

---

## `2_visualizacao.py`

Consome o CSV tratado e gera onze painéis PNG numerados em
`graficos/{SIMBOLO}_{TIMEFRAME}/`.

| Arquivo | Conteúdo |
|---|---|
| `01_preco` | Fechamento, médias móveis, banda de ±1 desvio |
| `02_volume` | Volume de ticks |
| `03_bollinger` | Preço dentro das bandas (recorte recente) |
| `04_retornos` | Série, histograma com normal teórica, QQ-plot |
| `05_volatilidade` | Volatilidade realizada e ATR relativo |
| `06_momento` | RSI e MACD empilhados (recorte recente) |
| `07_decomposicao_stl` | STL do fechamento diário |
| `08_wavelet` | Coeficientes `db1`, 5 níveis |
| `09_correlacao` | Matriz de Spearman entre retorno e indicadores |
| `10_sazonalidade` | Movimento médio por hora e por dia da semana |
| `11_cobertura` | Barras por dia — revela buracos de coleta |

### Decisões de desenho

**Preço e volume em figuras separadas.** Nunca em eixos gêmeos sobrepostos: com
duas escalas no mesmo par de eixos é possível sugerir qualquer correlação apenas
escolhendo os limites.

**Correlação sobre retornos, nunca sobre níveis.** `OPEN`, `HIGH`, `LOW` e
`CLOSE` da mesma barra correlacionam cerca de 0,99 por construção, e duas séries
não-estacionárias produzem coeficientes altos sem relação real. O painel usa
Spearman sobre retorno, volatilidade e indicadores. O valor numérico é impresso
em cada célula — a cor sozinha não carrega a informação.

**Decomposição sobre o fechamento diário, não sobre as barras M5.** STL e
`seasonal_decompose` contam **posições**, não relógio. Numa série M5 com buracos
de fim de semana, "288 barras atrás" vai escorregando de horário ao longo do
tempo, e a sazonalidade estimada sai borrada. No agregado diário o ciclo semanal
(período 5) é posicionalmente consistente. A sazonalidade intradiária aparece no
painel `10`, por perfil horário, que é imune a gaps por construção.

**Osciladores em recorte recente.** RSI de 14 e MACD de 12/26 desenhados sobre
meses de dados M5 viram uma faixa sólida de ruído. Os painéis `03` e `06` mostram
as últimas 600 barras por padrão (`--barras-recorte`).

**Redução para desenho.** Séries acima de 20 000 pontos (`--max-pontos`) são
subamostradas **apenas para o traçado**. Histograma, QQ-plot, correlação e
sazonalidade usam sempre a série completa, porque reduzir a amostra distorceria
justamente o que esses painéis medem.

**Paleta.** Quatro cores em ordem fixa, validadas para as três formas de
daltonismo. A ordem nunca é reciclada: a série 1 é sempre azul, a 2 sempre
laranja. Grade discreta atrás dos dados, molduras superior e direita removidas,
legenda presente sempre que há duas ou mais séries.

---

## Saída: 59 colunas

```
Identificação (3)   time · symbol · timeframe
OHLCV bruto (7)     open · high · low · close · tick_volume · spread · real_volume
Retorno (6)         log_close · log_return · retorno_simples · amplitude · corpo · preco_tipico
Tendência (7)       sma_12 · sma_50 · ema_12 · ema_50 · dist_sma_12 · dist_sma_50 · cruzamento_12_50
Volatilidade (10)   desvio_12 · desvio_50 · vol_realizada_12 · vol_realizada_50
                    atr_14 · atr_pct_14 · bb_sup_20 · bb_inf_20 · bb_pct_20 · bb_largura_20
Momento (4)         rsi_14 · macd · macd_sinal · macd_hist
Calendário (20)     hora · minuto · dia_semana · dia · mes · trimestre
                    hora_sin/cos · diasemana_sin/cos · mes_sin/cos
                    fim_de_mes · fim_de_trimestre
                    sessao_sydney · sessao_toquio · sessao_londres · sessao_ny
                    sobreposicao_londres_ny · sessoes_abertas
Qualidade (2)       barras_desde_anterior · pos_gap
```

As primeiras `max(mm_longa, bb, macd_lenta + macd_sinal)` barras têm indicadores
incompletos por aquecimento de janela — o valor exato fica registrado em
`aquecimento_barras`, no JSON de qualidade.

---

## Verificação feita

Com uma série sintética de 50 351 barras M5 gerada nos **dois formatos de
entrada**, contendo um timestamp duplicado e um buraco intra-semana de 50 barras:

- os dois adaptadores produziram saídas numericamente idênticas (diferença
  máxima 0,0 em todas as colunas);
- o timeframe foi inferido corretamente pelo espaçamento;
- a duplicata foi removida e os gaps classificados (34 de fim de semana, 1
  intra-semana com ~50 barras faltando, cobertura 99,90 %);
- os onze painéis foram gerados sem erro, em cerca de oito segundos.

---

## Pendências conhecidas

- **Fuso horário**: é preciso descobrir o fuso do servidor da GrandCapital e
  passá-lo em `--fuso-origem`. Sem isso as sessões de mercado estão deslocadas.
- **Dados macroeconômicos**: ainda não entram neste pipeline. O cruzamento
  com as sete séries macro é a etapa seguinte.
- **`corpo` e `log_return` são quase redundantes** quando a abertura de uma barra
  é igual ao fechamento da anterior. Vale conferir a correlação real entre as
  duas no painel `09` antes de manter as duas no conjunto de features.
