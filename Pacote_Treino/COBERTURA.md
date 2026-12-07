# Cobertura dos dados e estrutura das janelas

Medido em 2026-11-09 sobre `Dados/Moedas`, conjuntos `_02_base` e `_03_tecnico`,
timeframes D1 e H1. Os quatro arquivos de um mesmo par/timeframe tem exatamente
a mesma grade temporal, entao as contagens de janela valem para os dois conjuntos.

## 1. O que existe

| par | timeframe | barras | periodo |
|---|---|---|---|
| AUDUSD | D1 | 1.447 | 2021-01-04 -> 2026-07-30 |
| EURUSD | D1 | 928 | 2021-01-04 -> 2026-07-30 |
| GBPUSD | D1 | 928 | 2021-01-04 -> 2026-07-30 |
| USDCHF | D1 | 1.312 | 2021-01-04 -> 2026-07-30 |
| USDJPY | D1 | 529 | 2024-01-02 -> 2026-07-30 |
| AUDUSD | H1 | 34.643 | 2021-01-04 -> 2026-07-30 |
| EURUSD | H1 | 22.198 | 2021-01-04 -> 2026-07-30 |
| GBPUSD | H1 | 22.198 | 2021-01-04 -> 2026-07-30 |
| USDCHF | H1 | 31.423 | 2021-01-04 -> 2026-07-30 |
| USDJPY | H1 | 12.652 | 2024-01-02 -> 2026-07-30 |

Os pares nao tem hierarquia entre si. Cada um e analisado com os seus proprios
dados e o seu proprio corte de janela. Nao ha comparacao de um par contra outro
em nenhum ponto do trabalho: a comparacao e sempre modelo contra modelo dentro
do mesmo par.

## 2. Os buracos

A corretora (GrandCapital-Demo) nao entrega historico continuo. Os mesmos
buracos aparecem em `Moedas`, em `Moedas_Lote` e ate na serie de 1 minuto, o
que descarta erro de coleta.

| par | buraco | de | ate | cai em |
|---|---|---|---|---|
| EURUSD | 733 barras-dia | 2022-12-30 | 2025-01-02 | treino (janela 0) |
| GBPUSD | 733 barras-dia | 2022-12-30 | 2025-01-02 | treino (janela 0) |
| USDJPY | 197 dias | 2024-12-31 | 2025-07-17 | treino (janela 0) |
| USDCHF | 190 dias | 2024-12-31 | 2025-07-10 | **avaliacao (janela 24)** |
| AUDUSD | — | — | — | serie continua |

O caso do USDCHF e diferente dos outros tres e precisa ser dito no texto do
trabalho: o buraco dele nao cai no bloco de treino, cai dentro de uma janela de
avaliacao. A janela 24 do USDCHF nao e uma semana, e um intervalo de 190 dias
com 35 barras dentro. Ela existe no arquivo com o mesmo rotulo das outras 79.

## 3. Como o corte de janela ficou

`janela = 0` e o bloco inicial de treino (70% das barras, empurrado ate o fim da
semana). `janela = 1..N` sao as semanas de calendario seguintes, uma por janela.

| par | tf | barras | janela 0 | termina em | janelas de avaliacao | barras por janela |
|---|---|---|---|---|---|---|
| AUDUSD | D1 | 1.447 | 1.012 | 2024-11-22 | 88 | 4 a 5 |
| EURUSD | D1 | 928 | 651 | 2025-07-04 | 56 | 4 a 5 |
| GBPUSD | D1 | 928 | 651 | 2025-07-04 | 56 | 4 a 5 |
| USDCHF | D1 | 1.312 | 922 | 2024-07-19 | 80 | **2 a 5** |
| USDJPY | D1 | 529 | 372 | 2025-12-19 | 32 | 4 a 5 |
| AUDUSD | H1 | 34.643 | 24.264 | 2024-11-22 | 88 | 76 a 120 |
| EURUSD | H1 | 22.198 | 15.596 | 2025-07-04 | 56 | 76 a 120 |
| GBPUSD | H1 | 22.198 | 15.597 | 2025-07-04 | 56 | 76 a 120 |
| USDCHF | H1 | 31.423 | 22.106 | 2024-07-19 | 80 | **35 a 120** |
| USDJPY | H1 | 12.652 | 8.910 | 2025-12-19 | 32 | 76 a 120 |

Tres leituras que saem dessa tabela:

1. **O fim da janela 0 nao e a mesma data em par nenhum.** Vai de 2024-07-19
   (USDCHF) a 2025-12-19 (USDJPY). Isso e proposital: o corte e 70% das barras
   *daquele arquivo*, e cada par tem a sua propria disponibilidade. Fixar uma
   data unica para todos obrigaria a jogar dados fora do par que tem mais.

2. **O numero de janelas de avaliacao varia de 32 a 88.** Um resultado do
   USDJPY e medido sobre 32 semanas; um do AUDUSD, sobre 88. As metricas de cada
   par so se comparam com as do mesmo par.

3. **A emenda do EURUSD e do GBPUSD esta dentro da janela 0.** Para o SARIMAX,
   que trabalha com indice inteiro, 2022-12-30 e 2025-01-02 sao barras vizinhas.
   Para o BiLSTM e para o TFT, qualquer janela de `L` barras que atravesse a
   emenda e um exemplo de treino fabricado.

## 4. Decisao tomada

As series ficam inteiras, com a emenda. O trabalho documenta o buraco em vez de
esconder o problema recortando a serie. O que muda e que a emenda passa a ser
declarada: na secao de dados, na discussao dos resultados do EURUSD e do GBPUSD,
e na ressalva sobre a janela 24 do USDCHF.

Se depois for possivel preencher 2023 e 2024 por outra fonte, a serie completa
substitui a atual e este arquivo e refeito. As fontes candidatas estao na secao 5.

## 5. Fontes candidatas para fechar o buraco

Nenhuma foi testada ainda. Vao aqui para nao se perderem.

| fonte | cobertura | formato | observacao |
|---|---|---|---|
| HistData.com | M1 desde 2000, por mes | zip de CSV, gratis, sem cadastro | o mais simples de automatizar |
| Dukascopy | tick desde 2003 | pacote `dukascopy-python` no PyPI | o mais usado na literatura |
| Outra corretora MT5 demo | varia por corretora | o mesmo script de coleta atual | testar antes com `--desde 2021-01-01` |

A ressalva vale para as tres: **misturar fontes muda a cotacao**. Corretoras
diferentes tem spread, horario de sessao e cotacao de fechamento diferentes.
Emendar 2023-2024 de uma fonte no meio de 2021-2026 de outra cria uma
descontinuidade artificial que pode ser pior que o buraco. Se a troca for feita,
o caminho limpo e coletar **a serie inteira** da fonte nova, para os cinco pares,
e refazer o tratamento do zero.
