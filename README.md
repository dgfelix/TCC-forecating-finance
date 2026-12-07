# o-que-e-isso — Previsão de séries temporais em Forex

TCC / IC. Comparação de três famílias de modelo — **SARIMAX**, **BiLSTM** e
**Temporal Fusion Transformer** — sobre pares de câmbio em quatro timeframes,
sob a mesma régua de avaliação.

Pares: `EURUSD` `GBPUSD` `USDJPY` `USDCHF` `AUDUSD`.
O `SP500` entra como **indicador exógeno**, nunca como alvo.

Timeframes: `M30` `H1` `H4` `D1`.

---

## 1. Estrutura

```
o-que-e-isso/
├── credenciais.py              credenciais do MT5 e FRED (fora do versionamento)
│
├── Forecasting/                COLETA
│   ├── 0_Conexao.py            teste de conexão com o terminal
│   ├── 1_Buscando Simbolos.py  inventário de símbolos da corretora
│   ├── 2_TimeFrame_Data.py     coleta por DATA      (copy_rates_range)
│   ├── 2_TimeFrame_Lote.py     coleta por POSIÇÃO   (copy_rates_from_pos)
│   ├── 2_TimeFrame_Inventario.py  quanto histórico a corretora tem, sem baixar
│   └── 2_TimeFrame_Agregado.py    coleta um timeframe base e agrega para cima
│
├── ScriptsMacro/ · 1_Macro_Economic.py    macro via FRED (ainda desconectado)
│
├── Tratamento/                 PREPARO
│   ├── config.py               caminhos, perfis, FRACAO_TREINO
│   ├── 1_tratamento.py         conjunto completo, ~52 colunas (uso exploratório)
│   ├── 2_visualizacao.py       11 painéis PNG
│   ├── 02_dataset_base.py      conjunto enxuto — colunas escolhidas por você
│   ├── 03_dataset_tecnico.py   conjunto técnico — colunas adimensionais
│   └── 3_diagnostico.py        sazonalidade, resíduo, correlações  (A FAZER)
│
├── SARIMAX/
│   ├── 1_sarimax.py            V1, preservado
│   ├── 1_sarimax_v2.py         V2 — em uso
│   └── treinos/                catalogo.csv + uma pasta por treino
│
├── BiLSTM/
│   ├── 1_bilstm_torch.py       PyTorch
│   ├── 2_bilstm_keras.py       Keras/TensorFlow
│   └── treinos/
│
└── TFT/
    ├── 1_tft.py                pytorch-forecasting
    └── treinos/
```

Os dados ficam **fora** do repositório, em `Processo/Dados/`.

---

## 2. O fluxo

```
MT5  ──►  Dados/Moedas/{tf}/{PAR}_{tf}.csv          coleta por data
     ──►  Dados/Moedas_Lote/{tf}/...                coleta por posição
     ──►  Dados/Moedas_Agregado/{tf}/...            reamostrado

                      │
                      ▼  02_dataset_base.py / 03_dataset_tecnico.py

          Dados/{raiz}/{tf}/_02_base/{PAR}_{TF}_base.csv     + .json
          Dados/{raiz}/{tf}/_03_tecnico/{PAR}_{TF}_tecnico.csv + .json

                      │
                      ▼  1_sarimax_v2.py / 1_bilstm_torch.py / 2_bilstm_keras.py / 1_tft.py

          {Modelo}/treinos/catalogo.csv
          {Modelo}/treinos/{ID}_{PAR}_{TF}_{conjunto}_{variante}/
```

Os três diretórios de dados têm **a mesma estrutura interna**, então qualquer
um serve de entrada para o tratamento. Basta apontar `--raiz`.

---

## 3. Convenção de nomes

### Pastas e arquivos

| nível | padrão | exemplo |
|---|---|---|
| timeframe | `30min` `1h` `4h` `1d` | `Dados/Moedas/4h/` |
| coleta | `{PAR}_{pasta_tf}.csv` | `EURUSD_4h.csv` |
| tratado | `_{NN}_{nome}/{PAR}_{TF}_{conjunto}.csv` | `_03_tecnico/EURUSD_H4_tecnico.csv` |
| treino | `{ID}_{PAR}_{TF}_{conjunto}_{variante}/` | `0007_EURUSD_H4_03_diaria/` |

O timeframe no nome do arquivo tratado é sempre canônico (`M30` `H1` `H4` `D1`),
o da pasta segue a grafia da coleta (`30min` `1h` `4h` `1d`).

### Prefixo de coluna

| prefixo | significado |
|---|---|
| *(nenhum)* | controle de linha: `time` `janela` `symbol` `timeframe` |
| `M_` | veio do arquivo da corretora sem conta nenhuma |
| `C_` | o script calculou, mas o valor está em unidade interpretável |
| `T_` | normalizado — só decodifica com os parâmetros do JSON |

Sufixo `_minmax` ou `_zscore` identifica o método.

Número no fim do nome é a **janela em barras**, e muda com o timeframe porque é
ancorada em duração: `curta` = 1 dia de pregão, `longa` = 1 semana.

| timeframe | curta | longa |
|---|---|---|
| M30 | 48 | 240 |
| H1 | 24 | 120 |
| H4 | 6 | 30 |
| D1 | 5 | 22 |

O `14` do ATR e o `20` das Bandas são fixos — são convenção do indicador.

---

## 4. Os dois conjuntos

### `02_base` — 39 colunas (H4, M30 e H1) · 31 em D1

| grupo | colunas |
|---|---|
| controle | `janela` |
| calendário | `C_data_trat` · `C_hora_sin` · `C_hora_cos` |
| preço e indicadores | `M_alta` · `M_minima` · `M_fechamento` · `C_mm_curta` · `C_mm_longa` · `C_volatilidade` · `C_posicao_banda` |
| S&P500 | `M_sp_fechamento` · `C_sp_volatilidade` · `C_sp_disponivel` |
| sazonalidade | `C_sazonal_vol_hora` · `C_sazonal_vol_diasemana` · `C_sazonal_media_hora` |
| MinMax | `T_alta_minmax` · `T_minima_minmax` · `T_fechamento_minmax` · `T_mm_curta_minmax` · `T_mm_longa_minmax` · `T_volatilidade_minmax` · `T_sp_fechamento_minmax` · `T_sp_volatilidade_minmax` · as três sazonais |
| z-score | as mesmas em `_zscore` |

### `03_tecnico` — 59 colunas (H4, M30 e H1) · 51 em D1

| grupo | colunas |
|---|---|
| controle | `janela` · `symbol` · `timeframe` |
| preço e retorno | `M_close` · `C_log_return` · `C_amplitude` |
| calendário | `C_fracao_semana` · `C_hora_sin` · `C_hora_cos` · `C_diasemana_sin` · `C_diasemana_cos` · `C_pos_gap` |
| indicadores | `C_dist_sma_{curta}` · `C_dist_sma_{longa}` · `C_vol_realizada_{curta}` · `C_vol_realizada_{longa}` · `C_atr_pct_14` · `C_bb_pct_20` · `C_bb_largura_20` |
| S&P500 | `C_sp_log_return` · `C_sp_amplitude` · `C_sp_vol_realizada_{longa}` · `C_sp_dist_sma_{longa}` · `C_sp_disponivel` |
| sazonalidade | `C_sazonal_vol_hora` · `C_sazonal_vol_diasemana` · `C_sazonal_media_hora` |
| MinMax | as 9 de escala + as 4 do S&P500 + as 3 sazonais |
| z-score | as mesmas em `_zscore` |

**Em D1 somem** `C_hora_sin`, `C_hora_cos`, `C_sazonal_vol_hora`,
`C_sazonal_media_hora` e suas versões normalizadas: há uma barra por dia e a
hora é constante.

### Grupos opcionais

```
python Tratamento\03_dataset_tecnico.py --sem-sp500
python Tratamento\03_dataset_tecnico.py --sem-sp500 --sem-sazonal
```

| flags | colunas em H4 |
|---|---|
| nenhuma | 59 |
| `--sem-sp500` | 46 |
| ambas | 37 |

---

## 5. O corte treino / avaliação

A coluna `janela` é a **única** definição de corte do projeto, e os quatro
modelos leem a mesma. É o que torna "RMSE na janela 17" comparável entre eles.

| valor | significado |
|---|---|
| `0` | bloco de treino inicial — 70% das barras, empurrado até a virada de semana |
| `1..N` | semanas de avaliação, agrupadas por semana de calendário |

Tudo que é ajustado — escaladores, perfil sazonal, coeficientes — vem **só da
janela 0**. A avaliação nunca entra na estimativa.

---

## 6. Os três modelos

| | SARIMAX | BiLSTM | TFT |
|---|---|---|---|
| mínimo de features | 0 | 3 | 4, com ≥1 de calendário |
| máximo | **6, travado** | sem teto | sem teto |
| o que faz | soma ponderada de passado, erros e exógenas | combinações não-lineares de uma janela | idem, separando conhecido-no-futuro de observado |
| alvo típico | `C_log_return` · `C_amplitude` · `M_fechamento` | `T_log_return_zscore` | `T_log_return_zscore` |
| modelo salvo | `modelo.pkl` | `.pt` / `.keras` | `modelo.ckpt` |

O limite de 6 no SARIMAX é medido, não arbitrário: acima disso o erro padrão
dos coeficientes salta 6× e o AIC fica pior do que sem exógena nenhuma.

### Sazonalidade no SARIMAX

| timeframe | diária | semanal |
|---|---|---|
| M30 | s=48 | s=240 |
| H1 | s=24 | s=120 |
| H4 | s=6 | s=30 |
| D1 | — | s=5 |

Em D1 o ciclo diário não é observável e a opção nem aparece no menu.

---

## 7. Catálogo de treinos

Cada modelo tem `treinos/catalogo.csv` com **as mesmas 30 colunas**, para os
três poderem ser empilhados num DataFrame só.

Cada treino vira uma pasta:

| arquivo | conteúdo |
|---|---|
| `parametros.json` | tudo para reproduzir: colunas, ordem, hiperparâmetros, fingerprint |
| `metricas.json` | métricas + RMSE por janela |
| `ambiente.json` | máquina, versões das bibliotecas, GPU, duração |
| `resumo.txt` | leitura humana |
| `previsoes.csv` | opcional — o script pergunta |
| `modelo.*` | opcional — o script pergunta |

O **ID** é sequencial de 4 dígitos, obtido varrendo a pasta. Pastas
sincronizadas entre máquinas continuam a mesma sequência. Em paralelo sem
sincronizar, use `--maquina B` → `B0001`.

O **fingerprint** (SHA-1 dos parâmetros) detecta treino repetido e avisa antes
de refazer.

---

## 8. Métricas

| métrica | leitura |
|---|---|
| `razao_naive` | < 1 bate o random walk. É **a** métrica |
| `dm_p` | Diebold-Mariano. < 0,05 significa que a diferença é real |
| `mase` | < 1 melhor que a previsão ingênua; adimensional |
| `rmse` | só compara entre rodadas do **mesmo alvo** |
| `acuracia_direcional` | 0,50 é cara-ou-coroa |

**Nunca compare AIC entre rodadas com número de linhas diferente.** Ligar o
grupo `sp500` derruba ~15% das barras (o S&P500 tem buraco de 558 dias), e o
AIC deixa de ser comparável. As colunas `linhas_treino` e `linhas_avaliacao` do
catálogo existem para isso ficar visível.

---

## 9. O que já está medido

| achado | evidência |
|---|---|
| No nível do preço e no retorno, os quatro modelos **empatam** com o random walk | `razao_naive` ≈ 1,00 em todos |
| Na **volatilidade** (`C_amplitude`) o SARIMAX ganha | razão 0,73 em H4, 0,78 em D1, `p = 0,0` |
| Sazonalidade diária melhora muito o alvo de volatilidade | AIC −37.786 → −39.033 em H4 |
| Sazonalidade existe na **variância**, não na média | nenhuma hora com \|t\| > 2 na média; desvio varia 2,4× entre horas |
| Sazonalidade no **fechamento** não é mensurável | variância explicada pela hora: 0,000% |
| S&P500 defasado não prevê direção, mas prevê volatilidade | corr. retorno 0,010; corr. volatilidade 0,324 |
| Mais exógenas pioram o SARIMAX | 6 exógenas dão AIC pior que 0 exógenas |
| Preço diferenciado e defasado perde toda a informação | corr. 0,59 contemporânea → 0,000 defasada |

---

## 10. Custo de execução medido

CPU, EURUSD, alvo `C_amplitude`, uma moeda:

| timeframe | barras de avaliação | sem sazonal | com sazonal |
|---|---|---|---|
| D1 | 277 | segundos | segundos |
| H4 | 1.652 | ~45 s | ~57 s |
| H1 | 6.601 | **~5 min** | **~90 min** |

A ordem sazonal com `s=24` em H1 multiplica o custo do walk-forward por cerca
de 17×. Planeje: ou rode em segundo plano, ou comece sem sazonal em H1.

---

## 11. Cobertura dos dados

Coleta por data, 2021-01-01 → 2026-07-30:

| par | H4 | buraco maior |
|---|---|---|
| AUDUSD | 8.671 | 3 dias — **série completa** |
| USDCHF | 7.862 | 190 dias |
| SP500 | 6.245 | 558 dias |
| EURUSD | 5.557 | **733 dias** |
| GBPUSD | 5.557 | **733 dias** |
| USDJPY | 3.166 | começa só em 2024 |

A coleta por lote recupera parte: +41.725 barras em M30, +20.858 em H1. Mas o
buraco de 733 dias continua — é limite da corretora, não do download.

**Os modelos não enxergam o buraco.** A barra de 2022-12-30 e a de 2025-01-02
são consecutivas para todos eles. A coluna `C_pos_gap` é a única que avisa —
mantenha nas features nos pares que têm buraco.

---

## 12. Estado

| etapa | estado |
|---|---|
| coleta por data / lote / inventário / agregado | pronto |
| `02_dataset_base.py` · `03_dataset_tecnico.py` | pronto, com S&P500 e sazonalidade |
| `1_sarimax_v2.py` | pronto, catalogado |
| `1_bilstm_torch.py` · `2_bilstm_keras.py` | pronto, catalogado |
| `1_tft.py` | pronto, catalogado |
| `3_diagnostico.py` | **a fazer** |
| macro (FRED) ligado ao pipeline | **a fazer** — receita D do SARIMAX bloqueada |
