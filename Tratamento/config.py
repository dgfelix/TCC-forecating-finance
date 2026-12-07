# -*- coding: utf-8 -*-
"""
config.py

ÚNICO arquivo que você precisa editar para escolher o que será gerado.

Depois de ajustar as quatro primeiras seções, rode:

    python 1_tratamento.py

sem nenhum argumento. Tudo que está aqui pode ser sobrescrito pela linha de
comando quando for conveniente (ver `python 1_tratamento.py --help`).
"""

from pathlib import Path


# ==========================================================================================
# 1. ONDE ESTÃO OS DADOS
# ==========================================================================================
# Pasta raiz que contém uma subpasta por timeframe:
#
#   Dados\Moedas\
#   ├─ 30min\   EURUSD_30min.csv  GBPUSD_30min.csv  ...
#   ├─ 1h\      ...
#   ├─ 4h\      ...
#   └─ 1d\      ...

RAIZ_MOEDAS = Path(r"C:\Users\Administrator\Desktop\UTF\TCC e IC\Processo\Dados\Moedas")

# ------------------------------------------------------------------------------------------
# PADRÃO DE NOMENCLATURA
# ------------------------------------------------------------------------------------------
# Os arquivos de origem (os "master") NUNCA são tocados nem sobrescritos. Cada
# script grava numa subpasta própria dentro da pasta do timeframe:
#
#   Dados\Moedas\4h\
#   ├─ EURUSD_4h.csv              <- MASTER, somente leitura
#   ├─ GBPUSD_4h.csv
#   ├─ SP500_4h.csv
#   │
#   ├─ _01_tratado\               <- 1_tratamento.py
#   │   ├─ EURUSD_H4_completo.csv
#   │   └─ EURUSD_H4_completo.json
#   ├─ _02_base\                  <- 02_dataset_base.py
#   │   ├─ EURUSD_H4_base.csv
#   │   └─ EURUSD_H4_base.json
#   └─ _03_tecnico\               <- 03_dataset_tecnico.py
#       ├─ EURUSD_H4_tecnico.csv
#       └─ EURUSD_H4_tecnico.json
#
# Regras:
#
#   pasta     _{NN}_{nome}   underscore na frente marca "gerado", agrupa na
#                            listagem e nunca colide com nome de símbolo;
#                            NN é o script que gerou.
#
#   arquivo   {SIMBOLO}_{TIMEFRAME}_{CONJUNTO}.{csv|json}
#
#             SIMBOLO     EURUSD, GBPUSD, ...  — maiúsculo, sem separador interno
#             TIMEFRAME   M30, H1, H4, D1      — código canônico, NUNCA o nome
#                                                da pasta ("4h"), para o arquivo
#                                                ser inequívoco fora dela
#             CONJUNTO    completo, padrao, minimo, grafico  (script 1)
#                         base                               (script 02)
#                         tecnico                            (script 03)
#
#   O .json tem o MESMO radical do .csv — é o par de metadados dele.

SUBPASTA_SAIDA = "_01_tratado"
SUBPASTA_SAIDA_02 = "_02_base"
SUBPASTA_SAIDA_03 = "_03_tecnico"

# Símbolos que NÃO são alvo de previsão. O S&P500 é indicador exógeno:
# entra depois como coluna, não como série a prever.
EXCLUIR_SIMBOLOS = ["SP500"]


# ==========================================================================================
# 2. O QUE GERAR
# ==========================================================================================

# Timeframes a processar. Lista vazia = todos os encontrados na raiz.
# Aceita tanto o código canônico ("H4") quanto o nome da pasta ("4h").
TIMEFRAMES = ["M30", "H1", "H4", "D1"]

# Pares a processar. Lista vazia = todos os arquivos encontrados em cada pasta.
PARES = []

# Perfil de colunas. Ver seção 4.
PERFIL = "padrao"

# Fuso do servidor da corretora, para converter para UTC.
# None mantém o horário como veio — e aí as sessões de mercado ficam deslocadas.
FUSO_ORIGEM = None

# Gravar também em Parquet (exige pyarrow). ~10x menor que o CSV.
PARQUET = False

# Fracao do inicio da serie usada como bloco de treino inicial nos scripts 02 e 03.
# O restante e dividido em janelas semanais de avaliacao (coluna `janela`).
FRACAO_TREINO = 0.70


# ==========================================================================================
# 3. JANELAS DOS INDICADORES
# ==========================================================================================
# As médias móveis e a volatilidade são ancoradas em DURAÇÃO, não em contagem fixa
# de barras. Assim "média de uma semana" significa a mesma coisa em M30 e em H4, e
# os resultados ficam comparáveis entre timeframes.
#
# Câmbio negocia 24h x 5 dias:
#
#   timeframe | barras/dia | barras/semana | barras/mês (22 pregões)
#   ----------|------------|---------------|------------------------
#   M30       |     48     |      240      |        1056
#   H1        |     24     |      120      |         528
#   H4        |      6     |       30      |         132
#   D1        |      1     |        5      |          22
#
# Em D1 "um dia" é uma barra só, então a escada sobe um degrau: a janela curta
# passa a ser a semana e a longa, o mês.

BARRAS_POR_DIA = {"M1": 1440, "M5": 288, "M15": 96, "M30": 48, "H1": 24, "H4": 6, "D1": 1}
BARRAS_POR_SEMANA = {"M1": 7200, "M5": 1440, "M15": 480, "M30": 240, "H1": 120, "H4": 30, "D1": 5}
BARRAS_POR_MES = {"M1": 31680, "M5": 6336, "M15": 2112, "M30": 1056, "H1": 528, "H4": 132, "D1": 22}

# ATR, Bandas de Bollinger e RSI mantêm as janelas clássicas da literatura
# (Wilder 1978, Bollinger) para permitir comparação com trabalhos existentes.
# A versão ancorada em duração já está coberta por `vol_realizada_*`.
JANELA_ATR = 14
JANELA_BB = 20
JANELA_RSI = 14
DESVIOS_BB = 2.0


def janelas_do_timeframe(timeframe: str) -> tuple[int, int]:
    """Devolve (janela_curta, janela_longa) em barras, para o timeframe dado."""
    if timeframe == "D1":
        return BARRAS_POR_SEMANA["D1"], BARRAS_POR_MES["D1"]      # 5 e 22
    curta = BARRAS_POR_DIA.get(timeframe)
    longa = BARRAS_POR_SEMANA.get(timeframe)
    if curta is None or longa is None:
        return 12, 50                                             # fallback clássico
    return curta, longa


# 4. PERFIS DE COLUNA
# As colunas saem SEMPRE nesta ordem de blocos:
#
#   1. MASTER    — identificação e OHLCV do par (o dado que veio da corretora)
#   2. TEMPORAL  — data e hora tratadas (cíclicas, sessões)
#   3. OUTROS    — indicadores derivados
#
# Dentro de um perfil, basta listar os nomes; a ordem dos blocos é aplicada pelo
# script. Use `{curta}` e `{longa}` para as janelas ancoradas em duração — elas
# são substituídas pelos números do timeframe em questão.
#
# `real_volume` NUNCA entra: em câmbio vem sempre zerado (mercado OTC).
# `rsi_*` fica fora dos perfis de treino: é a base da métrica de avaliação, e o
# script do SARIMAX o recalcula a partir do `close`.

PERFIS: dict[str, dict[str, list[str]]] = {

    # ---- mínimo: o essencial para reconstruir qualquer coisa ----------------------------
    # Use para o baseline de random walk e para as receitas A e B do SARIMAX.
    "minimo": {
        "master": ["time", "symbol", "timeframe", "open", "high", "low", "close"],
        "temporal": ["fracao_semana", "diasemana_sin", "diasemana_cos"],
        "outros": ["log_return"],
    },

    # ---- padrão: conjunto de treino, só colunas adimensionais ---------------------------
    # É o perfil recomendado para SARIMAX, BiLSTM e TFT. Nenhuma coluna em nível
    # de preço, porque nível é não-estacionário e gera correlação espúria.
    "padrao": {
        "master": ["time", "symbol", "timeframe", "open", "high", "low", "close",
                   "tick_volume", "spread"],
        "temporal": ["fracao_semana", "hora_sin", "hora_cos",
                     "diasemana_sin", "diasemana_cos",
                     "fim_de_mes", "sessao_londres", "sessao_ny",
                     "sobreposicao_londres_ny"],
        "outros": ["log_return", "amplitude",
                   "dist_sma_{curta}", "dist_sma_{longa}",
                   "vol_realizada_{curta}", "vol_realizada_{longa}",
                   "atr_pct_14", "bb_pct_20", "bb_largura_20",
                   "pos_gap"],
    },

    # ---- gráfico: o que 2_visualizacao.py precisa ---------------------------------------
    # Inclui as colunas em NÍVEL (médias, bandas, ATR absoluto) que servem para
    # desenhar mas não devem entrar no treino.
    "grafico": {
        "master": ["time", "symbol", "timeframe", "open", "high", "low", "close",
                   "tick_volume", "spread"],
        "temporal": ["hora", "dia_semana", "hora_sin", "hora_cos",
                     "diasemana_sin", "diasemana_cos"],
        "outros": ["log_return", "amplitude",
                   "sma_{curta}", "sma_{longa}", "desvio_{curta}", "desvio_{longa}",
                   "vol_realizada_{curta}", "vol_realizada_{longa}",
                   "atr_pct_14",
                   "bb_sup_20", "bb_inf_20", "bb_pct_20",
                   "rsi_14", "macd", "macd_sinal", "macd_hist",
                   "pos_gap"],
    },

    # ---- completo: tudo que o script calcula --------------------------------------------
    # Lista vazia em qualquer bloco significa "todas as colunas daquele bloco".
    "completo": {
        "master": [],
        "temporal": [],
        "outros": [],
    },
}
