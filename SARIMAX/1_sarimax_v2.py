# -*- coding: utf-8 -*-
"""
1_sarimax_v2.py

SARIMAX sobre os datasets gerados por 02_dataset_base.py e 03_dataset_tecnico.py.

Diferenças para o 1_sarimax.py (V1), que segue intacto:
  - resolve os nomes com prefixo M_/C_/T_ e escolhe a escala das exógenas
  - o corte treino/avaliação vem da coluna `janela` do dataset, não de uma
    fração própria: é o que torna SARIMAX, BiLSTM e TFT comparáveis janela a janela
  - receita B diferencia as exógenas de preço, que em nível têm VIF acima de mil
  - calendário interno desligado por padrão: os datasets já trazem o seu

Entrada:  {SIMBOLO}_{TIMEFRAME}_{base|tecnico}.csv
Saída:    {SIMBOLO}_{TIMEFRAME}_{CONJUNTO}_{RECEITA}_{ESCALA}_metricas.json
                                                      _previsoes.csv
                                                      _resumo.txt

    python 1_sarimax_v2.py
    python 1_sarimax_v2.py --timeframe H4 --conjunto 03 --versao C --escala zscore
"""

from __future__ import annotations

import os
import sys
import time
import re
import json
import socket
import hashlib
import platform
import logging
import argparse
import warnings
import itertools
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

# Console do Windows nem sempre esta em UTF-8; sem isso, acentos e texto colado
# quebram a leitura.
for _fluxo in (sys.stdin, sys.stdout, sys.stderr):
    try:
        _fluxo.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tratamento"))
try:
    import config as cfg
except ImportError:
    cfg = None

from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, kpss

warnings.filterwarnings("ignore")


# ==========================================================================================
# §1  CONFIGURAÇÃO
# ==========================================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("sarimax")

# Colunas PROIBIDAS como exógenas, com o motivo.
# O RSI é a base da métrica de avaliação deste projeto: usá-lo também como entrada
# faria o modelo aprender a reproduzir o indicador em vez de prever o preço, e a
# métrica premiaria isso. Mantido fora por decisão de método, não por limitação.
COLUNAS_PROIBIDAS: dict[str, str] = {
    "rsi": "base da métrica de avaliação — ver §13",
    "real_volume": "sempre zero em câmbio (mercado OTC)",
    "symbol": "constante dentro de um modelo",
    "timeframe": "constante dentro de um modelo",
}

# Barras por dia e por semana, por timeframe (câmbio: 24h x 5 dias).
BARRAS_POR_DIA: dict[str, int] = {"M30": 48, "H1": 24, "H4": 6, "D1": 1}
BARRAS_POR_SEMANA: dict[str, int] = {"M30": 240, "H1": 120, "H4": 30, "D1": 5}

# O corte treino/avaliação vem da coluna `janela` do dataset. Esta fração só
# subdivide a janela 0 para escolher a ordem (p,q) sem olhar o teste.
FRACAO_VALIDACAO = 0.15

# Grade de ordens testadas quando --auto está ativo.
GRADE_P = (0, 1, 2)
GRADE_Q = (0, 1, 2)

JANELA_RSI_AVALIACAO = 14

VERSAO_METRICAS = "1"
VERSAO_CATALOGO = "2"

# Teto RIGIDO. Medido no EURUSD H4: com 6 exogenas o erro padrao dos
# coeficientes salta 6x e o AIC fica pior do que sem exogena nenhuma.
MAX_EXOGENAS = 6
MIN_EXOGENAS = 0

# Ordem sazonal por timeframe. Medido: no alvo C_amplitude o sazonal diario
# melhora o AIC em 1.247 pontos; no C_log_return piora. Por isso e escolha.
SAZONAL_S = {"M30": {"diaria": 48, "semanal": 240},
             "H1":  {"diaria": 24, "semanal": 120},
             "H4":  {"diaria": 6,  "semanal": 30},
             "D1":  {"diaria": 0,  "semanal": 5}}

COLUNAS_CATALOGO = [
    "id", "data", "maquina", "modelo", "variante", "diretorio_dados",
    "simbolo", "timeframe", "conjunto", "escala", "alvo", "n_features",
    "features", "ordem", "sazonal", "rmse", "mae", "mase", "razao_naive",
    "dm_p", "acuracia_direcional", "janelas", "linhas_treino", "linhas_avaliacao",
    "segundos", "previsoes_salvas", "modelo_salvo", "fingerprint", "pasta",
    "modo", "n_series", "series", "agregado", "versao_catalogo",
]

# Preenchimento das colunas novas ao migrar um catalogo da versao 1.
PADRAO_COLUNA_NOVA = {"modo": "separado", "n_series": "1", "series": "", "agregado": "0"}

CALENDARIO = {"C_data_trat", "C_fracao_semana", "C_hora_sin", "C_hora_cos",
              "C_diasemana_sin", "C_diasemana_cos", "C_pos_gap"}
CONTROLE_COLS = {"janela", "symbol", "timeframe"}

EXPLICACAO = """
  O SARIMAX estima um coeficiente por coluna exogena, por maxima
  verossimilhanca. Coluna demais nao e so desperdicio: desestabiliza o ajuste.

  Minimo  : 0 exogenas  (vira ARIMA puro, e um resultado valido)
  Sugerido: 1 a 3
  Maximo  : 6 — acima disso o erro padrao dos coeficientes salta 6x

  Medido no EURUSD H4: com 6 exogenas o AIC fica PIOR do que sem exogena
  nenhuma. Comece pequeno."""


# ==========================================================================================
# §2  RECEITAS DE DADOS
# ==========================================================================================
# Cada receita descreve UMA forma de montar o problema. Mudar de versão não muda o
# código — muda só este dicionário.
#
#   alvo        nome lógico da coluna alvo
#   d           ordem de diferenciação aplicada pelo SARIMAX
#   natureza    "nivel"   -> y está em unidade de preço; o random walk prevê y[t]
#               "retorno" -> y é variação; o random walk prevê 0
#   exogenas    nomes lógicos; §3 resolve para os nomes reais do arquivo
# ==========================================================================================

RECEITAS: dict[str, dict] = {
    "A": {
        "conjunto": "02",
        "descricao": "Nível de preço, exógenas de VIF baixo (d=1)",
        "alvo": "fechamento",
        "d": 1,
        "natureza": "nivel",
        "exogenas": ["volatilidade", "posicao_banda", "hora_sin", "hora_cos", "data_trat"],
        "diferenciar": [],
    },
    "B": {
        # Alta, mínima e as duas médias móveis são a mesma série do fechamento:
        # em nível o VIF passa de 11 mil e a verossimilhança não identifica os
        # coeficientes. Diferenciadas o VIF cai para ~1,4. Mas a informação
        # delas é contemporânea — defasadas, a correlação com o alvo some.
        # A receita existe para medir isso, não porque se espera que ganhe.
        "conjunto": "02",
        "descricao": "Nível de preço + preço diferenciado como exógena (d=1)",
        "alvo": "fechamento",
        "d": 1,
        "natureza": "nivel",
        "exogenas": ["volatilidade", "posicao_banda", "hora_sin", "hora_cos", "data_trat"],
        "diferenciar": ["alta", "minima", "mm_curta", "mm_longa"],
    },
    "C": {
        "conjunto": "03",
        "descricao": "Retorno logarítmico, exógenas adimensionais (d=0)",
        "alvo": "log_return",
        "d": 0,
        "natureza": "retorno",
        "exogenas": ["dist_sma_curta", "atr_pct", "amplitude",
                     "hora_sin", "hora_cos", "pos_gap"],
        "diferenciar": [],
    },
    "D": {
        # O alvo é a amplitude DA BARRA, não um desvio móvel. Um desvio de 50
        # barras compartilha 49 observações com o valor anterior, então é quase
        # uma série integrada e o random walk já é ótimo ali. A amplitude por
        # barra não tem sobreposição e é onde a previsão agrega de fato.
        "conjunto": "03",
        "descricao": "Amplitude da barra como alvo — proxy de volatilidade (d=0)",
        "alvo": "amplitude",
        "d": 0,
        "natureza": "nivel",
        "exogenas": ["vol_longa", "atr_pct", "dist_sma_curta", "pos_gap"],
        "diferenciar": [],
    },
}

# Em D1 a hora é constante e o 03 remove as colunas; a sazonalidade utilizável
# passa a ser a semanal.
SUBSTITUTOS: dict[str, str] = {
    "hora_sin": "diasemana_sin",
    "hora_cos": "diasemana_cos",
}

CONJUNTOS: dict[str, tuple[str, str]] = {
    "02": ("_02_base", "base"),
    "03": ("_03_tecnico", "tecnico"),
}

TF_PASTA: dict[str, str] = {"M30": "30min", "H1": "1h", "H4": "4h", "D1": "1d"}

CONJUNTOS_PASTA = {k: v for k, v in CONJUNTOS.items()}

# Nome lógico -> (raiz da coluna SEM prefixo, modo). O prefixo M_/C_/T_ e o
# sufixo da escala são resolvidos em tempo de execução por `resolver_colunas`.
# "menor"/"maior" escolhem entre janelas disponíveis (dist_sma_6 e dist_sma_30).
MAPA_COLUNAS: dict[str, tuple[str, str]] = {
    "fechamento":      ("fechamento", "exato"),
    "alta":            ("alta", "exato"),
    "minima":          ("minima", "exato"),
    "mm_curta":        ("mm_curta", "exato"),
    "mm_longa":        ("mm_longa", "exato"),
    "volatilidade":    ("volatilidade", "exato"),
    "posicao_banda":   ("posicao_banda", "exato"),
    "data_trat":       ("data_trat", "exato"),
    "close":           ("close", "exato"),
    "log_return":      ("log_return", "exato"),
    "amplitude":       ("amplitude", "exato"),
    "fracao_semana":   ("fracao_semana", "exato"),
    "hora_sin":        ("hora_sin", "exato"),
    "hora_cos":        ("hora_cos", "exato"),
    "diasemana_sin":   ("diasemana_sin", "exato"),
    "diasemana_cos":   ("diasemana_cos", "exato"),
    "pos_gap":         ("pos_gap", "exato"),
    "dist_sma_curta":  ("dist_sma_", "menor"),
    "dist_sma_longa":  ("dist_sma_", "maior"),
    "vol_curta":       ("vol_realizada_", "menor"),
    "vol_longa":       ("vol_realizada_", "maior"),
    "atr_pct":         ("atr_pct_", "menor"),
    "bb_pct":          ("bb_pct_", "menor"),
    "bb_largura":      ("bb_largura_", "menor"),
}


# ==========================================================================================
# §3  CARGA
# ==========================================================================================

def carregar(caminho: Path) -> tuple[pd.DataFrame, str, str, str]:
    """Lê a saída de 02_dataset_base.py ou 03_dataset_tecnico.py.

    Devolve (df indexado por tempo, símbolo, timeframe, conjunto). O 03 traz
    symbol/timeframe como coluna; o 02 não, então vêm do nome do arquivo.
    """
    df = pd.read_csv(caminho, sep="\t", encoding="utf-8")
    if "time" not in df.columns:
        raise ValueError(f"{caminho.name} não tem coluna 'time'.")
    if "janela" not in df.columns:
        raise ValueError(f"{caminho.name} não tem coluna 'janela' — "
                         "regere o dataset com a versão atual do tratamento.")

    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df = df.dropna(subset=["time"]).set_index("time").sort_index()

    partes = caminho.stem.split("_")
    conjunto = next((k for k, (_, suf) in CONJUNTOS.items() if partes[-1] == suf), None)
    if conjunto is None:
        raise ValueError(f"{caminho.name}: sufixo não reconhecido "
                         f"(esperado {' ou '.join(s for _, s in CONJUNTOS.values())}).")

    simbolo = str(df["symbol"].iloc[0]) if "symbol" in df.columns else partes[0]
    timeframe = str(df["timeframe"].iloc[0]) if "timeframe" in df.columns else partes[-2]

    logger.info("Carregado: %s %s (conjunto %s) | %d barras | %s -> %s",
                simbolo, timeframe, conjunto, len(df), df.index.min(), df.index.max())
    logger.info("  janelas de avaliação: %d", int(df["janela"].max()))
    return df, simbolo, timeframe, conjunto


def _numero_da_janela(nome: str, prefixo: str) -> int:
    """Extrai o número final do nome da coluna (sma_50 -> 50)."""
    try:
        return int(nome[len(prefixo):].split("_")[0])
    except (ValueError, IndexError):
        return 0


def resolver_colunas(df: pd.DataFrame, logicos: Sequence[str],
                     escala: str = "zscore") -> dict[str, str]:
    """Traduz nome lógico para o nome real, respeitando prefixo e escala.

    A ordem de busca é: versão tratada na escala pedida (T_...), depois a
    coluna em unidade natural (C_ ou M_). Assim uma coluna que não tem gêmea
    tratada — seno, cosseno, fração, flag — entra como está, em vez de sumir.
    """
    resolvidas: dict[str, str] = {}

    for logico in logicos:
        alvo = logico
        if alvo not in MAPA_COLUNAS:
            logger.warning("  Nome lógico desconhecido, ignorado: %s", alvo)
            continue

        achada = _procurar(df, alvo, escala)
        if achada is None and alvo in SUBSTITUTOS:
            achada = _procurar(df, SUBSTITUTOS[alvo], escala)
            if achada is not None:
                logger.info("  %s ausente neste timeframe — usando %s",
                            alvo, SUBSTITUTOS[alvo])
        if achada is None:
            logger.warning("  Coluna ausente, ignorada: %s", alvo)
            continue
        resolvidas[logico] = achada

    return resolvidas


def _procurar(df: pd.DataFrame, logico: str, escala: str) -> Optional[str]:
    raiz, modo = MAPA_COLUNAS[logico]

    tentativas = [] if escala == "cru" else [("T_", f"_{escala}")]
    tentativas += [("C_", ""), ("M_", "")]

    for prefixo, sufixo in tentativas:
        if modo == "exato":
            nome = f"{prefixo}{raiz}{sufixo}"
            if nome in df.columns:
                return nome
            continue

        inicio = f"{prefixo}{raiz}"
        candidatas = [c for c in df.columns
                      if c.startswith(inicio) and c.endswith(sufixo)
                      and not c.startswith(inicio + "pct")]
        if candidatas:
            return (min if modo == "menor" else max)(
                candidatas, key=lambda c: _numero_da_janela(c, inicio))
    return None


def filtrar_proibidas(colunas: dict[str, str]) -> dict[str, str]:
    """Remove colunas vetadas em §1, registrando o motivo de cada remoção."""
    permitidas: dict[str, str] = {}
    for logico, real in colunas.items():
        veto = next((m for p, m in COLUNAS_PROIBIDAS.items() if real.startswith(p)), None)
        if veto:
            logger.warning("  REMOVIDA %-18s -> %s", real, veto)
        else:
            permitidas[logico] = real
    return permitidas


# ==========================================================================================
# §4  FEATURES DE CALENDÁRIO
# ==========================================================================================
# Geradas aqui, a partir do índice, e não lidas do arquivo tratado. Dois motivos:
#
#   1. Para o SARIMAX, a forma correta de tratar sazonalidade com período grande
#      (s=24 em H1, s=48 em M30) é termos de Fourier no X, não ordem sazonal
#      (P,D,Q)s — que exigiria estimar parâmetros no lag 48.
#   2. São as únicas exógenas CONHECIDAS NO FUTURO, e por isso as únicas que
#      permitem prever h passos à frente sem precisar prever a exógena antes.
# ==========================================================================================

def termos_fourier(indice: pd.DatetimeIndex, periodo_horas: float,
                   k: int, rotulo: str) -> pd.DataFrame:
    """Gera 2k colunas seno/cosseno para um ciclo de `periodo_horas`.

    k=1 captura um pico por ciclo; k=2 captura dois (em câmbio, as aberturas de
    Londres e de Nova York); k=3 refina a forma. Acima disso o ganho é marginal
    e o custo de estimação cresce.
    """
    horas = (indice - indice[0]).total_seconds() / 3600.0
    saida: dict[str, np.ndarray] = {}
    for i in range(1, k + 1):
        angulo = 2 * np.pi * i * horas / periodo_horas
        saida[f"{rotulo}_sin{i}"] = np.sin(angulo)
        saida[f"{rotulo}_cos{i}"] = np.cos(angulo)
    return pd.DataFrame(saida, index=indice)


def fracao_semana(indice: pd.DatetimeIndex) -> pd.Series:
    """Posição dentro da semana de pregão, de 0 a 1.

    Coluna única, contínua e periódica. A descontinuidade (1 -> 0) cai na virada
    de sexta para domingo, quando o mercado está fechado e não existe barra —
    então ela não custa nada, ao contrário do que aconteceria com a hora do dia.
    """
    minutos = indice.dayofweek * 1440 + indice.hour * 60 + indice.minute
    return pd.Series(minutos / (7 * 1440), index=indice, name="fracao_semana")


def montar_calendario(indice: pd.DatetimeIndex, timeframe: str, k: int) -> pd.DataFrame:
    """Calendário gerado aqui dentro, para quando o dataset não trouxer o seu.

    Os datasets 02 e 03 já trazem as colunas cíclicas (C_hora_sin/cos,
    C_data_trat, C_fracao_semana), e C_data_trat é a mesma fórmula do
    fracao_semana daqui: somar os dois duplica a coluna, a matriz de regressão
    fica singular e a verossimilhança diverge. Por isso k=0 é o padrão.
    """
    if k <= 0:
        return pd.DataFrame(index=indice)

    blocos = [fracao_semana(indice).to_frame()]

    # Em D1 há uma barra por dia: o ciclo diário não é observável.
    if timeframe != "D1" and k > 0:
        blocos.append(termos_fourier(indice, 24.0, k, "dia"))
        logger.info("  Fourier diário: %d harmônico(s)", k)
    elif timeframe == "D1":
        logger.info("  D1: ciclo diário não observável — só o semanal entra.")

    if k > 0:
        harmonicos_semana = min(k, 2)
        blocos.append(termos_fourier(indice, 24.0 * 7, harmonicos_semana, "sem"))
        logger.info("  Fourier semanal: %d harmônico(s)", harmonicos_semana)

    return pd.concat(blocos, axis=1)


# ==========================================================================================
# §5  MONTAGEM
# ==========================================================================================

def montar(df: pd.DataFrame, receita: dict, timeframe: str, k_fourier: int,
           horizonte: int, escala: str) -> tuple[pd.Series, pd.DataFrame, dict]:
    """Constrói y e X segundo a receita, com as exógenas já defasadas.

    A DEFASAGEM é o ponto central desta função. O SARIMAX usa x[t] para explicar
    y[t], e não defasa nada por conta própria. Como `high`, `low`, médias e
    indicadores de uma barra só existem depois que ela fecha, usá-los
    contemporaneamente produz um ajuste excelente e uma previsão impossível.
    Tudo que deriva de preço entra deslocado em `horizonte` barras; só o
    calendário fica contemporâneo, porque é conhecido no futuro.
    """
    alvo_logico = receita["alvo"]
    # O alvo fica em unidade natural: o RMSE sai em pip ou em retorno, e a
    # avaliação por RSI reconstrói o indicador direto do preço.
    if receita.get("alvo_real"):
        coluna_alvo = receita["alvo_real"]
        if coluna_alvo not in df.columns:
            raise ValueError(f"Coluna alvo '{coluna_alvo}' não encontrada no arquivo.")
    else:
        mapa_alvo = resolver_colunas(df, [alvo_logico], "cru")
        if alvo_logico not in mapa_alvo:
            raise ValueError(f"Coluna alvo '{alvo_logico}' não encontrada no arquivo.")
        coluna_alvo = mapa_alvo[alvo_logico]

    y = df[coluna_alvo].astype(float).copy()
    y.name = coluna_alvo

    logger.info("Alvo: %s (%s, d=%d)", coluna_alvo, receita["natureza"], receita["d"])

    # --- Exógenas derivadas de preço, defasadas ------------------------------------------
    if receita.get("exogenas_reais") is not None:
        faltando = [c for c in receita["exogenas_reais"] if c not in df.columns]
        if faltando:
            raise ValueError(f"colunas ausentes: {', '.join(faltando)}")
        mapa_exog = filtrar_proibidas({c: c for c in receita["exogenas_reais"]})
    else:
        mapa_exog = filtrar_proibidas(resolver_colunas(df, receita["exogenas"], escala))
    partes = []
    if mapa_exog:
        logger.info("Exógenas (defasadas em %d): %s",
                    horizonte, ", ".join(mapa_exog.values()))
        partes.append(df[list(mapa_exog.values())].astype(float).shift(horizonte))

    # Colunas de preço só são utilizáveis diferenciadas: em nível o VIF entre
    # alta, mínima e as médias passa de mil e os coeficientes não se separam.
    mapa_dif = filtrar_proibidas(resolver_colunas(df, receita.get("diferenciar", []), escala))
    if mapa_dif:
        logger.info("Exógenas diferenciadas (defasadas em %d): %s",
                    horizonte, ", ".join(mapa_dif.values()))
        bloco = df[list(mapa_dif.values())].astype(float).diff().shift(horizonte)
        bloco.columns = [f"d_{c}" for c in bloco.columns]
        partes.append(bloco)

    if partes:
        X_preco = pd.concat(partes, axis=1)
    else:
        logger.warning("Nenhuma exógena disponível — só calendário.")
        X_preco = pd.DataFrame(index=df.index)

    # --- Calendário, contemporâneo -------------------------------------------------------
    X_cal = montar_calendario(df.index, timeframe, k_fourier)

    X = pd.concat([X_preco, X_cal], axis=1)

    # Uma coluna inteiramente NaN zeraria o dataset no corte abaixo. Isso indica
    # defeito a montante (indicador que não foi calculado), não dado faltante —
    # então a coluna sai com aviso, em vez de levar a série junto.
    # Rede de segurança contra colinearidade perfeita: duas colunas idênticas
    # deixam a matriz singular e os coeficientes crescem sem limite.
    duplicadas = X.columns[X.T.duplicated()].tolist()
    if duplicadas:
        logger.warning("Exógenas idênticas a outra coluna, removidas: %s",
                       ", ".join(duplicadas))
        X = X.loc[:, ~X.T.duplicated()]

    vazias = [c for c in X.columns if X[c].isna().all()]
    if vazias:
        logger.error("Exógenas 100%% NaN, removidas: %s", ", ".join(vazias))
        logger.error("  Verifique o cálculo dessas colunas em Tratamento/1_tratamento.py.")
        X = X.drop(columns=vazias)

    # Descarta linhas com qualquer NaN: o filtro de Kalman tolera buraco em y,
    # mas não em X. O corte remove o aquecimento das janelas e a defasagem.
    valido = y.notna() & X.notna().all(axis=1)
    descartadas = int((~valido).sum())
    y, X = y[valido], X[valido]

    logger.info("Montado: %d barras utilizáveis (%d descartadas no aquecimento).",
                len(y), descartadas)

    info = {
        "coluna_alvo": coluna_alvo,
        "exogenas_preco": list(mapa_exog.values()),
        "exogenas_diferenciadas": [f"d_{c}" for c in mapa_dif.values()],
        "escala_exogenas": escala,
        "exogenas_calendario": list(X_cal.columns),
        "linhas_descartadas": descartadas,
        "horizonte": horizonte,
    }
    return y, X, info


# ==========================================================================================
# §6  DIVISÃO TEMPORAL
# ==========================================================================================

def cortes_por_janela(janela: pd.Series, horizonte: int) -> dict[str, np.ndarray]:
    """Corte definido pela coluna `janela` do dataset, não por fração própria.

    É o que torna SARIMAX, BiLSTM e TFT comparáveis: a janela 17 é a mesma
    semana nos três. `base` é todo o bloco de treino inicial; `treino` e
    `validacao` são a subdivisão usada só para escolher a ordem (p,q), com
    purga de `horizonte` barras entre elas.
    """
    v = janela.to_numpy()
    base = np.flatnonzero(v == 0)
    teste = np.flatnonzero(v > 0)
    if len(base):
        teste = teste[teste >= base[-1] + 1 + horizonte]

    corte = int(len(base) * (1 - FRACAO_VALIDACAO))
    cortes = {
        "base": base,
        "treino": base[:max(1, corte - horizonte)],
        "validacao": base[corte:],
        "teste": teste,
    }
    for nome in ("base", "validacao", "teste"):
        bloco = janela.iloc[cortes[nome]]
        if len(bloco):
            logger.info("  %-10s %5d barras | %s -> %s",
                        nome, len(bloco), bloco.index.min(), bloco.index.max())
    return cortes


def ajustar_escalonador(X_treino: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Estima média e desvio de cada exógena SOMENTE no treino.

    Ajustar na série inteira faria validação e teste influenciarem a
    transformação aplicada ao treino — vazamento que infla a métrica.
    """
    return {c: {"media": float(X_treino[c].mean()),
                "desvio": float(X_treino[c].std()) or 1.0}
            for c in X_treino.columns}


def aplicar_escalonador(X: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Aplica a padronização já ajustada. Exógenas em escalas muito diferentes
    degradam a convergência da máxima verossimilhança."""
    Z = X.copy()
    for coluna, p in params.items():
        if coluna in Z.columns:
            Z[coluna] = (Z[coluna] - p["media"]) / p["desvio"]
    return Z


# ==========================================================================================
# §8  DIAGNÓSTICO
# ==========================================================================================

def diagnosticar(y: pd.Series, nome: str = "alvo") -> dict:
    """Testa estacionariedade com ADF e KPSS.

    Os dois têm hipóteses nulas OPOSTAS, e é a combinação que informa:

        ADF rejeita + KPSS não rejeita -> estacionária
        ADF não rejeita + KPSS rejeita -> não estacionária, diferenciar
        ambos rejeitam / nenhum rejeita -> inconclusivo, amostra curta ou
                                            estacionariedade de tendência
    """
    resultado: dict = {"n": int(len(y))}

    try:
        adf = adfuller(y.dropna(), autolag="AIC")
        resultado["adf_estatistica"] = round(float(adf[0]), 4)
        resultado["adf_pvalor"] = round(float(adf[1]), 4)
        resultado["adf_rejeita_raiz_unitaria"] = bool(adf[1] < 0.05)
    except Exception as e:
        logger.warning("ADF falhou: %s", e)

    try:
        k = kpss(y.dropna(), regression="c", nlags="auto")
        resultado["kpss_estatistica"] = round(float(k[0]), 4)
        resultado["kpss_pvalor"] = round(float(k[1]), 4)
        resultado["kpss_rejeita_estacionariedade"] = bool(k[1] < 0.05)
    except Exception as e:
        logger.warning("KPSS falhou: %s", e)

    adf_ok = resultado.get("adf_rejeita_raiz_unitaria")
    kpss_ok = resultado.get("kpss_rejeita_estacionariedade")
    if adf_ok and kpss_ok is False:
        resultado["veredito"] = "estacionaria"
    elif adf_ok is False and kpss_ok:
        resultado["veredito"] = "nao_estacionaria"
    else:
        resultado["veredito"] = "inconclusivo"

    logger.info("Diagnóstico [%s]: ADF p=%.4f | KPSS p=%.4f | %s",
                nome, resultado.get("adf_pvalor", np.nan),
                resultado.get("kpss_pvalor", np.nan), resultado["veredito"])
    return resultado


# ==========================================================================================
# §9  BASELINES
# ==========================================================================================
# O random walk é o padrão de comparação obrigatório em câmbio.
#
# A hipótese do passeio aleatório diz que o preço de amanhã é o de hoje mais um
# choque imprevisível:   P[t+1] = P[t] + e[t+1],  com E[e] = 0.
# Logo a melhor previsão possível do preço é o ÚLTIMO VALOR OBSERVADO, e a melhor
# previsão da VARIAÇÃO é ZERO.
#
# Meese e Rogoff (1983) mostraram que modelos estruturais de câmbio não batem esse
# baseline fora da amostra — resultado que se sustentou por décadas. Um modelo que
# não é comparado a ele não tem como ser avaliado.
# ==========================================================================================

def baseline_random_walk(y_treino: pd.Series, y_teste: pd.Series,
                         natureza: str, horizonte: int) -> pd.Series:
    """Previsão ingênua: último valor (nível) ou zero (retorno)."""
    if natureza == "retorno":
        # Preço segue passeio aleatório => variação esperada é zero.
        return pd.Series(0.0, index=y_teste.index, name="rw")
    # Nível: a previsão para t+h é o valor observado em t.
    completa = pd.concat([y_treino, y_teste])
    return completa.shift(horizonte).reindex(y_teste.index).rename("rw")


def baseline_drift(y_treino: pd.Series, y_teste: pd.Series,
                   natureza: str, horizonte: int) -> pd.Series:
    """Random walk com deriva: acrescenta a tendência média estimada no treino."""
    deriva = float(y_treino.diff().mean()) if natureza == "nivel" else float(y_treino.mean())
    if natureza == "retorno":
        return pd.Series(deriva, index=y_teste.index, name="rw_drift")
    base = baseline_random_walk(y_treino, y_teste, natureza, horizonte)
    return (base + deriva * horizonte).rename("rw_drift")


def baseline_media(y_treino: pd.Series, y_teste: pd.Series, janela: int) -> pd.Series:
    """Média móvel das últimas `janela` observações — baseline de suavização."""
    completa = pd.concat([y_treino, y_teste])
    media = completa.shift(1).rolling(janela).mean()
    return media.reindex(y_teste.index).rename(f"media_{janela}")


# ==========================================================================================
# §10  SELEÇÃO DE ORDEM
# ==========================================================================================

def selecionar_ordem(y: pd.Series, X: Optional[pd.DataFrame], d: int,
                     grade_p: Sequence[int] = GRADE_P,
                     grade_q: Sequence[int] = GRADE_Q) -> tuple[int, int, int]:
    """Escolhe (p,d,q) pelo menor AIC dentro da grade.

    O AIC penaliza o número de parâmetros, equilibrando ajuste e parcimônia.
    `d` não entra na busca: é fixado pela receita, com apoio do diagnóstico em §8,
    porque comparar AIC entre modelos de `d` diferente é inválido — as séries
    diferenciadas têm comprimentos e escalas distintos.
    """
    y = para_indice_inteiro(y, 0)
    if X is not None:
        X = para_indice_inteiro(X, 0)

    melhor = (np.inf, (1, d, 0))
    testados = 0

    for p, q in itertools.product(grade_p, grade_q):
        if p == 0 and q == 0:
            continue
        try:
            modelo = SARIMAX(y, exog=X, order=(p, d, q),
                             enforce_stationarity=False, enforce_invertibility=False)
            # maxiter baixo de propósito: aqui só se compara AIC entre candidatos,
            # não se produz o modelo final. O ajuste definitivo em §11 usa 500.
            resultado = modelo.fit(disp=False, maxiter=60)
            testados += 1
            logger.info("    (%d,%d,%d) AIC %.1f", p, d, q, resultado.aic)
            if np.isfinite(resultado.aic) and resultado.aic < melhor[0]:
                melhor = (resultado.aic, (p, d, q))
        except Exception:
            continue

    logger.info("Seleção de ordem: %d combinações testadas | melhor %s (AIC %.1f)",
                testados, melhor[1], melhor[0])
    return melhor[1]


# ==========================================================================================
# §11  AJUSTE E WALK-FORWARD
# ==========================================================================================

def para_indice_inteiro(dado, inicio: int):
    """Troca o índice de datas por um RangeIndex contínuo a partir de `inicio`.

    Necessário porque a série de câmbio só tem dias úteis: o espaçamento é
    irregular, o pandas não consegue inferir frequência, e o statsmodels recusa
    `forecast` e `append` com a mensagem "No supported index is available".

    Tratar a BARRA como unidade de tempo é a convenção usual nesse caso — basta
    declará-la na metodologia. O índice de datas é restaurado no fim, só para a
    saída.
    """
    novo = pd.RangeIndex(inicio, inicio + len(dado))
    if isinstance(dado, pd.DataFrame):
        return pd.DataFrame(dado.to_numpy(), index=novo, columns=dado.columns)
    return pd.Series(dado.to_numpy(), index=novo, name=dado.name)


def prever_walk_forward(y_treino: pd.Series, X_treino: Optional[pd.DataFrame],
                        y_teste: pd.Series, X_teste: Optional[pd.DataFrame],
                        ordem: tuple[int, int, int], horizonte: int,
                        sazonal: tuple[int, int, int, int] = (0, 0, 0, 0),
                        ) -> tuple[pd.Series, object]:
    """Ajusta uma vez no treino e avança pelo teste uma barra por vez.

    Em cada passo o modelo prevê `horizonte` barras à frente e só então recebe a
    observação real, sem reestimar os coeficientes (`append(refit=False)`). Isso
    reproduz a situação real de uso — em `t` só se conhece o passado — a um custo
    muito menor que reajustar a cada passo.

    Reestimar a cada barra seria mais fiel ainda, mas multiplicaria o tempo pelo
    número de pontos de teste. Com coeficientes estáveis, a diferença é pequena.
    """
    indice_saida = y_teste.index          # guardado para restaurar no fim
    n_treino = len(y_treino)

    y_treino = para_indice_inteiro(y_treino, 0)
    y_teste = para_indice_inteiro(y_teste, n_treino)
    if X_treino is not None:
        X_treino = para_indice_inteiro(X_treino, 0)
        X_teste = para_indice_inteiro(X_teste, n_treino)

    logger.info("Ajustando SARIMAX%s%s no treino (%d barras)...", ordem,
                sazonal if sazonal[3] else "", len(y_treino))
    modelo = SARIMAX(y_treino, exog=X_treino, order=ordem, seasonal_order=sazonal,
                     enforce_stationarity=False, enforce_invertibility=False)
    resultado = modelo.fit(disp=False, maxiter=500)
    ajustado_inicial = resultado

    logger.info("  AIC %.1f | BIC %.1f | log-verossimilhança %.1f",
                resultado.aic, resultado.bic, resultado.llf)

    previsoes: list[float] = []
    n = len(y_teste)

    for i in range(n):
        try:
            if X_teste is not None:
                exog_futuro = X_teste.iloc[i:i + horizonte]
                if len(exog_futuro) < horizonte:  # fim da série
                    exog_futuro = X_teste.iloc[i:]
                prev = resultado.forecast(steps=len(exog_futuro), exog=exog_futuro)
            else:
                prev = resultado.forecast(steps=horizonte)
            previsoes.append(float(prev.iloc[-1]))
        except Exception as e:
            logger.warning("  Falha ao prever em i=%d (%s); usando último valor.", i, e)
            previsoes.append(float(previsoes[-1]) if previsoes else float(y_treino.iloc[-1]))

        # Incorpora a observação real e avança a origem.
        try:
            nova_y = y_teste.iloc[i:i + 1]
            nova_X = X_teste.iloc[i:i + 1] if X_teste is not None else None
            resultado = resultado.append(nova_y, exog=nova_X, refit=False)
        except Exception as e:
            logger.warning("  Falha ao atualizar o estado em i=%d: %s", i, e)
            break

        if (i + 1) % max(1, n // 10) == 0:
            logger.info("  walk-forward: %d/%d (%.0f%%)", i + 1, n, 100 * (i + 1) / n)

    serie = pd.Series(previsoes, index=indice_saida[:len(previsoes)], name="sarimax")
    if len(serie) < len(indice_saida):
        logger.warning("Walk-forward interrompido: %d de %d pontos previstos.",
                       len(serie), len(indice_saida))
    return serie, ajustado_inicial


# ==========================================================================================
# §12  MÉTRICAS
# ==========================================================================================

def _mase(real: np.ndarray, previsto: np.ndarray, y_treino: np.ndarray) -> float:
    """Erro absoluto médio escalado pelo erro da previsão ingênua no treino.

    Adimensional: 1,0 significa empatar com o passeio aleatório. Preferido ao MAPE
    quando o alvo passa perto de zero — caso do retorno, em que o MAPE explode.
    """
    escala = np.mean(np.abs(np.diff(y_treino)))
    return float(np.mean(np.abs(real - previsto)) / escala) if escala > 0 else np.nan


def _diebold_mariano(erro_a: np.ndarray, erro_b: np.ndarray,
                     horizonte: int = 1) -> tuple[float, float]:
    """Testa se a diferença de acurácia entre dois modelos é estatisticamente real.

    H0: os dois têm a mesma acurácia preditiva. A variância do diferencial de perda
    usa correção de Newey-West, porque o diferencial é autocorrelacionado.
    Estatística negativa favorece o modelo A.
    """
    d = erro_a ** 2 - erro_b ** 2
    n = len(d)
    if n < 10:
        return np.nan, np.nan

    media = float(np.mean(d))
    gamma0 = float(np.var(d, ddof=0))
    variancia = gamma0
    for atraso in range(1, horizonte):
        gamma = float(np.cov(d[atraso:], d[:-atraso], ddof=0)[0, 1])
        variancia += 2 * (1 - atraso / horizonte) * gamma

    if variancia <= 0:
        return np.nan, np.nan

    estatistica = media / np.sqrt(variancia / n)
    # Aproximação normal da bicaudal; suficiente para n grande.
    from math import erfc, sqrt
    pvalor = erfc(abs(estatistica) / sqrt(2))
    return round(float(estatistica), 4), round(float(pvalor), 4)


def avaliar(real: pd.Series, previsto: pd.Series, y_treino: pd.Series,
            referencia: Optional[pd.Series] = None,
            horizonte: int = 1) -> dict:
    """Calcula o conjunto de métricas para uma série de previsões."""
    comum = real.index.intersection(previsto.index)
    r = real.loc[comum].to_numpy(dtype=float)
    p = previsto.loc[comum].to_numpy(dtype=float)

    valido = np.isfinite(r) & np.isfinite(p)
    r, p = r[valido], p[valido]
    if len(r) == 0:
        return {"erro": "nenhum par válido"}

    erro = r - p
    metricas = {
        "n": int(len(r)),
        "rmse": round(float(np.sqrt(np.mean(erro ** 2))), 8),
        "mae": round(float(np.mean(np.abs(erro))), 8),
        "mase": round(_mase(r, p, y_treino.to_numpy(dtype=float)), 4),
        "vies": round(float(np.mean(erro)), 8),
    }

    # Acurácia direcional: acertar o sinal importa mais que o valor em trading.
    # Só contam os pares em que AMBOS têm sinal definido. Um baseline que prevê
    # zero (o random walk sobre retornos) não faz chamada de direção nenhuma —
    # reportar 0% ali seria enganoso, então a métrica fica nula e a cobertura
    # registra que não houve chamada.
    # Alvo que nunca troca de sinal (volatilidade, amplitude) torna a métrica
    # vazia: todo par bate em +1 e a acurácia sai 100% sem significar nada.
    alvo_bidirecional = (r > 0).any() and (r < 0).any()
    com_sinal = (r != 0) & (p != 0)
    cobertura = float(com_sinal.mean())
    metricas["direcao_cobertura"] = round(cobertura, 4)
    if not alvo_bidirecional:
        metricas["acuracia_direcional"] = None
        metricas["direcao_nota"] = "alvo unidirecional — métrica não se aplica"
    elif com_sinal.sum() >= 10:
        acertos = np.sign(r[com_sinal]) == np.sign(p[com_sinal])
        metricas["acuracia_direcional"] = round(float(np.mean(acertos)), 4)
    else:
        metricas["acuracia_direcional"] = None

    # Comparação contra o baseline — o número que de fato importa.
    if referencia is not None:
        ref = referencia.loc[comum].to_numpy(dtype=float)[valido]
        if np.isfinite(ref).all():
            erro_ref = r - ref
            rmse_ref = float(np.sqrt(np.mean(erro_ref ** 2)))
            metricas["rmse_referencia"] = round(rmse_ref, 8)
            metricas["razao_rmse"] = round(metricas["rmse"] / rmse_ref, 4) if rmse_ref else np.nan
            metricas["bate_referencia"] = bool(metricas["rmse"] < rmse_ref)
            dm, pv = _diebold_mariano(erro, erro_ref, horizonte)
            metricas["dm_estatistica"] = dm
            metricas["dm_pvalor"] = pv
            metricas["dm_significativo_5pct"] = bool(pv < 0.05) if np.isfinite(pv) else None

    return metricas


# ==========================================================================================
# §13  AVALIAÇÃO POR RSI
# ==========================================================================================
# O RSI é a base da avaliação deste projeto, e por isso foi excluído das entradas
# em §1. Aqui ele é calculado DUAS vezes — sobre a trajetória real e sobre a
# prevista — e as duas são comparadas.
#
# Para a receita B (alvo = retorno), o preço previsto é reconstruído a partir do
# último preço real conhecido mais o retorno previsto. Essa reconstrução é passo a
# passo, não acumulada: cada ponto parte do preço REAL anterior, não do previsto.
# Acumular faria o erro compor e mediria deriva de trajetória, não acurácia de
# previsão.
# ==========================================================================================

def _rsi(serie: pd.Series, periodo: int = JANELA_RSI_AVALIACAO) -> pd.Series:
    """RSI de Wilder — mesma fórmula usada em Tratamento/1_tratamento.py."""
    delta = serie.diff()
    ganho = delta.clip(lower=0).ewm(alpha=1 / periodo, adjust=False).mean()
    perda = (-delta).clip(lower=0).ewm(alpha=1 / periodo, adjust=False).mean()
    forca = ganho / perda.replace(0, np.nan)
    return 100 - (100 / (1 + forca))


def avaliar_por_rsi(preco_real: pd.Series, previsto: pd.Series,
                    natureza: str, periodo: int = JANELA_RSI_AVALIACAO) -> dict:
    """Compara o RSI da trajetória prevista com o da trajetória real."""
    if natureza == "retorno":
        # Preço previsto = preço real anterior x exp(retorno previsto).
        base = preco_real.shift(1).reindex(previsto.index)
        preco_previsto = base * np.exp(previsto)
    else:
        preco_previsto = previsto.copy()

    comum = preco_real.index.intersection(preco_previsto.index)
    if len(comum) < periodo * 3:
        return {"erro": "série curta demais para RSI"}

    rsi_real = _rsi(preco_real.loc[comum], periodo)
    rsi_prev = _rsi(preco_previsto.loc[comum], periodo)

    par = pd.concat([rsi_real, rsi_prev], axis=1, keys=["real", "prev"]).dropna()
    if par.empty:
        return {"erro": "RSI sem pares válidos"}

    diferenca = par["real"] - par["prev"]
    resultado = {
        "n": int(len(par)),
        "periodo_rsi": periodo,
        "rsi_mae": round(float(np.mean(np.abs(diferenca))), 4),
        "rsi_rmse": round(float(np.sqrt(np.mean(diferenca ** 2))), 4),
        "rsi_correlacao": round(float(par["real"].corr(par["prev"])), 4),
    }

    # Concordância de zona: sobrevenda (<30), neutro, sobrecompra (>70).
    def zona(v: pd.Series) -> pd.Series:
        return pd.cut(v, bins=[-np.inf, 30, 70, np.inf], labels=["sobrevenda", "neutro", "sobrecompra"])

    zona_real, zona_prev = zona(par["real"]), zona(par["prev"])
    resultado["acerto_zona"] = round(float((zona_real == zona_prev).mean()), 4)
    resultado["dist_zona_real"] = {str(k): int(v) for k, v in zona_real.value_counts().items()}

    logger.info("RSI: MAE %.2f | correlação %.3f | acerto de zona %.1f%%",
                resultado["rsi_mae"], resultado["rsi_correlacao"],
                100 * resultado["acerto_zona"])
    return resultado


# ==========================================================================================
# §14  PERSISTÊNCIA
# ==========================================================================================

def salvar(pasta: Path, base: str, relatorio: dict, previsoes: pd.DataFrame) -> None:
    """Grava métricas (JSON), previsões (CSV) e um resumo legível (TXT)."""
    pasta.mkdir(parents=True, exist_ok=True)

    caminho_json = pasta / f"{base}_metricas.json"
    with open(caminho_json, "w", encoding="utf-8") as f:
        json.dump(relatorio, f, ensure_ascii=False, indent=2, default=str)

    caminho_csv = pasta / f"{base}_previsoes.csv"
    previsoes.to_csv(caminho_csv, sep="\t", encoding="utf-8", float_format="%.10g")

    caminho_txt = pasta / f"{base}_resumo.txt"
    with open(caminho_txt, "w", encoding="utf-8") as f:
        f.write(formatar_resumo(relatorio))

    logger.info("Salvos: %s | %s | %s",
                caminho_json.name, caminho_csv.name, caminho_txt.name)


def formatar_resumo(r: dict) -> str:
    """Monta o resumo em texto — o arquivo que se lê primeiro."""
    L: list[str] = []
    add = L.append
    add("=" * 72)
    add(f"SARIMAX — {r['simbolo']} {r['timeframe']} — alvo {r['montagem']['coluna_alvo']}")
    add("=" * 72)
    add(f"  {r['receita']['descricao']}")
    add("")
    add(f"  Alvo .............: {r['montagem']['coluna_alvo']}")
    add(f"  Ordem ............: SARIMAX{tuple(r['ordem'])}")
    add(f"  Horizonte ........: {r['montagem']['horizonte']} barra(s)")
    add(f"  Exógenas de preço : {len(r['montagem']['exogenas_preco'])}")
    add(f"  Exógenas calendário: {len(r['montagem']['exogenas_calendario'])}")
    add("")
    add(f"  Estacionariedade .: {r['diagnostico']['veredito']} "
        f"(ADF p={r['diagnostico'].get('adf_pvalor')}, "
        f"KPSS p={r['diagnostico'].get('kpss_pvalor')})")
    add("")
    add("-" * 72)
    add("  DESEMPENHO NO TESTE")
    add("-" * 72)

    cabecalho = f"  {'modelo':<16}{'RMSE':>14}{'MAE':>14}{'MASE':>9}{'direção':>10}"
    add(cabecalho)
    for nome, m in r["metricas"].items():
        if "erro" in m:
            continue
        direcao = m.get("acuracia_direcional")
        texto_dir = f"{direcao:.3f}" if direcao is not None else "—"
        add(f"  {nome:<16}{m['rmse']:>14.8f}{m['mae']:>14.8f}"
            f"{m.get('mase', float('nan')):>9.3f}{texto_dir:>10}")

    principal = r["metricas"].get("sarimax", {})
    if "razao_rmse" in principal:
        add("")
        razao = principal["razao_rmse"]
        veredito = "BATE o random walk" if razao < 1 else "NÃO bate o random walk"
        add(f"  Razão RMSE (sarimax / random walk) = {razao:.4f}  ->  {veredito}")
        if principal.get("dm_pvalor") is not None:
            sig = ("diferença estatisticamente significativa (5%)"
                   if principal.get("dm_significativo_5pct") else "diferença NÃO significativa")
            add(f"  Diebold-Mariano: estat={principal['dm_estatistica']} "
                f"p={principal['dm_pvalor']} -> {sig}")

    if r.get("rsi") and "erro" not in r["rsi"]:
        add("")
        add("-" * 72)
        add("  AVALIAÇÃO POR RSI")
        add("-" * 72)
        add(f"  MAE do RSI .......: {r['rsi']['rsi_mae']:.2f} pontos")
        add(f"  Correlação .......: {r['rsi']['rsi_correlacao']:.3f}")
        add(f"  Acerto de zona ...: {100 * r['rsi']['acerto_zona']:.1f}%")

    add("")
    add("=" * 72)
    return "\n".join(L)


# ==========================================================================================
# §15  ORQUESTRAÇÃO / CLI
# ==========================================================================================

def executar(caminho: Path, cfg: dict, args: argparse.Namespace) -> dict:
    """Pipeline completo para um arquivo, com as colunas que o usuario escolheu."""
    inicio_total = time.time()
    horizonte, escala = args.horizonte, args.escala
    k_fourier = args.fourier if args.fourier is not None else 0
    auto = args.modo_ordem == "auto"
    ordem_fixa = tuple(int(v) for v in args.ordem.split(","))

    receita = {
        "conjunto": args.conjunto, "descricao": "selecao manual",
        "alvo": cfg["alvo"], "alvo_real": cfg["alvo"], "d": cfg["d"],
        "natureza": cfg["natureza"], "exogenas": [],
        "exogenas_reais": cfg["exogenas"], "diferenciar": [],
    }

    logger.info("=" * 72)
    logger.info("SARIMAX — alvo %s | %d exogena(s) | sazonal %s",
                cfg["alvo"], len(cfg["exogenas"]), cfg["sazonal"])
    logger.info("=" * 72)

    df, simbolo, timeframe, conjunto = carregar(caminho)

    y, X, info = montar(df, receita, timeframe, k_fourier, horizonte, escala)
    if len(y) < 100:
        raise ValueError(f"Série curta demais após o aquecimento: {len(y)} barras.")

    janela = df["janela"].reindex(y.index)
    logger.info("Corte pela coluna janela (purga de %d barra(s)):", horizonte)
    cortes = cortes_por_janela(janela, horizonte)
    if len(cortes["teste"]) < 20:
        raise ValueError("Menos de 20 barras de avaliação — confira a coluna janela.")

    y_base, X_base = y.iloc[cortes["base"]], X.iloc[cortes["base"]]
    y_te, X_te = y.iloc[cortes["teste"]], X.iloc[cortes["teste"]]

    # Com escala tratada as exógenas já vêm padronizadas na janela 0; refazer
    # aqui só repetiria a conta. Em escala crua a padronização é necessária,
    # senão a verossimilhança não converge.
    if escala == "cru":
        params = ajustar_escalonador(X_base)
        X_base, X_te = aplicar_escalonador(X_base, params), aplicar_escalonador(X_te, params)
        logger.info("Exógenas padronizadas na janela 0 (escala crua).")
    else:
        params = {"origem": f"colunas T_ ajustadas na janela 0 ({escala})"}

    diagnostico = diagnosticar(y_base, info["coluna_alvo"])
    if diagnostico["veredito"] == "nao_estacionaria" and receita["d"] == 0:
        logger.warning("Alvo não estacionário com d=0 — considere uma receita com d=1.")

    s_saz = SAZONAL_S[timeframe][cfg["sazonal"]] if cfg["sazonal"] != "nenhuma" else 0
    sazonal = (1, 0, 1, s_saz) if s_saz > 0 else (0, 0, 0, 0)
    if s_saz > 0:
        logger.info("Ordem sazonal: %s", sazonal)

    if auto:
        logger.info("Selecionando ordem na subdivisão de validação...")
        ordem = selecionar_ordem(y.iloc[np.concatenate([cortes["treino"], cortes["validacao"]])],
                                 X.iloc[np.concatenate([cortes["treino"], cortes["validacao"]])],
                                 receita["d"])
    else:
        ordem = (ordem_fixa[0], receita["d"], ordem_fixa[2])
        logger.info("Ordem fixa: SARIMAX%s", ordem)

    previsao, ajustado = prever_walk_forward(y_base, X_base, y_te, X_te, ordem, horizonte,
                                             sazonal=sazonal)

    natureza = receita["natureza"]
    rw = baseline_random_walk(y_base, y_te, natureza, horizonte)
    drift = baseline_drift(y_base, y_te, natureza, horizonte)
    media = baseline_media(y_base, y_te, BARRAS_POR_SEMANA.get(timeframe, 20))

    metricas = {
        "sarimax": avaliar(y_te, previsao, y_base, rw, horizonte),
        "random_walk": avaliar(y_te, rw, y_base, None, horizonte),
        "rw_drift": avaliar(y_te, drift, y_base, rw, horizonte),
        "media_movel": avaliar(y_te, media, y_base, rw, horizonte),
    }

    coluna_preco = next((c for c in ("M_fechamento", "M_close") if c in df.columns), None)
    preco_real = df[coluna_preco].reindex(y_te.index) if coluna_preco else None
    rsi_resultado = (avaliar_por_rsi(preco_real, previsao, natureza)
                     if preco_real is not None else {"erro": "coluna de preço M_ ausente"})

    previsoes_df = pd.DataFrame({
        "janela": janela.iloc[cortes["teste"]],
        "real": y_te, "sarimax": previsao, "random_walk": rw,
        "rw_drift": drift, "media_movel": media,
    })
    erro2 = (previsoes_df["real"] - previsoes_df["sarimax"]) ** 2
    por_janela = erro2.groupby(previsoes_df["janela"]).mean().pow(0.5).round(10)

    relatorio = {
        "gerado_por": Path(__file__).name,
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "simbolo": simbolo, "timeframe": timeframe, "conjunto": conjunto,
        "versao": cfg["sazonal"], "escala": escala,
        "receita": receita, "montagem": info, "diagnostico": diagnostico,
        "ordem": list(ordem),
        "escalonamento": params,
        "ajuste": {"aic": round(float(ajustado.aic), 2),
                   "bic": round(float(ajustado.bic), 2),
                   "llf": round(float(ajustado.llf), 2)},
        "tamanhos": {"base": len(y_base), "teste": len(y_te),
                     "janelas": int(janela.max())},
        "metricas": metricas,
        "rmse_por_janela": {str(k): float(v) for k, v in por_janela.items()},
        "rsi": rsi_resultado,
        "versao_metricas": VERSAO_METRICAS,
    }

    pasta_treinos = Path(args.saida) if args.saida else Path(__file__).resolve().parent / "treinos"
    id_treino = proximo_id(pasta_treinos, args.maquina)

    parametros = {
        "id": id_treino, "modelo": "SARIMAX", "variante": cfg["sazonal"],
        "diretorio_dados": cfg["diretorio"], "simbolo": simbolo,
        "timeframe": timeframe, "conjunto": conjunto, "escala": escala,
        "alvo": info["coluna_alvo"], "features": info["exogenas_preco"],
        "ordem": list(ordem), "sazonal": list(sazonal), "horizonte": horizonte,
        "d": receita["d"], "natureza": natureza, "fourier": k_fourier,
        "modo_ordem": args.modo_ordem,
        "janelas": int(janela.max()), "linhas_treino": len(y_base),
        "linhas_avaliacao": len(y_te), "origem": str(caminho),
        "diagnostico": diagnostico, "montagem": info,
        "ajuste": relatorio["ajuste"], "versao_metricas": VERSAO_METRICAS,
    }
    parametros["fingerprint"] = fingerprint(
        {k: v for k, v in parametros.items()
         if k not in ("id", "ajuste", "diagnostico", "montagem")})

    if not args.forcar:
        anterior = procurar_fingerprint(pasta_treinos, parametros["fingerprint"])
        if anterior is not None:
            print(f"\n  ja existe treino com estes parametros: {anterior.get('pasta')} "
                  f"({anterior.get('data')}) RMSE {anterior.get('rmse')}")
            if ler_linha("  rodar de novo? [s/N] ").strip().lower() not in ("s", "sim"):
                return relatorio

    parametros["segundos"] = round(time.time() - inicio_total, 1)
    nome_pasta = f"{id_treino}_{simbolo}_{timeframe}_{conjunto}_{cfg['sazonal']}"

    def gravar_modelo(caminho_base):
        destino = Path(str(caminho_base) + ".pkl")
        ajustado.save(str(destino))
        return destino

    resumo = formatar_resumo(relatorio)
    destino = registrar(pasta_treinos, nome_pasta, parametros,
                        {**relatorio["metricas"], "rmse_por_janela": relatorio["rmse_por_janela"],
                         "rsi": relatorio["rsi"]},
                        previsoes=previsoes_df if cfg["salvar_previsoes"] else None,
                        salvar_modelo=gravar_modelo if cfg["salvar_modelo"] else None,
                        resumo=resumo)
    print("\n" + resumo + "\n")
    logger.info("Treino %s gravado em %s", id_treino, destino)
    return relatorio


# ==========================================================================================
# CATALOGO DE TREINOS
# ==========================================================================================
# Duplicado em cada script de modelo, por decisao de projeto. As colunas e a
# ordem precisam ser IDENTICAS nos quatro, senao a comparacao final nao casa —
# por isso a conferencia de esquema em `registrar`.

def grupo_da_coluna(nome: str) -> str:
    if nome in CONTROLE_COLS:
        return "controle"
    if nome in CALENDARIO:
        return "calendario"
    corpo = nome.split("_", 1)[1] if nome[:2] in ("M_", "C_", "T_") else nome
    if corpo.startswith("sp_"):
        return "sp500"
    if corpo.startswith("sazonal_"):
        return "sazonal"
    return "base"


def agrupar(colunas):
    saida: dict[str, list[str]] = {}
    for c in colunas:
        saida.setdefault(grupo_da_coluna(c), []).append(c)
    return saida


def proximo_id(pasta_treinos: Path, prefixo: str = "") -> str:
    """Maior ID gravado na pasta, mais um.

    Varre as pastas em vez de guardar contador: duas maquinas que sincronizam
    a pasta continuam a mesma sequencia, sem estado escondido.
    """
    if not pasta_treinos.exists():
        return f"{prefixo}0001"
    padrao = re.compile(rf"^{re.escape(prefixo)}(\d{{4}})_")
    numeros = [int(m.group(1)) for d in pasta_treinos.iterdir() if d.is_dir()
               for m in [padrao.match(d.name)] if m]
    return f"{prefixo}{max(numeros, default=0) + 1:04d}"


def fingerprint(parametros: dict) -> str:
    texto = json.dumps(parametros, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(texto.encode("utf-8")).hexdigest()[:8]


def procurar_fingerprint(pasta_treinos: Path, fp: str):
    arquivo = pasta_treinos / "catalogo.csv"
    if not arquivo.exists():
        return None
    try:
        cat = pd.read_csv(arquivo, sep="\t", dtype=str)
    except Exception:
        return None
    achadas = cat[cat.get("fingerprint", pd.Series(dtype=str)) == fp]
    return achadas.iloc[-1].to_dict() if len(achadas) else None


def ambiente() -> dict:
    info = {
        "maquina": socket.gethostname(),
        "sistema": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "executado_em": datetime.now().isoformat(timespec="seconds"),
        "bibliotecas": {},
    }
    for nome in ("numpy", "pandas", "statsmodels"):
        try:
            info["bibliotecas"][nome] = getattr(__import__(nome), "__version__", "?")
        except Exception:
            pass
    return info



def migrar_catalogo(arquivo) -> bool:
    """Deixa o catalogo com o cabecalho atual. Devolve se precisa de cabecalho.

    A versao antiga so avisava que o esquema divergia e escrevia por cima,
    desalinhando as colunas sem ninguem notar.
    """
    from pathlib import Path as _P
    arquivo = _P(arquivo)
    if not arquivo.exists():
        return True
    atual = pd.read_csv(arquivo, sep="\t", nrows=0).columns.tolist()
    if atual == COLUNAS_CATALOGO:
        return False
    antigo = pd.read_csv(arquivo, sep="\t", dtype=str)
    copia = arquivo.with_name(f"{arquivo.stem}_antes_v{VERSAO_CATALOGO}.csv")
    if not copia.exists():
        antigo.to_csv(copia, sep="\t", index=False, encoding="utf-8")
    for coluna in COLUNAS_CATALOGO:
        if coluna not in antigo.columns:
            antigo[coluna] = PADRAO_COLUNA_NOVA.get(coluna, "")
    if "series" in antigo.columns and "simbolo" in antigo.columns:
        vazio = antigo["series"].isna() | (antigo["series"] == "")
        antigo.loc[vazio, "series"] = antigo.loc[vazio, "simbolo"]
    antigo[COLUNAS_CATALOGO].to_csv(arquivo, sep="\t", index=False, encoding="utf-8")
    print(f"  catalogo migrado para a versao {VERSAO_CATALOGO}"
          f" ({len(antigo)} linha(s)); copia do anterior em {copia.name}")
    return False


def registrar(pasta_treinos: Path, nome_pasta: str, parametros: dict, metricas: dict,
              previsoes=None, salvar_modelo=None, resumo: str = "") -> Path:
    destino = pasta_treinos / nome_pasta
    destino.mkdir(parents=True, exist_ok=True)

    for arquivo, dado in (("parametros.json", parametros), ("metricas.json", metricas),
                          ("ambiente.json", ambiente())):
        with open(destino / arquivo, "w", encoding="utf-8") as f:
            json.dump(dado, f, ensure_ascii=False, indent=2, default=str)
    if resumo:
        (destino / "resumo.txt").write_text(resumo, encoding="utf-8")

    salvou_prev = previsoes is not None
    if salvou_prev:
        previsoes.to_csv(destino / "previsoes.csv", sep="\t", encoding="utf-8",
                         float_format="%.10g")

    arquivo_modelo = ""
    if salvar_modelo is not None:
        try:
            caminho = salvar_modelo(destino / "modelo")
            arquivo_modelo = Path(caminho).name if caminho else ""
        except Exception as e:
            logger.warning("nao consegui salvar o modelo: %s: %s", type(e).__name__, e)

    m = metricas.get("sarimax", metricas)
    linha = {
        "id": parametros.get("id", ""), "data": ambiente()["executado_em"],
        "maquina": socket.gethostname(), "modelo": "SARIMAX",
        "variante": parametros.get("variante", ""),
        "diretorio_dados": parametros.get("diretorio_dados", ""),
        "simbolo": parametros.get("simbolo", ""),
        "timeframe": parametros.get("timeframe", ""),
        "conjunto": parametros.get("conjunto", ""),
        "escala": parametros.get("escala", ""), "alvo": parametros.get("alvo", ""),
        "n_features": len(parametros.get("features", [])),
        "features": ",".join(parametros.get("features", [])),
        "ordem": str(parametros.get("ordem", "")),
        "sazonal": str(parametros.get("sazonal", "")),
        "rmse": m.get("rmse", ""), "mae": m.get("mae", ""), "mase": m.get("mase", ""),
        # O V1 nomeia razao_rmse e dm_pvalor; os scripts neurais usam
        # razao_rmse_naive e dm_p_valor. O catalogo aceita os dois nomes para
        # que a coluna signifique a mesma coisa nos quatro modelos.
        "razao_naive": m.get("razao_rmse", m.get("razao_rmse_naive", "")),
        "dm_p": m.get("dm_pvalor", m.get("dm_p_valor", "")),
        "acuracia_direcional": m.get("acuracia_direcional", ""),
        "janelas": parametros.get("janelas", ""),
        "linhas_treino": parametros.get("linhas_treino", ""),
        "linhas_avaliacao": parametros.get("linhas_avaliacao", ""),
        "segundos": parametros.get("segundos", ""),
        "previsoes_salvas": int(salvou_prev), "modelo_salvo": arquivo_modelo,
        "fingerprint": parametros.get("fingerprint", ""), "pasta": nome_pasta,
        "modo": "separado", "n_series": 1,
        "series": str(parametros.get("simbolo", "")), "agregado": 0,
        "versao_catalogo": VERSAO_CATALOGO,
    }

    arquivo = pasta_treinos / "catalogo.csv"
    cabecalho = migrar_catalogo(arquivo)
    pd.DataFrame([linha], columns=COLUNAS_CATALOGO).to_csv(
        arquivo, sep="\t", index=False, encoding="utf-8", mode="a", header=cabecalho)
    return destino


def localizar(raiz: Path, timeframe: str, conjunto: str) -> list[Path]:
    subpasta, sufixo = CONJUNTOS[conjunto]
    pasta = Path(raiz) / TF_PASTA[timeframe] / subpasta
    if not pasta.exists():
        sys.exit(f"Pasta não encontrada: {pasta}\nRode o script de tratamento antes.")
    arquivos = sorted(pasta.glob(f"*_{timeframe}_{sufixo}.csv"))
    if not arquivos:
        sys.exit(f"Nenhum arquivo *_{timeframe}_{sufixo}.csv em {pasta}")
    return arquivos


def simbolo_de(caminho: Path, timeframe: str, conjunto: str) -> str:
    return caminho.stem.replace(f"_{timeframe}_{CONJUNTOS[conjunto][1]}", "")


def menu(titulo: str, opcoes: list[tuple[str, str]]) -> str:
    print(f"\n [{titulo}]")
    for i, (rotulo, _) in enumerate(opcoes, 1):
        print(f"       {i}) {rotulo}")
    while True:
        r = ler_linha("     > ").strip()
        if r.isdigit() and 1 <= int(r) <= len(opcoes):
            return opcoes[int(r) - 1][1]
        print("     opção inválida.")


def ler_linha(prompt=""):
    """input() que sobrevive a console com encoding errado.

    No PyCharm do Windows, colar texto pode entregar bytes UTF-16 com BOM
    (FF FE). O decodificador padrao espera UTF-8, levanta UnicodeDecodeError e
    derruba o script — e o processo ainda fica pendurado por causa das threads
    do runtime Fortran que vem com o scipy.
    """
    while True:
        try:
            texto = input(prompt)
        except UnicodeDecodeError:
            print("\n  (nao consegui ler o que foi digitado — provavelmente o "
                  "console mandou UTF-16.")
            print("   Digite em vez de colar, ou defina PYTHONIOENCODING=utf-8.)")
            continue
        except EOFError:
            sys.exit("\nEntrada encerrada.")
        # BOM, nulos e os "?" que sobram quando o console manda UTF-16
        for lixo in ("\ufeff", "\x00", "\ufffd"):
            texto = texto.replace(lixo, "")
        return texto.strip()


def menu_multiplo(titulo, opcoes):
    """Aceita indice ou o proprio nome, varios separados por virgula."""
    validos = {v for _, v in opcoes}
    print(f"\n [{titulo}]")
    for k, (rotulo, _) in enumerate(opcoes, 1):
        print(f"       {k}) {rotulo}")
    while True:
        r = ler_linha("     > ").strip()
        escolhidos, erro = [], None
        for parte in [x.strip() for x in r.split(",")]:
            if parte in validos:
                escolhidos.append(parte)
            elif parte.isdigit() and 1 <= int(parte) <= len(opcoes):
                escolhidos.append(opcoes[int(parte) - 1][1])
            else:
                erro = parte
                break
        if erro is not None or not escolhidos:
            print(f"     nao reconheci {erro!r}.")
            continue
        return list(dict.fromkeys(escolhidos))


def inventario_tratado(pasta):
    """Quais conjuntos ja foram gerados aqui, e em quais timeframes.

    O menu precisa disso: a pasta crua existir nao significa que o 02 ou o 03
    ja rodaram ali. Sem essa checagem o usuario escolhe tres opcoes e so no
    fim descobre que nao ha dado tratado.
    """
    achado = {}
    for conj, (subpasta, sufixo) in CONJUNTOS_PASTA.items():
        tfs = [tf for tf, nome in TF_PASTA.items()
               if any((pasta / nome / subpasta).glob(f"*_{tf}_{sufixo}.csv"))]
        if tfs:
            achado[conj] = tfs
    return achado


def escolher_diretorio(raiz_dados):
    """Lista os diretorios de dados, com o periodo e o que ja foi tratado."""
    opcoes, inventarios = [], {}
    for nome in ("Moedas", "Moedas_Lote", "Moedas_Agregado"):
        pasta = Path(raiz_dados) / nome
        if not pasta.exists():
            continue
        amostra = next(iter(sorted(pasta.glob("*/*.csv"))), None)
        periodo = ""
        if amostra is not None:
            try:
                t = pd.read_csv(amostra, sep="\t", usecols=["time"],
                                parse_dates=["time"])["time"]
                periodo = f"{t.min().date()} -> {t.max().date()}"
            except Exception:
                pass
        inv = inventario_tratado(pasta)
        inventarios[nome] = inv
        tratado = (", ".join(f"{c} ({len(tfs)} tf)" for c, tfs in sorted(inv.items()))
                   if inv else "SEM dados tratados")
        opcoes.append((f"{nome:<18}{periodo:<26}tratado: {tratado}", nome))

    if not opcoes:
        sys.exit(f"Nenhum diretorio de dados em {raiz_dados}")
    if len(opcoes) == 1:
        escolha = opcoes[0][1]
        print(f"\n [Diretorio dos dados] {escolha} (unico disponivel)")
    else:
        escolha = menu("Diretorio dos dados", opcoes)

    if not inventarios.get(escolha):
        sys.exit(
            f"\n{escolha} nao tem dados tratados. Gere primeiro:\n"
            f'    python Tratamento\\02_dataset_base.py --raiz "{Path(raiz_dados) / escolha}"\n'
            f'    python Tratamento\\03_dataset_tecnico.py --raiz "{Path(raiz_dados) / escolha}"')
    return escolha, inventarios[escolha]


def inferir_alvo(coluna: str) -> tuple[str, int]:
    """(natureza, d sugerido) a partir do nome da coluna alvo."""
    if "log_return" in coluna or "retorno" in coluna:
        return "retorno", 0
    if coluna in ("M_fechamento", "M_close"):
        return "nivel", 1
    return "nivel", 0


def pedir_quantidade(disponivel: int) -> int:
    """Quantas exogenas usar. Quem decide e o usuario, dentro do teto do modelo."""
    teto = min(MAX_EXOGENAS, disponivel)
    print(EXPLICACAO)
    print(f"\n  disponiveis neste arquivo: {disponivel}")
    print(f"  este modelo aceita de {MIN_EXOGENAS} a {MAX_EXOGENAS}"
          + (f" (limitado a {teto} pelo arquivo)" if teto < MAX_EXOGENAS else ""))
    while True:
        r = ler_linha(f"\n  quantas exogenas voce quer usar? [{MIN_EXOGENAS}-{teto}] ").strip()
        if not r.isdigit():
            print("  informe um numero.")
            continue
        n = int(r)
        if n > MAX_EXOGENAS:
            print(f"  o SARIMAX nao aceita mais de {MAX_EXOGENAS} exogenas neste script.")
        elif n > disponivel:
            print(f"  so ha {disponivel} colunas disponiveis.")
        elif n < MIN_EXOGENAS:
            print(f"  minimo {MIN_EXOGENAS}.")
        else:
            return n


def escolher_colunas(disponiveis: list[str], quantidade: int) -> list[str]:
    """Lista por grupo e exige exatamente `quantidade` escolhas."""
    if quantidade == 0:
        print("  0 exogenas: ARIMA puro.")
        return []

    grupos = agrupar(disponiveis)
    ordem = [g for g in ("base", "calendario", "sp500", "sazonal") if g in grupos]
    indice: dict[str, str] = {}
    n = 0
    print()
    for g in ordem:
        print(f"  grupo {g}")
        for c in grupos[g]:
            n += 1
            indice[str(n)] = c
            indice[c] = c
            print(f"    {n:>3}) {c}")
    print(f"\n  aceita indice, nome ou grupo ({', '.join(ordem)})")

    while True:
        r = ler_linha(f"  escolha {quantidade}: ").strip()
        escolhidos, erro = [], None
        for parte in [x.strip() for x in r.split(",")]:
            if parte in grupos:
                escolhidos.extend(grupos[parte])
            elif parte in indice:
                escolhidos.append(indice[parte])
            else:
                erro = parte
                break
        escolhidos = list(dict.fromkeys(escolhidos))
        if erro is not None:
            print(f"  nao reconheci {erro!r}.")
        elif len(escolhidos) != quantidade:
            print(f"  voce escolheu {len(escolhidos)}, precisa de {quantidade}.")
        else:
            print(f"  selecionado: {', '.join(escolhidos)}")
            return escolhidos


def colunas_candidatas(df: pd.DataFrame, escala: str, alvo: str) -> list[str]:
    """Exogenas possiveis: a escala pedida, mais as que ja nascem limitadas."""
    fora = CONTROLE_COLS | {alvo}
    sufixo = f"_{escala}"
    saida = []
    for c in df.columns:
        if c in fora or c.startswith("M_") or "_" not in c:
            continue
        if c.startswith("T_"):
            if escala != "cru" and c.endswith(sufixo):
                saida.append(c)
        elif escala == "cru" or f"T_{c.split('_', 1)[1]}{sufixo}" not in df.columns:
            saida.append(c)
    return saida


def perguntar(args: argparse.Namespace, raiz_dados: Path) -> dict:
    print("\n" + "=" * 58 + "\n  SARIMAX — treino\n" + "=" * 58)

    if args.diretorio:
        diretorio = args.diretorio
        inventario = inventario_tratado(Path(raiz_dados) / diretorio)
        if not inventario:
            sys.exit(f"{diretorio} nao tem dados tratados. Rode o 02 e o 03 apontando "
                     f'--raiz "{Path(raiz_dados) / diretorio}" antes.')
    else:
        diretorio, inventario = escolher_diretorio(raiz_dados)
    raiz = raiz_dados / diretorio


    # Conjunto ANTES do timeframe: so o conjunto escolhido diz quais
    # timeframes tem dado tratado nesta pasta.
    rotulos = {"02": "02_base     — suas colunas",
               "03": "03_tecnico  — colunas sugeridas"}
    if args.conjunto:
        if args.conjunto not in inventario:
            sys.exit(f"{diretorio} nao tem o conjunto {args.conjunto} tratado. "
                     f"Disponivel: {', '.join(sorted(inventario)) or 'nenhum'}")
    else:
        args.conjunto = menu("Conjunto de dados", [
            (f"{rotulos[c]}   ({len(inventario[c])} timeframe(s))", c)
            for c in sorted(inventario)])

    if not args.timeframe:
        args.timeframe = menu("Timeframe", [(t, t) for t in inventario[args.conjunto]])
    elif args.timeframe not in inventario[args.conjunto]:
        sys.exit(f"{diretorio}/{args.conjunto}: {args.timeframe} nao tratado. "
                 f"Disponivel: {', '.join(inventario[args.conjunto])}")

    arquivos = localizar(raiz, args.timeframe, args.conjunto)
    if not args.moeda:
        opcoes = [(simbolo_de(a, args.timeframe, args.conjunto),
                   simbolo_de(a, args.timeframe, args.conjunto)) for a in arquivos]
        opcoes.append(("todas", "__todas__"))
        escolha = menu("Moeda", opcoes)
        args.moeda = None if escolha == "__todas__" else escolha

    if not args.escala:
        args.escala = menu("Escala das exógenas", [
            ("z-score", "zscore"), ("MinMax", "minmax"), ("crua (M_/C_)", "cru")])

    amostra = pd.read_csv(arquivos[0], sep="\t", nrows=5)
    alvos = [c for c in amostra.columns
             if c.startswith(("M_", "C_")) and grupo_da_coluna(c) in ("base",)
             and not c.startswith(("M_sp", "C_sp"))]
    alvo = args.alvo or menu("Coluna alvo (o que prever)", [(c, c) for c in alvos])
    natureza, d_sugerido = inferir_alvo(alvo)
    print(f"     natureza: {natureza} | d sugerido: {d_sugerido}")

    candidatas = colunas_candidatas(amostra, args.escala, alvo)
    if args.exogenas:
        exogenas = [c.strip() for c in args.exogenas.split(",") if c.strip()]
        # Barra antes de perguntar qualquer outra coisa: nao faz sentido
        # coletar o resto das respostas para morrer no fim.
        if len(exogenas) > MAX_EXOGENAS:
            sys.exit(f"{len(exogenas)} exogenas pedidas; o SARIMAX neste script "
                     f"aceita no maximo {MAX_EXOGENAS}.")
        ausentes = [c for c in exogenas if c not in amostra.columns]
        if ausentes:
            sys.exit(f"Colunas inexistentes no arquivo: {', '.join(ausentes)}")
    else:
        exogenas = escolher_colunas(candidatas, pedir_quantidade(len(candidatas)))

    if not args.modo_ordem:
        args.modo_ordem = menu("Ordem (p,d,q)", [
            ("fixa — usa --ordem", "fixa"),
            ("grade automatica por AIC", "auto")])

    # Em D1 ha uma barra por dia: o ciclo diario nao e observavel e s=0.
    # Oferecer a opcao so para ela virar (0,0,0,0) em silencio seria pior.
    opcoes_saz = [("nenhuma", "nenhuma")]
    for nome in ("diaria", "semanal"):
        s_opt = SAZONAL_S[args.timeframe][nome]
        if s_opt > 0:
            opcoes_saz.append((f"{nome:<8} (s={s_opt})", nome))
    sazonal = args.sazonal or (menu("Componente sazonal", opcoes_saz)
                               if len(opcoes_saz) > 1 else "nenhuma")
    if sazonal != "nenhuma" and SAZONAL_S[args.timeframe][sazonal] == 0:
        sys.exit(f"Sazonal '{sazonal}' nao existe em {args.timeframe} "
                 f"(ciclo nao observavel neste timeframe).")

    salvar_prev = args.salvar_previsoes
    if salvar_prev is None:
        print("\n [Salvar previsoes]")
        print("       o previsoes.csv permite reanalisar residuo depois;")
        print("       sem ele so ficam as metricas e o RMSE por janela.")
        salvar_prev = ler_linha("     salvar previsoes? [S/n] ").strip().lower() not in ("n", "nao")

    salvar_mod = args.salvar_modelo
    if salvar_mod is None:
        salvar_mod = ler_linha("     salvar o modelo ajustado (.pkl)? [S/n] ").strip().lower() \
            not in ("n", "nao")

    return {"diretorio": diretorio, "raiz": raiz, "arquivos": arquivos, "alvo": alvo,
            "natureza": natureza, "d": d_sugerido, "exogenas": exogenas,
            "sazonal": sazonal, "salvar_previsoes": salvar_prev,
            "salvar_modelo": salvar_mod}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="SARIMAX sobre os datasets _02_base e _03_tecnico.")
    p.add_argument("--raiz", default=None, help="Pasta Dados/ (contem Moedas, Moedas_Lote...)")
    p.add_argument("--diretorio", default=None,
                   choices=("Moedas", "Moedas_Lote", "Moedas_Agregado"))
    p.add_argument("--timeframe", default=None, choices=sorted(TF_PASTA))
    p.add_argument("--conjunto", default=None, choices=sorted(CONJUNTOS))
    p.add_argument("--moeda", default=None)
    p.add_argument("--escala", default=None, choices=("zscore", "minmax", "cru"))
    p.add_argument("--alvo", default=None, help="Coluna a prever.")
    p.add_argument("--exogenas", default=None,
                   help=f"Lista separada por virgula, no maximo {MAX_EXOGENAS}.")
    p.add_argument("--sazonal", default=None, choices=("nenhuma", "diaria", "semanal"))
    p.add_argument("--modo-ordem", dest="modo_ordem", default=None, choices=("fixa", "auto"))
    p.add_argument("--ordem", default="1,0,1")
    p.add_argument("--horizonte", type=int, default=1)
    p.add_argument("--fourier", type=int, default=None)
    p.add_argument("--maquina", default="", help="Prefixo do ID, para nao colidir entre maquinas.")
    p.add_argument("--salvar-previsoes", dest="salvar_previsoes", default=None,
                   action=argparse.BooleanOptionalAction)
    p.add_argument("--salvar-modelo", dest="salvar_modelo", default=None,
                   action=argparse.BooleanOptionalAction)
    p.add_argument("--forcar", action="store_true", help="Nao pergunta se o treino ja existe.")
    p.add_argument("--saida", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    raiz_dados = Path(args.raiz) if args.raiz else (
        Path(getattr(cfg, "RAIZ_MOEDAS", ".")).parent if cfg else None)
    if raiz_dados is None or not Path(raiz_dados).exists():
        sys.exit("Informe --raiz apontando para a pasta Dados/.")

    cfg_treino = perguntar(args, Path(raiz_dados))
    arquivos = cfg_treino["arquivos"]

    if len(cfg_treino["exogenas"]) > MAX_EXOGENAS:
        sys.exit(f"{len(cfg_treino['exogenas'])} exogenas: o limite deste script "
                 f"e {MAX_EXOGENAS}.")

    if args.moeda:
        arquivos = [a for a in arquivos
                    if simbolo_de(a, args.timeframe, args.conjunto) == args.moeda.upper()]
        if not arquivos:
            sys.exit(f"Moeda '{args.moeda}' nao encontrada neste timeframe.")

    if args.horizonte > 1:
        logger.warning("Horizonte > 1: confirme que as exogenas sao conhecidas no futuro.")

    ok = erro = 0
    for caminho in arquivos:
        try:
            executar(caminho, cfg_treino, args)
            ok += 1
        except Exception as e:
            logger.error("%s: %s — %s", caminho.name, type(e).__name__, e)
            erro += 1

    destino = Path(args.saida) if args.saida else Path(__file__).resolve().parent / "treinos"
    print(f"\n{ok} treino(s) concluido(s), {erro} falha(s). Catalogo: {destino / 'catalogo.csv'}")


if __name__ == "__main__":
    # os._exit em vez de sair normalmente: o runtime Fortran que vem com o
    # scipy deixa threads nao-daemon vivas e o processo fica pendurado depois
    # que main() ja terminou (ou morreu).
    codigo = 0
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrompido.")
        codigo = 130
    except SystemExit as e:
        codigo = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        if e.code not in (None, 0):
            print(e.code)
    except Exception:
        import traceback
        traceback.print_exc()
        codigo = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(codigo)
