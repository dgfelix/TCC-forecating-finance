# -*- coding: utf-8 -*-
"""
1_tratamento.py

Tratamento de dados de candles — SEM visualização.

Entrada:  CSV de candles, em qualquer um dos dois formatos usados no projeto
          (exportação do terminal MT5 ou coleta via API MetaTrader5).
Saída:    CSV tratado (sep=tab, utf-8) + relatório de qualidade em JSON.

Este script é determinístico e não plota nada. Toda a visualização está em
`2_visualizacao.py`, que consome a saída daqui.

Organização interna (seções numeradas, na ordem de execução):

    §1  CONFIGURAÇÃO
    §2  ADAPTADORES DE ENTRADA   — normalizam qualquer fonte para um contrato único
    §3  VALIDAÇÃO E QUALIDADE    — nulos, duplicatas, gaps, ordenação, OHLC coerente
    §4  LIMPEZA                  — deduplicação, ordenação, fuso horário
    §5  INDICADORES DE PREÇO     — retornos, médias, volatilidade, RSI, MAExpiqCD, BB, ATR
    §6  FEATURES DE CALENDÁRIO   — hora/dia cíclicos e sessões de mercado
    §7  TRANSFORMAÇÕES COM FIT   — escalonamento/Box-Cox (NÃO usados no pipeline, ver §7)
    §8  PERSISTÊNCIA             — gravação do CSV tratado e do relatório
    §9  ORQUESTRAÇÃO / CLI

Uso:
    python 1_tratamento.py --entrada "...\\EURUSD_M5.csv"
    python 1_tratamento.py --entrada "...\\EURUSD_M5.csv" --simbolo EURUSD --timeframe M5
    python 1_tratamento.py --entrada "...\\EURUSD_M5.csv" --fuso-origem "Etc/GMT-3"
    python 1_tratamento.py --entrada "pasta\\com\\varios" --lote

"""

from __future__ import annotations

import os
import sys
import json
import logging
import argparse
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

# config.py fica ao lado deste arquivo e concentra tudo que se ajusta com
# frequência: caminhos, pares, timeframes, perfis de coluna e janelas.
# Sem ele o script continua funcionando, com os padrões definidos abaixo.
try:
    import config as cfg
except ImportError:
    cfg = None


# ==========================================================================================
# 1  CONFIGURAÇÃO
# ==========================================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("tratamento")

# Contrato canônico de saída: toda fonte é normalizada para estas colunas.
COLUNAS_CANONICAS: tuple[str, ...] = (
    "time", "symbol", "timeframe",
    "open", "high", "low", "close",
    "tick_volume", "spread", "real_volume",
)

# Minutos por timeframe — usado para inferir o timeframe e medir gaps.
MINUTOS_POR_TF: dict[str, int] = {
    "M1": 1, "M5": 5, "M15": 15, "M30": 30,
    "H1": 60, "H4": 240, "D1": 1440,
}

# Janelas padrão dos indicadores. Alteráveis via CLI.
JANELA_MM_CURTA: int = 12
JANELA_MM_LONGA: int = 50
JANELA_RSI: int = 14
JANELA_ATR: int = 14
JANELA_BB: int = 20
DESVIOS_BB: float = 2.0
MACD_RAPIDA, MACD_LENTA, MACD_SINAL = 12, 26, 9

# ------------------------------------------------------------------------------------------
# BLOCOS DE COLUNA
# ------------------------------------------------------------------------------------------
# Toda coluna gerada pertence a exatamente um bloco, e a saída sai sempre nesta
# ordem: primeiro o dado que veio da corretora, depois o tempo tratado, depois os
# indicadores derivados.

COLUNAS_MASTER: tuple[str, ...] = (
    "time", "symbol", "timeframe",
    "open", "high", "low", "close", "tick_volume", "spread", "real_volume",
)

COLUNAS_TEMPORAL_EXATAS: frozenset[str] = frozenset({
    "hora", "minuto", "dia_semana", "dia", "mes", "trimestre",
    "fim_de_mes", "fim_de_trimestre",
    "sobreposicao_londres_ny", "sessoes_abertas", "fracao_semana",
})
PREFIXOS_TEMPORAL: tuple[str, ...] = ("hora_", "diasemana_", "mes_", "sessao_")

# Nunca entra em perfil nenhum: em câmbio o volume real vem sempre zerado,
# porque o mercado é OTC e não existe volume centralizado a reportar.
COLUNAS_SEMPRE_FORA: frozenset[str] = frozenset({"real_volume"})

# Perfil usado quando config.py não está disponível.
PERFIL_PADRAO_EMBUTIDO: dict[str, dict[str, list[str]]] = {
    "completo": {"master": [], "temporal": [], "outros": []},
}

# Nome da pasta de timeframe -> código canônico. Aceita as duas grafias que o
# projeto usa (2_TimeFrame_Data.py grava "4h"; Force_Download.py grava "H4").
PASTA_PARA_TIMEFRAME: dict[str, str] = {
    "1min": "M1", "m1": "M1", "5min": "M5", "m5": "M5",
    "15min": "M15", "m15": "M15", "30min": "M30", "m30": "M30",
    "1h": "H1", "h1": "H1", "4h": "H4", "h4": "H4",
    "1d": "D1", "d1": "D1", "daily": "D1", "diario": "D1",
}

# Sessões de mercado em horas UTC (início inclusivo, fim exclusivo).
# Aproximação de horário padrão; não acompanha horário de verão.
SESSOES_UTC: dict[str, tuple[int, int]] = {
    "sydney": (21, 6),
    "toquio": (0, 9),
    "londres": (7, 16),
    "ny": (12, 21),
}


# ==========================================================================================
# 2  ADAPTADORES DE ENTRADA
# ==========================================================================================
# O projeto tem duas origens de candles, com esquemas incompatíveis:
#
#   (a) Exportação do TERMINAL MT5  ->  <DATE> <TIME> <OPEN> <HIGH> <LOW> <CLOSE>
#                                        <TICKVOL> <VOL> <SPREAD>      (maiúsculas,
#                                        data e hora separadas, formato AAAA.MM.DD)
#
#   (b) Coleta via API MetaTrader5 ->   time open high low close
#                                        tick_volume spread real_volume  (minúsculas,
#                                        datetime único)
#
# Cada adaptador devolve exatamente COLUNAS_CANONICAS. A partir daqui, nenhuma
# outra função do projeto precisa saber de onde o dado veio.
# ==========================================================================================

def _ler_csv_bruto(caminho: Path) -> pd.DataFrame:
    """Lê o CSV tentando tab e depois vírgula, e normaliza o cabeçalho."""
    for separador in ("\t", ",", ";"):
        try:
            df = pd.read_csv(caminho, sep=separador, encoding="utf-8")
        except Exception:
            continue
        if df.shape[1] > 1:
            # Remove os sinais < > da exportação do terminal e espaços sobrando.
            df.columns = (
                df.columns.astype(str)
                .str.replace("<", "", regex=False)
                .str.replace(">", "", regex=False)
                .str.strip()
            )
            logger.info("Lido com separador %r | %d linhas x %d colunas",
                        separador, len(df), df.shape[1])
            return df
    raise ValueError(f"Não foi possível interpretar o CSV: {caminho}")


def detectar_formato(df: pd.DataFrame) -> str:
    """Identifica a origem pelo conjunto de colunas: 'terminal' ou 'api'."""
    colunas = {c.upper() for c in df.columns}
    if "DATE" in colunas and {"OPEN", "HIGH", "LOW", "CLOSE"} <= colunas:
        return "terminal"
    if "TIME" in colunas and {"OPEN", "HIGH", "LOW", "CLOSE"} <= colunas:
        # 'time' minúsculo + OHLC minúsculo é a assinatura da API.
        if "time" in df.columns and "open" in df.columns:
            return "api"
        return "terminal"
    raise ValueError(
        f"Formato não reconhecido. Colunas encontradas: {list(df.columns)}"
    )


def adaptar_terminal(df: pd.DataFrame) -> pd.DataFrame:
    """Exportação do terminal MT5 -> contrato canônico.

    Em exportações diárias (D1) o terminal omite a coluna TIME; nesse caso a
    hora é assumida como 00:00:00.
    """
    d = df.copy()
    d.columns = [c.upper() for c in d.columns]

    if "TIME" in d.columns:
        bruto = d["DATE"].astype(str).str.strip() + " " + d["TIME"].astype(str).str.strip()
        tempo = pd.to_datetime(bruto, format="%Y.%m.%d %H:%M:%S", errors="coerce")
    else:
        tempo = pd.to_datetime(d["DATE"].astype(str).str.strip(),
                               format="%Y.%m.%d", errors="coerce")

    saida = pd.DataFrame({
        "time": tempo,
        "open": pd.to_numeric(d["OPEN"], errors="coerce"),
        "high": pd.to_numeric(d["HIGH"], errors="coerce"),
        "low": pd.to_numeric(d["LOW"], errors="coerce"),
        "close": pd.to_numeric(d["CLOSE"], errors="coerce"),
        "tick_volume": pd.to_numeric(d.get("TICKVOL", np.nan), errors="coerce"),
        "spread": pd.to_numeric(d.get("SPREAD", np.nan), errors="coerce"),
        "real_volume": pd.to_numeric(d.get("VOL", np.nan), errors="coerce"),
    })
    logger.info("Adaptador: terminal MT5")
    return saida


def adaptar_api(df: pd.DataFrame) -> pd.DataFrame:
    """Coleta via API MetaTrader5 -> contrato canônico."""
    d = df.copy()

    # A API grava 'time' já como datetime; se vier como epoch (int), converte.
    if pd.api.types.is_numeric_dtype(d["time"]):
        tempo = pd.to_datetime(d["time"], unit="s", errors="coerce")
    else:
        tempo = pd.to_datetime(d["time"], errors="coerce")

    saida = pd.DataFrame({
        "time": tempo,
        "open": pd.to_numeric(d["open"], errors="coerce"),
        "high": pd.to_numeric(d["high"], errors="coerce"),
        "low": pd.to_numeric(d["low"], errors="coerce"),
        "close": pd.to_numeric(d["close"], errors="coerce"),
        "tick_volume": pd.to_numeric(d.get("tick_volume", np.nan), errors="coerce"),
        "spread": pd.to_numeric(d.get("spread", np.nan), errors="coerce"),
        "real_volume": pd.to_numeric(d.get("real_volume", np.nan), errors="coerce"),
    })
    logger.info("Adaptador: API MetaTrader5")
    return saida


def inferir_metadados(caminho: Path, df: pd.DataFrame,
                      simbolo: Optional[str], timeframe: Optional[str]) -> tuple[str, str]:
    """Deduz símbolo e timeframe do nome do arquivo e do espaçamento das barras.

    O nome do arquivo é apenas uma pista; o timeframe é confirmado pela mediana
    das diferenças entre barras consecutivas, que é o dado real.
    """
    nome = caminho.stem.upper().replace("-", "_")

    if simbolo is None:
        # Remove os sufixos de timeframe do fim do nome e fica com o resto.
        # A regra anterior exigia nome puramente alfabético de 6+ letras, o que
        # funcionava para os pares de moeda e quebrava em símbolos com dígito:
        # "SP500_4h" virava o símbolo "SP500_4H" inteiro.
        partes = [x for x in nome.split("_") if x]
        while len(partes) > 1 and partes[-1].lower() in PASTA_PARA_TIMEFRAME:
            partes.pop()
        simbolo = "_".join(partes) if partes else nome

    if timeframe is None:
        if len(df) > 2:
            mediana_min = df["time"].diff().dt.total_seconds().median() / 60.0
            # Escolhe o timeframe conhecido mais próximo da mediana observada.
            timeframe = min(MINUTOS_POR_TF, key=lambda k: abs(MINUTOS_POR_TF[k] - mediana_min))
            logger.info("Timeframe inferido pelo espaçamento: %s (mediana %.1f min)",
                        timeframe, mediana_min)
        else:
            timeframe = "DESCONHECIDO"

    return simbolo, timeframe


def carregar(caminho: Path, simbolo: Optional[str] = None,
             timeframe: Optional[str] = None) -> pd.DataFrame:
    """Ponto de entrada único: caminho -> DataFrame no contrato canônico."""
    bruto = _ler_csv_bruto(caminho)
    formato = detectar_formato(bruto)
    df = adaptar_terminal(bruto) if formato == "terminal" else adaptar_api(bruto)

    df = df.dropna(subset=["time"]).reset_index(drop=True)
    df = df.sort_values("time").reset_index(drop=True)

    simbolo, timeframe = inferir_metadados(caminho, df, simbolo, timeframe)
    df["symbol"] = simbolo
    df["timeframe"] = timeframe

    df = df[list(COLUNAS_CANONICAS)]
    logger.info("Carregado: %s %s | %d barras | %s -> %s",
                simbolo, timeframe, len(df),
                df["time"].min(), df["time"].max())
    return df


# ==========================================================================================
# §3  VALIDAÇÃO E QUALIDADE
# Não corrige nada: apenas mede e reporta. A correção fica em §4, para que o
# relatório descreva o dado como ele chegou.

def analisar_qualidade(df: pd.DataFrame, timeframe: str) -> dict:
    """Produz o relatório de qualidade da série (dicionário serializável)."""
    minutos = MINUTOS_POR_TF.get(timeframe)
    esperado_s = minutos * 60 if minutos else None

    diffs = df["time"].diff().dt.total_seconds()
    rel: dict = {
        "linhas": int(len(df)),
        "inicio": str(df["time"].min()),
        "fim": str(df["time"].max()),
        "timeframe": timeframe,
        "intervalo_esperado_s": esperado_s,
        "nulos_por_coluna": {c: int(df[c].isna().sum()) for c in df.columns},
        "timestamps_duplicados": int(df["time"].duplicated().sum()),
        "ordenado_crescente": bool(df["time"].is_monotonic_increasing),
    }

    # --- Gaps -----------------------------------------------------------------------------
    if esperado_s:
        g = diffs.dropna()
        fim_de_semana = g[g >= 86400]            # >= 24h: fim de semana ou feriado
        intra_semana = g[(g > esperado_s) & (g < 86400)]
        barras_faltando = ((intra_semana / esperado_s) - 1).sum()

        rel["gaps"] = {
            "fim_de_semana_ou_feriado": int(len(fim_de_semana)),
            "intra_semana": int(len(intra_semana)),
            "barras_faltando_estimadas": int(barras_faltando) if len(intra_semana) else 0,
            "maior_gap_horas": round(float(g.max()) / 3600, 2) if len(g) else 0.0,
            "cobertura_pct": round(
                100 * len(df) / (len(df) + max(barras_faltando, 0)), 2
            ) if len(df) else 0.0,
        }
        # As 10 maiores falhas intra-semana, para inspeção manual.
        if len(intra_semana):
            maiores = intra_semana.sort_values(ascending=False).head(10)
            rel["gaps"]["maiores_intra_semana"] = {
                str(df.loc[i, "time"]): round(float(v) / 60, 1) for i, v in maiores.items()
            }

    # --- Coerência do candle --------------------------------------------------------------
    # high deve ser o máximo e low o mínimo entre as quatro pontas.
    incoerente = (
        (df["high"] < df[["open", "close", "low"]].max(axis=1))
        | (df["low"] > df[["open", "close", "high"]].min(axis=1))
    )
    rel["candles_incoerentes"] = int(incoerente.sum())
    rel["precos_nao_positivos"] = int((df[["open", "high", "low", "close"]] <= 0).any(axis=1).sum())

    # real_volume costuma vir zerado em Forex de corretora retail.
    if "real_volume" in df:
        nao_nulo = df["real_volume"].fillna(0).ne(0).sum()
        rel["real_volume_preenchido"] = int(nao_nulo)
        rel["real_volume_utilizavel"] = bool(nao_nulo > 0.5 * len(df))

    return rel


def estatistica_descritiva(df: pd.DataFrame) -> dict:
    """Média, desvio, mínimo, quartis e máximo de cada coluna numérica.

    Era o `describe()` do notebook original. Não vira coluna — descreve a série
    inteira, inclusive o futuro, então não é causal — mas é exatamente a tabela
    de caracterização dos dados que a dissertação precisa, e sem ela esse número
    se perde quando o log do terminal rola para fora da tela.
    """
    numericas = df.select_dtypes(include=[np.number])
    if numericas.empty:
        return {}

    desc = numericas.describe().T
    saida: dict[str, dict] = {}
    for coluna, linha in desc.iterrows():
        saida[str(coluna)] = {
            "n": int(linha["count"]),
            "media": float(linha["mean"]),
            "desvio": float(linha["std"]),
            "min": float(linha["min"]),
            "q25": float(linha["25%"]),
            "mediana": float(linha["50%"]),
            "q75": float(linha["75%"]),
            "max": float(linha["max"]),
        }
    return saida


def registrar_qualidade(rel: dict) -> None:
    """Imprime o relatório no log em formato legível."""
    logger.info("-" * 70)
    logger.info("RELATÓRIO DE QUALIDADE")
    logger.info("-" * 70)
    logger.info("  Linhas .............: %s", f"{rel['linhas']:,}")
    logger.info("  Período ............: %s -> %s", rel["inicio"], rel["fim"])
    logger.info("  Duplicatas .........: %d", rel["timestamps_duplicados"])
    logger.info("  Ordenado ...........: %s", rel["ordenado_crescente"])
    logger.info("  Candles incoerentes : %d", rel["candles_incoerentes"])

    nulos = {k: v for k, v in rel["nulos_por_coluna"].items() if v}
    logger.info("  Nulos ..............: %s", nulos or "nenhum")

    if "gaps" in rel:
        g = rel["gaps"]
        logger.info("  Gaps fim de semana .: %d  (esperados, não serão preenchidos)", g["fim_de_semana_ou_feriado"])
        logger.info("  Gaps intra-semana ..: %d  (~%d barras faltando)",
                    g["intra_semana"], g["barras_faltando_estimadas"])
        logger.info("  Cobertura ..........: %.2f%%", g["cobertura_pct"])

    if rel.get("real_volume_preenchido") == 0:
        logger.warning("  real_volume está zerado em toda a série — use tick_volume.")


# ==========================================================================================
# §4  LIMPEZA
# ==========================================================================================
# Regra geral: remover o que é erro, preservar o que é ausência legítima.
# Gaps de fim de semana NÃO são preenchidos — o mercado estava fechado, e inventar
# barras ali criaria dado sintético dentro do conjunto de treino.
# ==========================================================================================

def limpar(df: pd.DataFrame, fuso_origem: Optional[str] = None) -> pd.DataFrame:
    """Deduplica, ordena e (opcionalmente) converte o fuso horário para UTC."""
    antes = len(df)

    df = df.drop_duplicates(subset=["time"], keep="last")
    df = df.sort_values("time").reset_index(drop=True)
    if antes != len(df):
        logger.info("Limpeza: %d linha(s) duplicada(s) removida(s).", antes - len(df))

    # Descarta candles impossíveis (preço <= 0 ou high/low invertidos).
    incoerente = (
        (df[["open", "high", "low", "close"]] <= 0).any(axis=1)
        | (df["high"] < df[["open", "close", "low"]].max(axis=1))
        | (df["low"] > df[["open", "close", "high"]].min(axis=1))
    )
    if incoerente.any():
        logger.warning("Limpeza: %d candle(s) incoerente(s) descartado(s).", int(incoerente.sum()))
        df = df[~incoerente].reset_index(drop=True)

    # O MT5 devolve o horário do SERVIDOR da corretora, não UTC. Sem converter,
    # qualquer cruzamento com dado macro fica deslocado em algumas horas.
    if fuso_origem:
        df["time"] = (
            df["time"].dt.tz_localize(fuso_origem, ambiguous="NaT", nonexistent="shift_forward")
            .dt.tz_convert("UTC")
        )
        logger.info("Fuso convertido: %s -> UTC", fuso_origem)
    else:
        logger.warning(
            "Fuso de origem não informado (--fuso-origem). O horário permanece "
            "como veio da corretora; as features de sessão em §6 podem estar deslocadas."
        )

    return df


# ==========================================================================================
# §5  INDICADORES DE PREÇO
# ==========================================================================================
# Implementados em pandas puro, deliberadamente.
#
# O notebook original usava `pandas_ta`, que quebra com numpy >= 2.0
# ("cannot import name 'NaN' from 'numpy'"). Como só são necessários RSI, MACD,
# Bollinger e ATR, reimplementá-los remove a dependência e deixa a fórmula
# explícita — o que também é melhor para a defesa do TCC.
#
# Todos os indicadores aqui são CAUSAIS: cada valor usa apenas informação até a
# própria barra. Nenhum usa center=True nem olha para o futuro.
# ==========================================================================================

def _wilder(serie: pd.Series, periodo: int) -> pd.Series:
    """Suavização de Wilder — é a média exponencial com alfa = 1/periodo."""
    return serie.ewm(alpha=1.0 / periodo, adjust=False).mean()


def indicadores_retorno(df: pd.DataFrame) -> pd.DataFrame:
    """Retornos e medidas de variação da barra."""
    d = df.copy()
    # `log_close` é apenas o passo intermediário e correlaciona +0,9996 com
    # `close`; fica como variável local em vez de coluna.
    # `retorno_simples` saiu: correlação +1,0000 com `log_return` no dado real.
    # `preco_tipico` saiu: correlação +0,9999 com `close`, e nada o consome.
    d["log_return"] = np.log(d["close"]).diff()
    d["amplitude"] = (d["high"] - d["low"]) / d["close"]
    d["corpo"] = (d["close"] - d["open"]) / d["open"]
    return d


def indicadores_tendencia(df: pd.DataFrame, curta: int, longa: int) -> pd.DataFrame:
    """Médias móveis simples e exponenciais, e a distância do preço até elas."""
    d = df.copy()
    # `ema_*` saiu: correlação +0,9999 com a `sma_*` de mesma janela, e nenhum
    # indicador a consome — o MACD calcula as próprias EMAs internamente.
    for janela in (curta, longa):
        d[f"sma_{janela}"] = d["close"].rolling(janela).mean()
        d[f"dist_sma_{janela}"] = (d["close"] - d[f"sma_{janela}"]) / d[f"sma_{janela}"]
    d[f"cruzamento_{curta}_{longa}"] = (d[f"sma_{curta}"] - d[f"sma_{longa}"]) / d["close"]
    return d


def indicadores_volatilidade(df: pd.DataFrame, curta: int, longa: int,
                             janela_atr: int, janela_bb: int, desvios: float) -> pd.DataFrame:
    """Desvio-padrão móvel, volatilidade realizada, ATR e Bandas de Bollinger."""
    d = df.copy()

    for janela in (curta, longa):
        d[f"desvio_{janela}"] = d["close"].rolling(janela).std()
        d[f"vol_realizada_{janela}"] = d["log_return"].rolling(janela).std()

    # ATR (Average True Range) — amplitude verdadeira suavizada por Wilder.
    fechamento_anterior = d["close"].shift(1)
    amplitude_real = pd.concat([
        d["high"] - d["low"],
        (d["high"] - fechamento_anterior).abs(),
        (d["low"] - fechamento_anterior).abs(),
    ], axis=1).max(axis=1)
    # O ATR absoluto correlaciona +0,9881 com a versão relativa e está em
    # unidade de preço, o que o torna incomparável entre pares. Só a razão fica.
    atr = _wilder(amplitude_real, janela_atr)
    d[f"atr_pct_{janela_atr}"] = atr / d["close"]

    # Bandas de Bollinger + posição relativa (%B) e largura.
    media = d["close"].rolling(janela_bb).mean()
    desvio = d["close"].rolling(janela_bb).std()
    d[f"bb_sup_{janela_bb}"] = media + desvios * desvio
    d[f"bb_inf_{janela_bb}"] = media - desvios * desvio
    largura = (d[f"bb_sup_{janela_bb}"] - d[f"bb_inf_{janela_bb}"])
    d[f"bb_pct_{janela_bb}"] = (d["close"] - d[f"bb_inf_{janela_bb}"]) / largura.replace(0, np.nan)
    d[f"bb_largura_{janela_bb}"] = largura / media
    return d


def indicadores_momento(df: pd.DataFrame, janela_rsi: int,
                        rapida: int, lenta: int, sinal: int) -> pd.DataFrame:
    """RSI de Wilder e MACD."""
    d = df.copy()

    # RSI: razão entre ganhos e perdas médias, normalizada em 0-100.
    delta = d["close"].diff()
    ganho = _wilder(delta.clip(lower=0), janela_rsi)
    perda = _wilder((-delta).clip(lower=0), janela_rsi)
    forca = ganho / perda.replace(0, np.nan)
    d[f"rsi_{janela_rsi}"] = 100 - (100 / (1 + forca))

    # MACD: diferença entre duas EMAs, mais a linha de sinal e o histograma.
    ema_rapida = d["close"].ewm(span=rapida, adjust=False).mean()
    ema_lenta = d["close"].ewm(span=lenta, adjust=False).mean()
    d["macd"] = ema_rapida - ema_lenta
    d["macd_sinal"] = d["macd"].ewm(span=sinal, adjust=False).mean()
    d["macd_hist"] = d["macd"] - d["macd_sinal"]
    return d


# ==========================================================================================
# §6  FEATURES DE CALENDÁRIO
# ==========================================================================================
# Estas são as únicas features conhecidas no futuro ("known future" na linguagem
# do TFT): sabe-se hoje que terça que vem às 14h será terça às 14h.
#
# Elas substituem, com vantagem, a sazonalidade posicional (period=288) usada no
# notebook: aquela conta POSIÇÕES, e como a série tem buracos de fim de semana,
# "288 barras atrás" vai escorregando de horário ao longo do tempo. A codificação
# por relógio é imune a gaps.
# ==========================================================================================

def _ciclico(valores: pd.Series, periodo: int, nome: str) -> pd.DataFrame:
    """Codifica uma variável cíclica em seno e cosseno.

    Sem isso, o modelo enxerga 23h e 0h como pontos distantes, quando são vizinhos.
    """
    angulo = 2 * np.pi * valores / periodo
    return pd.DataFrame({f"{nome}_sin": np.sin(angulo), f"{nome}_cos": np.cos(angulo)},
                        index=valores.index)


def _na_sessao(hora: pd.Series, inicio: int, fim: int) -> pd.Series:
    """Marca se a hora está dentro da sessão (trata sessões que cruzam a meia-noite)."""
    if inicio < fim:
        return ((hora >= inicio) & (hora < fim)).astype("int8")
    return ((hora >= inicio) | (hora < fim)).astype("int8")


def features_calendario(df: pd.DataFrame) -> pd.DataFrame:
    """Componentes de data/hora, codificação cíclica e sessões de mercado."""
    d = df.copy()
    t = d["time"].dt

    d["hora"] = t.hour.astype("int8")
    d["minuto"] = t.minute.astype("int8")
    d["dia_semana"] = t.dayofweek.astype("int8")
    d["dia"] = t.day.astype("int8")
    d["mes"] = t.month.astype("int8")
    # `trimestre` saiu: é exatamente ceil(mes/3) em 100% das linhas, e
    # `fim_de_trimestre` já marca o evento que importa.

    d = pd.concat([
        d,
        _ciclico(t.hour + t.minute / 60.0, 24, "hora"),
        _ciclico(t.dayofweek.astype(float), 7, "diasemana"),
        _ciclico(t.month.astype(float), 12, "mes"),
    ], axis=1)

    # Posição dentro da semana, de 0 a 1. Coluna única, contínua e periódica: a
    # descontinuidade (1 -> 0) cai na virada de sexta para domingo, quando o
    # mercado está fechado e não existe barra — então não custa nada, ao
    # contrário do que aconteceria com a hora do dia.
    d["fracao_semana"] = (
        (t.dayofweek * 1440 + t.hour * 60 + t.minute) / (7 * 1440)
    ).astype("float32")

    d["fim_de_mes"] = t.is_month_end.astype("int8")
    d["fim_de_trimestre"] = t.is_quarter_end.astype("int8")

    # Sessões: em câmbio, a volatilidade é fortemente ligada a qual praça está aberta.
    for nome, (inicio, fim) in SESSOES_UTC.items():
        d[f"sessao_{nome}"] = _na_sessao(d["hora"], inicio, fim)
    d["sobreposicao_londres_ny"] = (d["sessao_londres"] & d["sessao_ny"]).astype("int8")
    # `sessoes_abertas` saiu: é a soma exata das quatro binárias acima, ou seja,
    # uma combinação linear perfeita delas.

    return d


def marcar_descontinuidade(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Sinaliza barras precedidas de buraco — útil como máscara no treino.

    Indicadores de janela calculados logo após um fim de semana misturam dados de
    sexta e segunda. Esta coluna permite descartar ou ponderar essas barras.
    """
    d = df.copy()
    minutos = MINUTOS_POR_TF.get(timeframe)
    if not minutos:
        d["barras_desde_anterior"] = 1
        d["pos_gap"] = 0
        return d

    passo = minutos * 60
    diff = d["time"].diff().dt.total_seconds()
    d["barras_desde_anterior"] = (diff / passo).fillna(1).round().astype("int32")
    d["pos_gap"] = (d["barras_desde_anterior"] > 1).astype("int8")
    return d


# ==========================================================================================
# §7  TRANSFORMAÇÕES COM AJUSTE (NÃO APLICADAS NO PIPELINE)
# ==========================================================================================
# Escalonamento e Box-Cox precisam ESTIMAR parâmetros a partir dos dados
# (mínimo/máximo, média/desvio, lambda). Se forem estimados sobre a série
# inteira — como no notebook original — os conjuntos de validação e teste
# influenciam a transformação aplicada ao treino. Isso é vazamento, e infla
# a métrica dos três modelos.
#
# Por isso estas funções existem mas NÃO são chamadas em `processar()`. O lugar
# certo delas é depois do corte treino/validação/teste: ajustar no treino,
# aplicar nos demais.
# ==========================================================================================

def ajustar_escalonador(treino: pd.Series, metodo: str = "zscore") -> dict:
    """Estima os parâmetros da transformação SOMENTE no recorte de treino."""
    if metodo == "zscore":
        return {"metodo": "zscore",
                "media": float(treino.mean()),
                "desvio": float(treino.std())}
    if metodo == "minmax":
        return {"metodo": "minmax",
                "minimo": float(treino.min()),
                "maximo": float(treino.max())}
    raise ValueError(f"Método desconhecido: {metodo}")


def aplicar_escalonador(serie: pd.Series, params: dict) -> pd.Series:
    """Aplica a transformação já ajustada a qualquer recorte."""
    if params["metodo"] == "zscore":
        return (serie - params["media"]) / params["desvio"]
    return (serie - params["minimo"]) / (params["maximo"] - params["minimo"])


def reverter_escalonador(serie: pd.Series, params: dict) -> pd.Series:
    """Volta à escala original — necessário para reportar erro em pips."""
    if params["metodo"] == "zscore":
        return serie * params["desvio"] + params["media"]
    return serie * (params["maximo"] - params["minimo"]) + params["minimo"]


# ==========================================================================================
# §7b  SELEÇÃO POR PERFIL
# ==========================================================================================
# O pipeline calcula ~58 colunas. O perfil escolhe quais sobrevivem e em que
# ordem, sem recalcular nada — gerar tudo e filtrar é mais barato que manter um
# pipeline por perfil.
# ==========================================================================================

def bloco_da_coluna(nome: str) -> str:
    """Classifica uma coluna em master / temporal / outros."""
    if nome in COLUNAS_MASTER:
        return "master"
    if nome in COLUNAS_TEMPORAL_EXATAS or nome.startswith(PREFIXOS_TEMPORAL):
        return "temporal"
    return "outros"


def perfis_disponiveis() -> dict:
    """Perfis do config.py, com o embutido como reserva."""
    return getattr(cfg, "PERFIS", None) or PERFIL_PADRAO_EMBUTIDO


def aplicar_perfil(df: pd.DataFrame, nome_perfil: str,
                   curta: int, longa: int) -> pd.DataFrame:
    """Seleciona e reordena as colunas segundo o perfil.

    Os marcadores `{curta}` e `{longa}` nos nomes do perfil são substituídos
    pelas janelas reais daquele timeframe, de modo que uma mesma receita sirva
    M30 e D1 — em H4 `dist_sma_{curta}` vira `dist_sma_6`, em D1 vira
    `dist_sma_5`.

    Bloco com lista vazia significa "todas as colunas daquele bloco".
    """
    perfis = perfis_disponiveis()
    if nome_perfil not in perfis:
        raise ValueError(f"Perfil '{nome_perfil}' não existe. "
                         f"Disponíveis: {', '.join(sorted(perfis))}")
    receita = perfis[nome_perfil]

    presentes: dict[str, list[str]] = {"master": [], "temporal": [], "outros": []}
    for coluna in df.columns:
        presentes[bloco_da_coluna(coluna)].append(coluna)

    escolhidas: list[str] = []
    ausentes: list[str] = []

    for bloco in ("master", "temporal", "outros"):
        pedidas = receita.get(bloco, [])
        if not pedidas:
            escolhidas += [c for c in presentes[bloco] if c not in COLUNAS_SEMPRE_FORA]
            continue
        for modelo in pedidas:
            real = modelo.format(curta=curta, longa=longa)
            if real in COLUNAS_SEMPRE_FORA:
                continue
            if real in df.columns:
                escolhidas.append(real)
            else:
                ausentes.append(real)

    if ausentes:
        logger.warning("Perfil '%s': %d coluna(s) pedida(s) não existem: %s",
                       nome_perfil, len(ausentes), ", ".join(ausentes))

    # time nunca pode sair: é a chave temporal de tudo que vem depois.
    if "time" not in escolhidas and "time" in df.columns:
        escolhidas.insert(0, "time")

    vistas: set[str] = set()
    ordenadas = [c for c in escolhidas if not (c in vistas or vistas.add(c))]

    # Coluna sem variação não é feature: ela é perfeitamente colinear com o
    # intercepto, atrapalha a normalização e só ocupa espaço. É o que acontece
    # com `hora_sin`, `hora_cos` e as sessões de mercado em D1, onde existe uma
    # barra por dia e o ciclo intradiário não é observável.
    # `symbol` e `timeframe` são constantes de propósito — identificam a série —
    # então o bloco master fica de fora da regra.
    constantes = [c for c in ordenadas
                  if bloco_da_coluna(c) != "master" and df[c].nunique(dropna=True) <= 1]
    if constantes:
        logger.info("Constantes neste timeframe, removidas: %s", ", ".join(constantes))
        ordenadas = [c for c in ordenadas if c not in constantes]

    logger.info("Perfil '%s': %d de %d colunas (master %d | temporal %d | outros %d)",
                nome_perfil, len(ordenadas), df.shape[1],
                sum(1 for c in ordenadas if bloco_da_coluna(c) == "master"),
                sum(1 for c in ordenadas if bloco_da_coluna(c) == "temporal"),
                sum(1 for c in ordenadas if bloco_da_coluna(c) == "outros"))
    return df[ordenadas]


# ==========================================================================================
# §8  PERSISTÊNCIA
# ==========================================================================================

def salvar(df: pd.DataFrame, relatorio: dict, pasta_saida: Path,
           simbolo: str, timeframe: str, parquet: bool = False,
           perfil: str = "completo") -> tuple[Path, Path]:
    """Grava o CSV tratado (sep=tab, utf-8) e o relatório de qualidade em JSON.

    `float_format` evita que cada float ocupe 17 dígitos no arquivo: 10 algarismos
    significativos preservam a precisão de câmbio (5 casas) com folga e reduzem o
    arquivo em torno de 30%.
    """
    pasta_saida.mkdir(parents=True, exist_ok=True)
    base = f"{simbolo}_{timeframe}"

    # O perfil entra no nome do CSV para que dois perfis do mesmo par e
    # timeframe convivam na mesma pasta sem um sobrescrever o outro.
    # Padrão de nomenclatura: {SIMBOLO}_{TIMEFRAME}_{CONJUNTO}.{csv|json}
    # O JSON é o par do CSV — mesmo radical, extensão diferente — para que a
    # ligação entre dado e metadado seja óbvia na listagem da pasta.
    caminho_csv = pasta_saida / f"{base}_{perfil}.csv"
    caminho_json = pasta_saida / f"{base}_{perfil}.json"

    df.to_csv(caminho_csv, sep="\t", index=False, encoding="utf-8", float_format="%.10g")
    with open(caminho_json, "w", encoding="utf-8") as f:
        json.dump(relatorio, f, ensure_ascii=False, indent=2)

    tamanho_mb = caminho_csv.stat().st_size / (1024 * 1024)
    logger.info("Salvo: %s (%d linhas x %d colunas | %.1f MB)",
                caminho_csv.name, len(df), df.shape[1], tamanho_mb)
    logger.info("Salvo: %s", caminho_json.name)

    # Parquet é opcional: ~10x menor e preserva os tipos, mas exige pyarrow.
    if parquet:
        try:
            caminho_pq = pasta_saida / f"{base}_{perfil}.parquet"
            df.to_parquet(caminho_pq, index=False, compression="snappy")
            logger.info("Salvo: %s (%.1f MB)", caminho_pq.name,
                        caminho_pq.stat().st_size / (1024 * 1024))
        except Exception as e:
            logger.warning("Parquet não gerado (%s). Instale: pip install pyarrow", e)

    return caminho_csv, caminho_json


# ==========================================================================================
# §9  ORQUESTRAÇÃO / CLI
# ==========================================================================================

def processar(caminho: Path, pasta_saida: Path,
              simbolo: Optional[str] = None, timeframe: Optional[str] = None,
              fuso_origem: Optional[str] = None,
              mm_curta: Optional[int] = None, mm_longa: Optional[int] = None,
              rsi: int = JANELA_RSI, atr: int = JANELA_ATR,
              bb: int = JANELA_BB, desvios: float = DESVIOS_BB,
              parquet: bool = False, perfil: str = "completo") -> pd.DataFrame:
    """Executa o pipeline completo para um arquivo.

    Quando `mm_curta`/`mm_longa` não são informadas, elas são derivadas do
    TIMEFRAME: a curta cobre um dia de pregão e a longa uma semana (em D1 a
    escada sobe um degrau, para semana e mês). Assim "média de uma semana"
    significa a mesma duração em M30 e em H4, e os resultados ficam comparáveis
    entre timeframes.
    """
    logger.info("=" * 70)
    logger.info("Processando: %s", caminho.name)
    logger.info("=" * 70)

    # §2 Carga + adaptação
    df = carregar(caminho, simbolo, timeframe)
    simbolo = df["symbol"].iloc[0]
    timeframe = df["timeframe"].iloc[0]

    # §3 Qualidade (medida ANTES da limpeza, para descrever o dado como chegou)
    relatorio = analisar_qualidade(df, timeframe)
    registrar_qualidade(relatorio)

    # §4 Limpeza
    df = limpar(df, fuso_origem)

    # Janelas ancoradas em duração, derivadas do timeframe confirmado na carga.
    if mm_curta is None or mm_longa is None:
        if cfg is not None:
            padrao_curta, padrao_longa = cfg.janelas_do_timeframe(timeframe)
        else:
            padrao_curta, padrao_longa = JANELA_MM_CURTA, JANELA_MM_LONGA
        mm_curta = mm_curta or padrao_curta
        mm_longa = mm_longa or padrao_longa
        logger.info("Janelas para %s: curta=%d longa=%d barras", timeframe, mm_curta, mm_longa)

    # §5 Indicadores
    logger.info("Calculando indicadores...")
    df = indicadores_retorno(df)
    df = indicadores_tendencia(df, mm_curta, mm_longa)
    df = indicadores_volatilidade(df, mm_curta, mm_longa, atr, bb, desvios)
    df = indicadores_momento(df, rsi, MACD_RAPIDA, MACD_LENTA, MACD_SINAL)

    # §6 Calendário
    df = features_calendario(df)
    df = marcar_descontinuidade(df, timeframe)

    # Registra quantas barras iniciais estão incompletas por aquecimento de janela.
    aquecimento = max(mm_longa, bb, MACD_LENTA + MACD_SINAL)
    relatorio["aquecimento_barras"] = int(aquecimento)
    relatorio["colunas_geradas"] = int(df.shape[1])
    relatorio["colunas"] = list(df.columns)
    logger.info("Aquecimento: as primeiras %d barras têm indicadores incompletos.", aquecimento)
    logger.info("Total de colunas calculadas: %d", df.shape[1])
    relatorio["janelas"] = {"curta": int(mm_curta), "longa": int(mm_longa),
                            "atr": int(atr), "bb": int(bb), "rsi": int(rsi)}

    # §7b Seleção por perfil
    df = aplicar_perfil(df, perfil, mm_curta, mm_longa)
    relatorio["perfil"] = perfil
    relatorio["colunas_entregues"] = list(df.columns)

    # Procedência e caracterização, para o arquivo se explicar sozinho meses depois.
    relatorio["origem"] = str(caminho)
    relatorio["gerado_por"] = "1_tratamento.py"
    relatorio["gerado_em"] = datetime.now().isoformat(timespec="seconds")
    relatorio["estatisticas"] = estatistica_descritiva(df)

    # §8 Persistência
    salvar(df, relatorio, pasta_saida, simbolo, timeframe, parquet, perfil)
    return df


# ------------------------------------------------------------------------------------------
# VARREDURA POR TIMEFRAME
# ------------------------------------------------------------------------------------------

def timeframe_da_pasta(nome: str) -> Optional[str]:
    """Traduz o nome da pasta para o código canônico ('4h' -> 'H4')."""
    return PASTA_PARA_TIMEFRAME.get(nome.strip().lower())


def normalizar_timeframes(pedidos: Sequence[str]) -> set[str]:
    """Aceita 'H4' ou '4h' e devolve sempre o código canônico."""
    saida: set[str] = set()
    for item in pedidos:
        chave = item.strip()
        saida.add(PASTA_PARA_TIMEFRAME.get(chave.lower(), chave.upper()))
    return saida


def processar_raiz(raiz: Path, timeframes: Sequence[str], pares: Sequence[str],
                   perfil: str, subpasta_saida: str, **kwargs) -> tuple[int, int]:
    """Percorre uma pasta por timeframe e trata os pares pedidos em cada uma.

    O resultado é gravado DENTRO da pasta do timeframe, numa subpasta:

        Dados\\Moedas\\4h\\tratado\\EURUSD_H4_padrao.csv

    assim os dados gerados ficam ao lado da fonte que os originou.
    """
    if not raiz.exists():
        raise FileNotFoundError(f"Raiz não encontrada: {raiz}")

    alvos = normalizar_timeframes(timeframes) if timeframes else None
    pares_alvo = {p.strip().upper() for p in pares} if pares else None

    sucesso, falha = 0, 0
    pastas = sorted(d for d in raiz.iterdir() if d.is_dir())

    for pasta in pastas:
        tf = timeframe_da_pasta(pasta.name)
        if tf is None:
            continue                                   # não é pasta de timeframe
        if alvos and tf not in alvos:
            continue

        arquivos = sorted(a for a in pasta.glob("*.csv"))
        if pares_alvo:
            arquivos = [a for a in arquivos
                        if any(a.stem.upper().startswith(x) for x in pares_alvo)]

        if not arquivos:
            logger.warning("%s (%s): nenhum arquivo correspondente.", pasta.name, tf)
            continue

        destino = pasta / subpasta_saida
        logger.info("")
        logger.info("#" * 70)
        logger.info("# %s  ->  %s  |  %d arquivo(s)  ->  %s",
                    pasta.name, tf, len(arquivos), destino)
        logger.info("#" * 70)

        for arquivo in arquivos:
            try:
                processar(arquivo, destino, timeframe=tf, perfil=perfil, **kwargs)
                sucesso += 1
            except Exception as e:
                logger.error("Falha em %s: %s", arquivo.name, e)
                falha += 1

    if sucesso == 0 and falha == 0:
        logger.error("Nenhuma pasta de timeframe reconhecida em %s", raiz)
        logger.error("  Nomes aceitos: %s", ", ".join(sorted(PASTA_PARA_TIMEFRAME)))

    return sucesso, falha


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Tratamento de candles: adaptação, limpeza e indicadores (sem gráficos)."
    )
    p.add_argument("--entrada", default=None,
                   help="Arquivo CSV, ou pasta quando usado com --lote. "
                        "Omitido = usa RAIZ_MOEDAS do config.py.")
    p.add_argument("--saida", default="dados_tratados",
                   help="Pasta de saída no modo --entrada (padrão: dados_tratados).")
    p.add_argument("--lote", action="store_true",
                   help="Trata todos os .csv da pasta informada em --entrada.")
    p.add_argument("--raiz", default=None,
                   help="Raiz com uma subpasta por timeframe. Padrão: config.py.")
    p.add_argument("--timeframes", default=None,
                   help='Lista separada por vírgula: "H4,D1" ou "4h,1d". '
                        "Vazio = todos os encontrados.")
    p.add_argument("--pares", default=None,
                   help='Lista separada por vírgula: "EURUSD,USDJPY". Vazio = todos.')
    p.add_argument("--perfil", default=None,
                   help="Perfil de colunas definido em config.py. Padrão: config.PERFIL.")
    p.add_argument("--listar-perfis", action="store_true",
                   help="Mostra os perfis disponíveis e encerra.")
    p.add_argument("--simbolo", default=None, help="Força o símbolo (senão, deduz do nome).")
    p.add_argument("--timeframe", default=None,
                   help="Força o timeframe (senão, deduz do espaçamento das barras).")
    p.add_argument("--fuso-origem", default=None,
                   help='Fuso do servidor da corretora, ex.: "Etc/GMT-3". Converte para UTC.')
    p.add_argument("--mm-curta", type=int, default=None,
                   help="Janela curta em barras. Padrão: derivada do timeframe.")
    p.add_argument("--mm-longa", type=int, default=None,
                   help="Janela longa em barras. Padrão: derivada do timeframe.")
    p.add_argument("--rsi", type=int, default=JANELA_RSI)
    p.add_argument("--atr", type=int, default=JANELA_ATR)
    p.add_argument("--bb", type=int, default=JANELA_BB)
    p.add_argument("--parquet", action="store_true",
                   help="Também grava .parquet (exige pyarrow). ~10x menor que o CSV.")
    return p.parse_args()


def _lista(texto: Optional[str], reserva) -> list[str]:
    """Converte 'A,B,C' em lista; None cai na reserva vinda do config.py."""
    if texto:
        return [x.strip() for x in texto.split(",") if x.strip()]
    return list(reserva or [])


def main() -> None:
    args = parse_args()

    perfis = perfis_disponiveis()
    if args.listar_perfis:
        print("\nPerfis disponíveis:\n")
        for nome, receita in sorted(perfis.items()):
            total = sum(len(v) for v in receita.values())
            detalhe = "todas as colunas" if total == 0 else f"{total} colunas"
            print(f"  {nome:<12} {detalhe}")
        print()
        sys.exit(0)

    perfil = args.perfil or getattr(cfg, "PERFIL", "completo")
    if perfil not in perfis:
        logger.error("Perfil '%s' não existe. Disponíveis: %s",
                     perfil, ", ".join(sorted(perfis)))
        sys.exit(1)

    comuns = dict(
        simbolo=args.simbolo,
        fuso_origem=args.fuso_origem or getattr(cfg, "FUSO_ORIGEM", None),
        mm_curta=args.mm_curta, mm_longa=args.mm_longa,
        rsi=args.rsi, atr=args.atr, bb=args.bb,
        parquet=args.parquet or getattr(cfg, "PARQUET", False),
    )

    # ---- Modo varredura: uma subpasta por timeframe -------------------------------------
    if args.entrada is None:
        raiz = Path(args.raiz) if args.raiz else getattr(cfg, "RAIZ_MOEDAS", None)
        if raiz is None:
            logger.error("Informe --entrada ou --raiz, ou defina RAIZ_MOEDAS em config.py.")
            sys.exit(1)

        timeframes = _lista(args.timeframes, getattr(cfg, "TIMEFRAMES", []))
        pares = _lista(args.pares, getattr(cfg, "PARES", []))
        subpasta = getattr(cfg, "SUBPASTA_SAIDA", "tratado")

        logger.info("Raiz ........: %s", raiz)
        logger.info("Timeframes ..: %s", ", ".join(timeframes) or "todos")
        logger.info("Pares .......: %s", ", ".join(pares) or "todos")
        logger.info("Perfil ......: %s", perfil)

        sucesso, falha = processar_raiz(Path(raiz), timeframes, pares,
                                        perfil, subpasta, **comuns)
        logger.info("=" * 70)
        logger.info("Concluído: %d sucesso(s), %d falha(s).", sucesso, falha)
        return

    # ---- Modo arquivo ou pasta plana ----------------------------------------------------
    entrada = Path(args.entrada)
    pasta_saida = Path(args.saida)

    if args.lote:
        arquivos = sorted(entrada.glob("*.csv"))
        if not arquivos:
            logger.error("Nenhum .csv encontrado em %s", entrada)
            sys.exit(1)
        logger.info("Lote: %d arquivo(s).", len(arquivos))
    else:
        if not entrada.exists():
            logger.error("Arquivo não encontrado: %s", entrada)
            sys.exit(1)
        arquivos = [entrada]

    sucesso, falha = 0, 0
    for arq in arquivos:
        try:
            processar(arq, pasta_saida, timeframe=args.timeframe,
                      perfil=perfil, **comuns)
            sucesso += 1
        except Exception as e:
            logger.error("Falha em %s: %s", arq.name, e)
            falha += 1

    logger.info("=" * 70)
    logger.info("Concluído: %d sucesso(s), %d falha(s).", sucesso, falha)


if __name__ == "__main__":
    main()
