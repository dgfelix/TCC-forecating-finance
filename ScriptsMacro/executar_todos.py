# -*- coding: utf-8 -*-
"""
executar_todos.py

Script orquestrador: executa todos os coletores de variáveis
macroeconômicas em sequência e imprime um resumo consolidado.

Uso interativo:
    python executar_todos.py

Uso via linha de comando:
    python executar_todos.py --data_inicio 01/01/2021 --data_fim 10/11/2025
    python executar_todos.py --data_inicio 01/01/2021 --data_fim 10/11/2025 --fred_key SUA_CHAVE

Índices coletados (todos na granularidade de 5 minutos):
    - SELIC        → dados_macro_5min/SELIC_5min.csv/.xlsx
    - BOC_RATE     → dados_macro_5min/BOC_RATE_5min.csv/.xlsx
    - PIB_BRASIL   → dados_macro_5min/PIB_BRASIL_5min.csv/.xlsx
    - FED_FUNDS    → dados_macro_5min/FED_FUNDS_5min.csv/.xlsx  (requer FRED key)
    - BOJ_RATE     → dados_macro_5min/BOJ_RATE_5min.csv/.xlsx   (requer FRED key)
    - PIB_EUA      → dados_macro_5min/PIB_EUA_5min.csv/.xlsx    (requer FRED key)
    - PIB_JAPAO    → dados_macro_5min/PIB_JAPAO_5min.csv/.xlsx  (requer FRED key)
"""

from __future__ import annotations

import os
import sys
import logging
import argparse
from datetime import datetime
from typing import Optional

import requests
import pandas as pd

# ---------------------------------------------------------------------------
# CONFIGURAÇÃO
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("macro_5min_todos")

CAMINHO_DADOS: str = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "dados_macro_5min"
)

import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from credenciais import FRED_API_KEY  # raiz do projeto - nao versionado

DATA_INICIO_PADRAO: str = "01/01/2021"
DATA_FIM_PADRAO: str = "10/11/2025"

URL_SGS:   str = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{codigo}/dados"
URL_FRED:  str = "https://api.stlouisfed.org/fred/series/observations"
URL_VALET: str = "https://www.bankofcanada.ca/valet/observations/{serie}/json"

FREQ_5MIN      : str = "5min"
HORA_ABERTURA  : str = "09:00"
HORA_FECHAMENTO: str = "17:55"


# ---------------------------------------------------------------------------
# UTILITÁRIOS COMPARTILHADOS
# ---------------------------------------------------------------------------

def expandir_para_5min(df_fonte: pd.DataFrame, coluna: str) -> pd.DataFrame:
    """Gera índice de 5 min (seg–sex, horário comercial) e faz ffill."""
    data_inicio = df_fonte["time"].min()
    data_fim    = df_fonte["time"].max()

    idx = pd.date_range(
        start=data_inicio.strftime("%Y-%m-%d") + " " + HORA_ABERTURA,
        end=  data_fim.strftime("%Y-%m-%d")    + " " + HORA_FECHAMENTO,
        freq=FREQ_5MIN,
    )
    idx = idx[idx.dayofweek < 5]

    df_5 = pd.DataFrame({"time": idx})
    df_ref = df_fonte.copy()
    df_ref["date_only"] = df_ref["time"].dt.normalize()
    df_5["date_only"]   = df_5["time"].dt.normalize()

    df_m = df_5.merge(df_ref[["date_only", coluna]], on="date_only", how="left")
    df_m = df_m.drop(columns=["date_only"])
    df_m[coluna] = df_m[coluna].ffill()
    return df_m


def interpolar_diario(df: pd.DataFrame) -> pd.DataFrame:
    """Interpola qualquer coluna numérica de frequência trimestral para diária."""
    df_idx    = df.set_index("time").sort_index()
    df_diario = df_idx.resample("D").interpolate(method="time")
    return df_diario.reset_index()


def salvar(df: pd.DataFrame, nome: str) -> bool:
    try:
        os.makedirs(CAMINHO_DADOS, exist_ok=True)
        df.to_csv( os.path.join(CAMINHO_DADOS, f"{nome}.csv"),  sep="\t", index=False, encoding="utf-8")
        df.to_excel(os.path.join(CAMINHO_DADOS, f"{nome}.xlsx"), index=False, engine="openpyxl")
        logger.info("[%s] Salvo em %s", nome, CAMINHO_DADOS)
        return True
    except Exception as e:
        logger.error("[%s] Falha ao salvar: %s", nome, e)
        return False


# ---------------------------------------------------------------------------
# COLETORES INDIVIDUAIS
# ---------------------------------------------------------------------------

def coletar_selic(data_inicio: datetime, data_fim: datetime) -> bool:
    logger.info("-" * 60)
    logger.info("Coletando SELIC...")
    url    = URL_SGS.format(codigo=432)
    params = {"formato": "json",
              "dataInicial": data_inicio.strftime("%d/%m/%Y"),
              "dataFinal":   data_fim.strftime("%d/%m/%Y")}
    try:
        r  = requests.get(url, params=params, timeout=30)
        r.raise_for_status()
        df = pd.DataFrame(r.json())
        df["time"]  = pd.to_datetime(df["data"], format="%d/%m/%Y")
        df["selic"] = pd.to_numeric(df["valor"], errors="coerce")
        df = df[["time", "selic"]].dropna().sort_values("time").reset_index(drop=True)
        df_5 = expandir_para_5min(df, "selic")
        return salvar(df_5, "SELIC_5min")
    except Exception as e:
        logger.error("[SELIC] %s", e)
        return False


def coletar_boc(data_inicio: datetime, data_fim: datetime) -> bool:
    logger.info("-" * 60)
    logger.info("Coletando BOC_RATE...")
    serie  = "V39079"
    url    = URL_VALET.format(serie=serie)
    params = {"start_date": data_inicio.strftime("%Y-%m-%d"),
              "end_date":   data_fim.strftime("%Y-%m-%d")}
    try:
        r    = requests.get(url, params=params, timeout=30)
        r.raise_for_status()
        obs  = r.json().get("observations", [])
        recs = []
        for o in obs:
            d = o.get("d")
            v = o.get(serie, {}).get("v") if isinstance(o.get(serie), dict) else None
            if d and v:
                recs.append({"time": d, "boc_rate": v})
        if not recs:
            logger.warning("[BOC_RATE] Nenhum registro retornado.")
            return False
        df = pd.DataFrame(recs)
        df["time"]     = pd.to_datetime(df["time"])
        df["boc_rate"] = pd.to_numeric(df["boc_rate"], errors="coerce")
        df = df.dropna().sort_values("time").reset_index(drop=True)
        df_5 = expandir_para_5min(df, "boc_rate")
        return salvar(df_5, "BOC_RATE_5min")
    except Exception as e:
        logger.error("[BOC_RATE] %s", e)
        return False


def coletar_pib_brasil(data_inicio: datetime, data_fim: datetime) -> bool:
    logger.info("-" * 60)
    logger.info("Coletando PIB_BRASIL...")
    url    = URL_SGS.format(codigo=4380)
    params = {"formato": "json",
              "dataInicial": data_inicio.strftime("%d/%m/%Y"),
              "dataFinal":   data_fim.strftime("%d/%m/%Y")}
    try:
        r  = requests.get(url, params=params, timeout=30)
        r.raise_for_status()
        df = pd.DataFrame(r.json())
        df["time"]   = pd.to_datetime(df["data"], format="%d/%m/%Y")
        df["pib_br"] = pd.to_numeric(df["valor"], errors="coerce")
        df = df[["time", "pib_br"]].dropna().sort_values("time").reset_index(drop=True)
        df_d = interpolar_diario(df)
        df_5 = expandir_para_5min(df_d, "pib_br")
        return salvar(df_5, "PIB_BRASIL_5min")
    except Exception as e:
        logger.error("[PIB_BRASIL] %s", e)
        return False


def _coletar_fred(series_id: str, nome_col: str, nome_var: str,
                  data_inicio: datetime, data_fim: datetime,
                  interpolar: bool = False) -> bool:
    logger.info("-" * 60)
    logger.info("Coletando %s (FRED: %s)...", nome_var, series_id)
    if FRED_API_KEY == "SUA_CHAVE_FRED_AQUI":
        logger.warning("[%s] FRED_API_KEY não configurada — coleta ignorada.", nome_var)
        return False
    params = {"series_id": series_id, "api_key": FRED_API_KEY, "file_type": "json",
              "observation_start": data_inicio.strftime("%Y-%m-%d"),
              "observation_end":   data_fim.strftime("%Y-%m-%d")}
    try:
        r   = requests.get(URL_FRED, params=params, timeout=30)
        r.raise_for_status()
        obs = r.json().get("observations", [])
        if not obs:
            logger.warning("[%s] Nenhuma observação retornada.", nome_var)
            return False
        df = pd.DataFrame(obs)
        df["time"]    = pd.to_datetime(df["date"])
        df[nome_col]  = pd.to_numeric(df["value"], errors="coerce")
        df = df[["time", nome_col]].dropna().sort_values("time").reset_index(drop=True)
        if interpolar:
            df = interpolar_diario(df)
        df_5 = expandir_para_5min(df, nome_col)
        return salvar(df_5, f"{nome_var}_5min")
    except Exception as e:
        logger.error("[%s] %s", nome_var, e)
        return False


def coletar_fed_funds(data_inicio: datetime, data_fim: datetime) -> bool:
    return _coletar_fred("FEDFUNDS",    "fed_funds", "FED_FUNDS", data_inicio, data_fim)

def coletar_boj(data_inicio: datetime, data_fim: datetime) -> bool:
    return _coletar_fred("IRSTCI01JPM156N", "boj_rate", "BOJ_RATE", data_inicio, data_fim)

def coletar_pib_eua(data_inicio: datetime, data_fim: datetime) -> bool:
    return _coletar_fred("GDPC1",       "pib_us",  "PIB_EUA",  data_inicio, data_fim, interpolar=True)

def coletar_pib_japao(data_inicio: datetime, data_fim: datetime) -> bool:
    return _coletar_fred("JPNRGDPEXP",  "pib_jp",  "PIB_JAPAO", data_inicio, data_fim, interpolar=True)


# ---------------------------------------------------------------------------
# PARÂMETROS
# ---------------------------------------------------------------------------

def obter_parametros() -> tuple[datetime, datetime]:
    parser = argparse.ArgumentParser(description="Coleta todas as macros — 5 min")
    parser.add_argument("--data_inicio", type=str, default=None)
    parser.add_argument("--data_fim",    type=str, default=None)
    parser.add_argument("--fred_key",    type=str, default=None,
                        help="Chave de API do FRED")
    args = parser.parse_args()

    global FRED_API_KEY
    if args.fred_key:
        FRED_API_KEY = args.fred_key

    str_inicio = args.data_inicio
    str_fim    = args.data_fim

    if str_inicio is None:
        entrada = input(f"Data inicial (DD/MM/AAAA) [padrão {DATA_INICIO_PADRAO}]: ").strip()
        str_inicio = entrada if entrada else DATA_INICIO_PADRAO

    if str_fim is None:
        entrada = input(f"Data final (DD/MM/AAAA) [padrão {DATA_FIM_PADRAO}]: ").strip()
        str_fim = entrada if entrada else DATA_FIM_PADRAO

    try:
        data_inicio = datetime.strptime(str_inicio, "%d/%m/%Y")
        data_fim    = datetime.strptime(str_fim,    "%d/%m/%Y")
    except ValueError:
        logger.error("Formato de data inválido. Utilize DD/MM/AAAA.")
        sys.exit(1)

    if data_inicio >= data_fim:
        logger.error("A data inicial deve ser anterior à data final.")
        sys.exit(1)

    logger.info("Período: %s a %s", data_inicio.date(), data_fim.date())
    return data_inicio, data_fim


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main() -> None:
    logger.info("=" * 60)
    logger.info("Pipeline macro — granularidade 5 minutos (todos os índices)")
    logger.info("=" * 60)

    data_inicio, data_fim = obter_parametros()

    fred_ok = FRED_API_KEY != "SUA_CHAVE_FRED_AQUI"
    if not fred_ok:
        logger.warning(
            "FRED_API_KEY não configurada. "
            "Fed Funds, BoJ, PIB EUA e PIB Japão serão ignorados."
        )

    resultados: dict[str, bool] = {}

    resultados["SELIC"]      = coletar_selic(data_inicio, data_fim)
    resultados["BOC_RATE"]   = coletar_boc(data_inicio, data_fim)
    resultados["PIB_BRASIL"] = coletar_pib_brasil(data_inicio, data_fim)

    if fred_ok:
        resultados["FED_FUNDS"] = coletar_fed_funds(data_inicio, data_fim)
        resultados["BOJ_RATE"]  = coletar_boj(data_inicio, data_fim)
        resultados["PIB_EUA"]   = coletar_pib_eua(data_inicio, data_fim)
        resultados["PIB_JAPAO"] = coletar_pib_japao(data_inicio, data_fim)

    logger.info("=" * 60)
    logger.info("Resumo da execução:")
    for var, ok in resultados.items():
        logger.info("  [%s] %s", "OK" if ok else "FALHA", var)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
