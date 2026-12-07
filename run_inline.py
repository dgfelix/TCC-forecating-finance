# -*- coding: utf-8 -*-
"""
run_inline.py  —  executa todas as coletas de forma inline (sem subprocess).

Este arquivo importa e chama diretamente as funções de cada coletor,
evitando qualquer dependência de shell externo ou subprocesso.

Uso:
    python run_inline.py
    python run_inline.py --data_inicio 01/01/2021 --data_fim 10/11/2025
    python run_inline.py --data_inicio 01/01/2021 --data_fim 10/11/2025 --fred_key SUA_CHAVE
"""

from __future__ import annotations

import os
import sys
import logging
import argparse
from datetime import datetime
from pathlib import Path
from typing import Optional

import requests
import pandas as pd

# ────────────────────────────────────────────────────────────────────────────
# CONFIGURAÇÃO
# ────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("run_inline")

BASE_DIR   = Path(__file__).parent
DADOS_DIR  = BASE_DIR / "dados_macro_5min"

DATA_INICIO_PADRAO = "01/01/2021"
DATA_FIM_PADRAO    = "10/11/2025"

URL_SGS   = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{codigo}/dados"
URL_FRED  = "https://api.stlouisfed.org/fred/series/observations"
URL_VALET = "https://www.bankofcanada.ca/valet/observations/{serie}/json"

from credenciais import FRED_API_KEY  # raiz do projeto - nao versionado

FREQ          = "5min"
HORA_INICIO   = "09:00"
HORA_FIM      = "17:55"

# ────────────────────────────────────────────────────────────────────────────
# UTILITÁRIOS
# ────────────────────────────────────────────────────────────────────────────

def criar_pasta():
    DADOS_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Pasta de saída: %s", DADOS_DIR)


def expandir_5min(df: pd.DataFrame, col: str) -> pd.DataFrame:
    t0 = df["time"].min()
    t1 = df["time"].max()
    idx = pd.date_range(
        start=f"{t0.strftime('%Y-%m-%d')} {HORA_INICIO}",
        end=f"{t1.strftime('%Y-%m-%d')} {HORA_FIM}",
        freq=FREQ,
    )
    idx = idx[idx.dayofweek < 5]
    d5 = pd.DataFrame({"time": idx})
    ref = df.copy()
    ref["date_only"] = ref["time"].dt.normalize()
    d5["date_only"]  = d5["time"].dt.normalize()
    merged = d5.merge(ref[["date_only", col]], on="date_only", how="left").drop(columns=["date_only"])
    merged[col] = merged[col].ffill()
    return merged


def interpolar_diario(df: pd.DataFrame) -> pd.DataFrame:
    return df.set_index("time").sort_index().resample("D").interpolate(method="time").reset_index()


def salvar(df: pd.DataFrame, nome: str) -> bool:
    try:
        DADOS_DIR.mkdir(parents=True, exist_ok=True)
        csv_path  = DADOS_DIR / f"{nome}.csv"
        xlsx_path = DADOS_DIR / f"{nome}.xlsx"
        df.to_csv(csv_path,  sep="\t", index=False, encoding="utf-8")
        df.to_excel(xlsx_path, index=False, engine="openpyxl")
        linhas = len(df)
        kb_csv = csv_path.stat().st_size / 1024
        logger.info("[%s] %d linhas | CSV %.1f KB → %s", nome, linhas, kb_csv, csv_path)
        return True
    except Exception as e:
        logger.error("[%s] Falha ao salvar: %s", nome, e)
        return False


# ────────────────────────────────────────────────────────────────────────────
# COLETORES
# ────────────────────────────────────────────────────────────────────────────

def coletar_selic(ini: datetime, fim: datetime) -> bool:
    logger.info("─" * 50)
    logger.info("SELIC — SGS/Bacen série 432")
    try:
        r = requests.get(
            URL_SGS.format(codigo=432),
            params={"formato": "json",
                    "dataInicial": ini.strftime("%d/%m/%Y"),
                    "dataFinal":   fim.strftime("%d/%m/%Y")},
            timeout=30,
        )
        r.raise_for_status()
        df = pd.DataFrame(r.json())
        df["time"]  = pd.to_datetime(df["data"], format="%d/%m/%Y")
        df["selic"] = pd.to_numeric(df["valor"], errors="coerce")
        df = df[["time", "selic"]].dropna().sort_values("time").reset_index(drop=True)
        logger.info("  Coletado: %d obs. diárias (%s → %s)",
                    len(df), df["time"].min().date(), df["time"].max().date())
        df5 = expandir_5min(df, "selic")
        return salvar(df5, "SELIC_5min")
    except Exception as e:
        logger.error("[SELIC] %s", e)
        return False


def coletar_boc(ini: datetime, fim: datetime) -> bool:
    logger.info("─" * 50)
    logger.info("BOC_RATE — Valet API série V39079")
    try:
        serie = "V39079"
        r = requests.get(
            URL_VALET.format(serie=serie),
            params={"start_date": ini.strftime("%Y-%m-%d"),
                    "end_date":   fim.strftime("%Y-%m-%d")},
            timeout=30,
        )
        r.raise_for_status()
        obs = r.json().get("observations", [])
        recs = [
            {"time": o["d"], "boc_rate": o[serie]["v"]}
            for o in obs
            if o.get("d") and isinstance(o.get(serie), dict) and o[serie].get("v")
        ]
        if not recs:
            logger.warning("[BOC_RATE] Nenhum registro retornado.")
            return False
        df = pd.DataFrame(recs)
        df["time"]     = pd.to_datetime(df["time"])
        df["boc_rate"] = pd.to_numeric(df["boc_rate"], errors="coerce")
        df = df.dropna().sort_values("time").reset_index(drop=True)
        logger.info("  Coletado: %d obs. (%s → %s)",
                    len(df), df["time"].min().date(), df["time"].max().date())
        df5 = expandir_5min(df, "boc_rate")
        return salvar(df5, "BOC_RATE_5min")
    except Exception as e:
        logger.error("[BOC_RATE] %s", e)
        return False


def coletar_pib_brasil(ini: datetime, fim: datetime) -> bool:
    logger.info("─" * 50)
    logger.info("PIB_BRASIL — SGS/Bacen série 4380")
    try:
        r = requests.get(
            URL_SGS.format(codigo=4380),
            params={"formato": "json",
                    "dataInicial": ini.strftime("%d/%m/%Y"),
                    "dataFinal":   fim.strftime("%d/%m/%Y")},
            timeout=30,
        )
        r.raise_for_status()
        df = pd.DataFrame(r.json())
        df["time"]   = pd.to_datetime(df["data"], format="%d/%m/%Y")
        df["pib_br"] = pd.to_numeric(df["valor"], errors="coerce")
        df = df[["time", "pib_br"]].dropna().sort_values("time").reset_index(drop=True)
        logger.info("  Coletado: %d obs. trimestrais (%s → %s)",
                    len(df), df["time"].min().date(), df["time"].max().date())
        dfd = interpolar_diario(df)
        logger.info("  Interpolado: %d obs. diárias", len(dfd))
        df5 = expandir_5min(dfd, "pib_br")
        return salvar(df5, "PIB_BRASIL_5min")
    except Exception as e:
        logger.error("[PIB_BRASIL] %s", e)
        return False


def coletar_fred(series_id: str, col: str, nome: str,
                 ini: datetime, fim: datetime,
                 api_key: str, interpolar: bool = False) -> bool:
    logger.info("─" * 50)
    logger.info("%s — FRED série %s", nome, series_id)
    try:
        r = requests.get(
            URL_FRED,
            params={"series_id": series_id, "api_key": api_key,
                    "file_type": "json",
                    "observation_start": ini.strftime("%Y-%m-%d"),
                    "observation_end":   fim.strftime("%Y-%m-%d")},
            timeout=30,
        )
        r.raise_for_status()
        obs = r.json().get("observations", [])
        if not obs:
            logger.warning("[%s] Nenhuma observação retornada.", nome)
            return False
        df = pd.DataFrame(obs)
        df["time"] = pd.to_datetime(df["date"])
        df[col]    = pd.to_numeric(df["value"], errors="coerce")
        df = df[["time", col]].dropna().sort_values("time").reset_index(drop=True)
        if df.empty:
            logger.warning("[%s] Apenas valores ausentes retornados.", nome)
            return False
        logger.info("  Coletado: %d obs. (%s → %s)",
                    len(df), df["time"].min().date(), df["time"].max().date())
        if interpolar:
            df = interpolar_diario(df)
            logger.info("  Interpolado: %d obs. diárias", len(df))
        df5 = expandir_5min(df, col)
        return salvar(df5, f"{nome}_5min")
    except Exception as e:
        logger.error("[%s] %s", nome, e)
        return False


# ────────────────────────────────────────────────────────────────────────────
# PARÂMETROS
# ────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Coleta macro 5min — inline")
    p.add_argument("--data_inicio", default=None)
    p.add_argument("--data_fim",    default=None)
    p.add_argument("--fred_key", default=None if FRED_API_KEY == "SUA_CHAVE_FRED_AQUI" else FRED_API_KEY,
                   help="Chave FRED: https://fredaccount.stlouisfed.org/apikeys")
    return p.parse_args()


# ────────────────────────────────────────────────────────────────────────────
# MAIN
# ────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    str_ini = args.data_inicio or DATA_INICIO_PADRAO
    str_fim = args.data_fim    or DATA_FIM_PADRAO

    try:
        ini = datetime.strptime(str_ini, "%d/%m/%Y")
        fim = datetime.strptime(str_fim, "%d/%m/%Y")
    except ValueError:
        logger.error("Formato de data inválido. Use DD/MM/AAAA.")
        sys.exit(1)

    if ini >= fim:
        logger.error("data_inicio deve ser anterior a data_fim.")
        sys.exit(1)

    fred_key = args.fred_key
    fred_ok  = bool(fred_key)

    logger.info("=" * 50)
    logger.info("Pipeline Macro — 5 min  |  %s → %s", ini.date(), fim.date())
    if not fred_ok:
        logger.info("(sem chave FRED: Fed Funds, BoJ, PIB EUA/Japão ignorados)")
    logger.info("=" * 50)

    criar_pasta()

    res: dict[str, bool] = {}

    res["SELIC"]      = coletar_selic(ini, fim)
    res["BOC_RATE"]   = coletar_boc(ini, fim)
    res["PIB_BRASIL"] = coletar_pib_brasil(ini, fim)

    if fred_ok:
        res["FED_FUNDS"] = coletar_fred("FEDFUNDS",        "fed_funds", "FED_FUNDS", ini, fim, fred_key)
        res["BOJ_RATE"]  = coletar_fred("IRSTCI01JPM156N", "boj_rate",  "BOJ_RATE",  ini, fim, fred_key)
        res["PIB_EUA"]   = coletar_fred("GDPC1",           "pib_us",    "PIB_EUA",   ini, fim, fred_key, interpolar=True)
        res["PIB_JAPAO"] = coletar_fred("JPNRGDPEXP",      "pib_jp",    "PIB_JAPAO", ini, fim, fred_key, interpolar=True)

    logger.info("=" * 50)
    logger.info("RESUMO")
    logger.info("=" * 50)
    for var, ok in res.items():
        logger.info("  [%s] %s", "OK   " if ok else "FALHA", var)

    if DADOS_DIR.exists():
        logger.info("\nArquivos gerados:")
        for f in sorted(DADOS_DIR.glob("*.csv")):
            logger.info("  %-35s  %.1f KB", f.name, f.stat().st_size / 1024)
    logger.info("=" * 50)


if __name__ == "__main__":
    main()
