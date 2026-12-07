# -*- coding: utf-8 -*-
"""
coletar_pib_japao.py

Coleta o PIB real trimestral do Japão (FRED, série JPNRGDPEXP), interpola
para frequência diária e expande para granularidade de 5 minutos.

Fonte  : FRED — https://fred.stlouisfed.org (chave gratuita necessária)
Série  : JPNRGDPEXP (Real GDP, Japan)
          ⚠️  Validação pendente — confirmar em
              https://fred.stlouisfed.org/search?st=japan+real+gdp
Saída  : dados_macro_5min/PIB_JAPAO_5min.csv  (sep=tab, utf-8)
          dados_macro_5min/PIB_JAPAO_5min.xlsx

Metodologia de expansão para 5 min:
    1. Coleta trimestral → interpolação temporal diária (method='time').
    2. Índice de 5 min (horário comercial, seg–sex) por forward-fill do
       valor diário interpolado.

Configuração necessária:
    Substitua FRED_API_KEY pelo token obtido em
    https://fredaccount.stlouisfed.org/apikeys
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
logger = logging.getLogger("pib_japao_5min")

CAMINHO_DADOS: str = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "dados_macro_5min"
)

import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from credenciais import FRED_API_KEY  # raiz do projeto - nao versionado

DATA_INICIO_PADRAO: str = "01/01/2021"
DATA_FIM_PADRAO: str = "10/11/2025"

URL_BASE_FRED: str = "https://api.stlouisfed.org/fred/series/observations"

# ⚠️ Confirmar este identificador no FRED antes de uso em produção
PIB_JP_SERIES_ID: str = "JPNRGDPEXP"

FREQ_5MIN: str = "5min"
HORA_ABERTURA: str = "09:00"
HORA_FECHAMENTO: str = "17:55"


# ---------------------------------------------------------------------------
# PARÂMETROS
# ---------------------------------------------------------------------------

def obter_parametros() -> tuple[datetime, datetime]:
    parser = argparse.ArgumentParser(description="Coleta PIB Japão — 5 min")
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
# COLETA (trimestral via FRED)
# ---------------------------------------------------------------------------

def buscar_pib_japao_trimestral(data_inicio: datetime, data_fim: datetime) -> Optional[pd.DataFrame]:
    if FRED_API_KEY == "SUA_CHAVE_FRED_AQUI":
        logger.error(
            "FRED_API_KEY não configurada. Obtenha uma chave gratuita em "
            "https://fredaccount.stlouisfed.org/apikeys"
        )
        return None

    logger.warning(
        "Série '%s' (PIB Japão) — confirmar identificador em "
        "https://fred.stlouisfed.org/search?st=japan+real+gdp",
        PIB_JP_SERIES_ID,
    )

    params = {
        "series_id":         PIB_JP_SERIES_ID,
        "api_key":           FRED_API_KEY,
        "file_type":         "json",
        "observation_start": data_inicio.strftime("%Y-%m-%d"),
        "observation_end":   data_fim.strftime("%Y-%m-%d"),
    }

    logger.info("Consultando FRED — série %s (PIB Japão trimestral)...", PIB_JP_SERIES_ID)

    try:
        resposta = requests.get(URL_BASE_FRED, params=params, timeout=30)
        resposta.raise_for_status()
        observacoes = resposta.json().get("observations", [])

        if not observacoes:
            logger.warning("Nenhuma observação retornada para '%s'.", PIB_JP_SERIES_ID)
            return None

        df = pd.DataFrame(observacoes)
        df["time"]   = pd.to_datetime(df["date"])
        df["pib_jp"] = pd.to_numeric(df["value"], errors="coerce")
        df = df[["time", "pib_jp"]].dropna().sort_values("time").reset_index(drop=True)

        if df.empty:
            logger.warning("Série '%s' retornou apenas valores ausentes.", PIB_JP_SERIES_ID)
            return None

        logger.info("PIB Japão trimestral coletado: %d observações.", len(df))
        return df

    except requests.exceptions.RequestException as erro:
        logger.error("Falha na requisição ao FRED: %s", erro)
        return None
    except (KeyError, ValueError) as erro:
        logger.error("Falha ao processar resposta do FRED: %s", erro)
        return None


# ---------------------------------------------------------------------------
# INTERPOLAÇÃO TRIMESTRAL → DIÁRIO
# ---------------------------------------------------------------------------

def interpolar_diario(df: pd.DataFrame, coluna: str) -> pd.DataFrame:
    df_idx    = df.set_index("time").sort_index()
    df_diario = df_idx.resample("D").interpolate(method="time")
    df_diario = df_diario.reset_index()

    logger.info(
        "Interpolação [%s]: %d obs. trimestrais → %d dias.",
        coluna, len(df), len(df_diario),
    )
    return df_diario


# ---------------------------------------------------------------------------
# EXPANSÃO PARA 5 MINUTOS
# ---------------------------------------------------------------------------

def expandir_para_5min(df_diario: pd.DataFrame, coluna: str) -> pd.DataFrame:
    data_inicio = df_diario["time"].min()
    data_fim    = df_diario["time"].max()

    idx_5min = pd.date_range(
        start=data_inicio.strftime("%Y-%m-%d") + " " + HORA_ABERTURA,
        end=  data_fim.strftime("%Y-%m-%d")    + " " + HORA_FECHAMENTO,
        freq=FREQ_5MIN,
    )
    idx_5min = idx_5min[idx_5min.dayofweek < 5]

    df_5min = pd.DataFrame({"time": idx_5min})

    df_ref = df_diario.copy()
    df_ref["date_only"] = df_ref["time"].dt.normalize()
    df_5min["date_only"] = df_5min["time"].dt.normalize()

    df_merged = df_5min.merge(df_ref[["date_only", coluna]], on="date_only", how="left")
    df_merged = df_merged.drop(columns=["date_only"])
    df_merged[coluna] = df_merged[coluna].ffill()

    logger.info("Série expandida para 5 min: %d instantes.", len(df_merged))
    return df_merged


# ---------------------------------------------------------------------------
# PERSISTÊNCIA
# ---------------------------------------------------------------------------

def salvar(df: pd.DataFrame, nome: str) -> bool:
    try:
        os.makedirs(CAMINHO_DADOS, exist_ok=True)

        caminho_csv  = os.path.join(CAMINHO_DADOS, f"{nome}.csv")
        caminho_xlsx = os.path.join(CAMINHO_DADOS, f"{nome}.xlsx")

        df.to_csv(caminho_csv,  sep="\t", index=False, encoding="utf-8")
        df.to_excel(caminho_xlsx, index=False, engine="openpyxl")

        logger.info("Dados salvos:\n  CSV : %s\n  XLSX: %s", caminho_csv, caminho_xlsx)
        return True

    except Exception as erro:
        logger.error("Falha ao salvar os dados: %s", erro)
        return False


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main() -> None:
    logger.info("=" * 60)
    logger.info("Coleta PIB JAPÃO — granularidade 5 minutos")
    logger.info("=" * 60)

    data_inicio, data_fim = obter_parametros()

    df_trimestral = buscar_pib_japao_trimestral(data_inicio, data_fim)
    if df_trimestral is None or df_trimestral.empty:
        logger.error("Coleta do PIB Japão falhou. Encerrando.")
        sys.exit(1)

    df_diario = interpolar_diario(df_trimestral, "pib_jp")
    df_5min   = expandir_para_5min(df_diario, "pib_jp")

    sucesso = salvar(df_5min, "PIB_JAPAO_5min")

    logger.info("=" * 60)
    logger.info("[%s] PIB_JAPAO_5min", "OK" if sucesso else "FALHA")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
