# -*- coding: utf-8 -*-
"""
coletar_pib_brasil.py

Coleta o PIB trimestral do Brasil (SGS/Bacen, série 4380), interpola
para frequência diária e expande para granularidade de 5 minutos.

Fonte  : SGS/Bacen — https://api.bcb.gov.br
Série  : 4380 (PIB trimestral)
          ⚠️  Confirmar código no portal SGS conforme a definição desejada
              (nível vs. variação, valores correntes vs. reais, etc.)
Saída  : dados_macro_5min/PIB_BRASIL_5min.csv  (sep=tab, utf-8)
          dados_macro_5min/PIB_BRASIL_5min.xlsx

Metodologia de expansão para 5 min:
    1. Coleta trimestral → interpolação temporal diária (method='time').
    2. Índice de 5 min (horário comercial, seg–sex) por forward-fill do
       valor diário interpolado.

    O PIB é tratado como fluxo contínuo — a interpolação entre dois
    trimestres já observados é economicamente razoável e não introduz
    look-ahead bias.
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
logger = logging.getLogger("pib_brasil_5min")

CAMINHO_DADOS: str = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "dados_macro_5min"
)

DATA_INICIO_PADRAO: str = "01/01/2021"
DATA_FIM_PADRAO: str = "10/11/2025"

URL_BASE_SGS: str = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{codigo}/dados"

# ⚠️ Confirmar código no SGS antes de uso em produção
PIB_BR_SERIE: int = 4380

FREQ_5MIN: str = "5min"
HORA_ABERTURA: str = "09:00"
HORA_FECHAMENTO: str = "17:55"


# ---------------------------------------------------------------------------
# PARÂMETROS
# ---------------------------------------------------------------------------

def obter_parametros() -> tuple[datetime, datetime]:
    parser = argparse.ArgumentParser(description="Coleta PIB Brasil — 5 min")
    parser.add_argument("--data_inicio", type=str, default=None)
    parser.add_argument("--data_fim",    type=str, default=None)
    args = parser.parse_args()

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
# COLETA (trimestral via SGS)
# ---------------------------------------------------------------------------

def buscar_pib_brasil_trimestral(data_inicio: datetime, data_fim: datetime) -> Optional[pd.DataFrame]:
    logger.warning(
        "Série %d (PIB Brasil) — confirmar definição exata no portal SGS "
        "antes de uso em produção.", PIB_BR_SERIE
    )

    url    = URL_BASE_SGS.format(codigo=PIB_BR_SERIE)
    params = {
        "formato":      "json",
        "dataInicial":  data_inicio.strftime("%d/%m/%Y"),
        "dataFinal":    data_fim.strftime("%d/%m/%Y"),
    }

    logger.info("Consultando SGS/Bacen — série %d (PIB Brasil trimestral)...", PIB_BR_SERIE)

    try:
        resposta = requests.get(url, params=params, timeout=30)
        resposta.raise_for_status()
        dados_json = resposta.json()

        if not dados_json:
            logger.warning("Nenhum dado retornado pelo SGS para a série %d.", PIB_BR_SERIE)
            return None

        df = pd.DataFrame(dados_json)
        df["data"]  = pd.to_datetime(df["data"], format="%d/%m/%Y")
        df["valor"] = pd.to_numeric(df["valor"], errors="coerce")
        df = df.rename(columns={"data": "time", "valor": "pib_br"})
        df = df[["time", "pib_br"]].dropna().sort_values("time").reset_index(drop=True)

        logger.info("PIB Brasil trimestral coletado: %d observações.", len(df))
        return df

    except requests.exceptions.RequestException as erro:
        logger.error("Falha na requisição ao SGS/Bacen: %s", erro)
        return None
    except (KeyError, ValueError) as erro:
        logger.error("Falha ao processar resposta do SGS/Bacen: %s", erro)
        return None


# ---------------------------------------------------------------------------
# INTERPOLAÇÃO TRIMESTRAL → DIÁRIO
# ---------------------------------------------------------------------------

def interpolar_diario(df: pd.DataFrame, coluna: str) -> pd.DataFrame:
    """Interpola de frequência trimestral para diária usando method='time'."""
    df_idx = df.set_index("time").sort_index()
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
    """
    Para cada dia útil presente na série diária, replica o valor interpolado
    em intervalos de 5 minutos (horário comercial). O preenchimento entre
    dias utiliza forward-fill para fins de semana e feriados.
    """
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
    logger.info("Coleta PIB BRASIL — granularidade 5 minutos")
    logger.info("=" * 60)

    data_inicio, data_fim = obter_parametros()

    df_trimestral = buscar_pib_brasil_trimestral(data_inicio, data_fim)
    if df_trimestral is None or df_trimestral.empty:
        logger.error("Coleta do PIB Brasil falhou. Encerrando.")
        sys.exit(1)

    df_diario = interpolar_diario(df_trimestral, "pib_br")
    df_5min   = expandir_para_5min(df_diario, "pib_br")

    sucesso = salvar(df_5min, "PIB_BRASIL_5min")

    logger.info("=" * 60)
    logger.info("[%s] PIB_BRASIL_5min", "OK" if sucesso else "FALHA")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
