# -*- coding: utf-8 -*-
"""
coletar_selic.py

Coleta a Meta da Taxa Selic (SGS/Bacen, série 432) e expande para
granularidade de 5 minutos via forward-fill.

Fonte  : SGS/Bacen — https://api.bcb.gov.br
Série  : 432 (Meta Selic definida pelo Copom, % a.a.)
Saída  : dados_macro_5min/SELIC_5min.csv  (sep=tab, utf-8)
          dados_macro_5min/SELIC_5min.xlsx

Metodologia de expansão para 5 min:
    A Selic é uma decisão discreta do Copom (≈ a cada 45 dias). O valor
    vigente permanece constante até a próxima decisão, portanto o
    forward-fill é o tratamento correto — nenhuma interpolação é aplicada.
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
logger = logging.getLogger("selic_5min")

CAMINHO_DADOS: str = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "dados_macro_5min"
)

DATA_INICIO_PADRAO: str = "01/01/2021"
DATA_FIM_PADRAO: str = "10/11/2025"

URL_BASE_SGS: str = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{codigo}/dados"

FREQ_5MIN: str = "5min"   # alias pandas para 5 minutos
HORA_ABERTURA: str = "09:00"
HORA_FECHAMENTO: str = "17:55"


# ---------------------------------------------------------------------------
# PARÂMETROS
# ---------------------------------------------------------------------------

def obter_parametros() -> tuple[datetime, datetime]:
    parser = argparse.ArgumentParser(description="Coleta Selic — 5 min")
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
# COLETA (diária via SGS)
# ---------------------------------------------------------------------------

def buscar_selic_diario(data_inicio: datetime, data_fim: datetime) -> Optional[pd.DataFrame]:
    url    = URL_BASE_SGS.format(codigo=432)
    params = {
        "formato":      "json",
        "dataInicial":  data_inicio.strftime("%d/%m/%Y"),
        "dataFinal":    data_fim.strftime("%d/%m/%Y"),
    }

    logger.info("Consultando SGS/Bacen — série 432 (Selic)...")

    try:
        resposta = requests.get(url, params=params, timeout=30)
        resposta.raise_for_status()
        dados_json = resposta.json()

        if not dados_json:
            logger.warning("Nenhum dado retornado pelo SGS para a série 432.")
            return None

        df = pd.DataFrame(dados_json)
        df["data"]  = pd.to_datetime(df["data"], format="%d/%m/%Y")
        df["valor"] = pd.to_numeric(df["valor"], errors="coerce")
        df = df.rename(columns={"data": "time", "valor": "selic"})
        df = df[["time", "selic"]].dropna().sort_values("time").reset_index(drop=True)

        logger.info("Selic diária coletada: %d observações (%s a %s).",
                    len(df), df["time"].min().date(), df["time"].max().date())
        return df

    except requests.exceptions.RequestException as erro:
        logger.error("Falha na requisição ao SGS/Bacen: %s", erro)
        return None
    except (KeyError, ValueError) as erro:
        logger.error("Falha ao processar resposta do SGS/Bacen: %s", erro)
        return None


# ---------------------------------------------------------------------------
# EXPANSÃO PARA 5 MINUTOS
# ---------------------------------------------------------------------------

def expandir_para_5min(df_diario: pd.DataFrame) -> pd.DataFrame:
    """
    Cria um índice de 5 minutos no horário comercial (09:00–17:55) para
    cada dia útil do período e faz forward-fill do valor diário da Selic.

    O valor da Selic é constante dentro do dia — a variação ocorre apenas
    quando o Copom anuncia uma nova meta.
    """
    data_inicio = df_diario["time"].min()
    data_fim    = df_diario["time"].max()

    # Gera todos os instantes de 5 min no horário comercial
    idx_5min = pd.date_range(
        start=data_inicio.strftime("%Y-%m-%d") + " " + HORA_ABERTURA,
        end=  data_fim.strftime("%Y-%m-%d")    + " " + HORA_FECHAMENTO,
        freq=FREQ_5MIN,
    )

    # Mantém apenas dias de semana (Mon=0 … Fri=4)
    idx_5min = idx_5min[idx_5min.dayofweek < 5]

    df_5min = pd.DataFrame({"time": idx_5min})

    # Converte a série diária para timestamp de meia-noite (para merge)
    df_ref = df_diario.copy()
    df_ref["date_only"] = df_ref["time"].dt.normalize()

    df_5min["date_only"] = df_5min["time"].dt.normalize()

    df_merged = df_5min.merge(df_ref[["date_only", "selic"]], on="date_only", how="left")
    df_merged = df_merged.drop(columns=["date_only"])

    # Forward-fill: mantém o último valor da Selic até nova decisão do Copom
    df_merged["selic"] = df_merged["selic"].ffill()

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
    logger.info("Coleta SELIC — granularidade 5 minutos")
    logger.info("=" * 60)

    data_inicio, data_fim = obter_parametros()

    df_diario = buscar_selic_diario(data_inicio, data_fim)
    if df_diario is None or df_diario.empty:
        logger.error("Coleta da Selic falhou. Encerrando.")
        sys.exit(1)

    df_5min = expandir_para_5min(df_diario)

    sucesso = salvar(df_5min, "SELIC_5min")

    logger.info("=" * 60)
    logger.info("[%s] SELIC_5min", "OK" if sucesso else "FALHA")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
