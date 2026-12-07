# -*- coding: utf-8 -*-
"""
coletar_boc.py

Coleta a taxa-alvo do overnight do Bank of Canada (BoC) via Valet API
e expande para granularidade de 5 minutos via forward-fill.

Fonte  : Valet API — https://www.bankofcanada.ca/valet/docs
Série  : V39079 (Target for the overnight rate)
          ⚠️  Confirmar vigência do código V39079 na documentação oficial.
Saída  : dados_macro_5min/BOC_RATE_5min.csv  (sep=tab, utf-8)
          dados_macro_5min/BOC_RATE_5min.xlsx

Metodologia de expansão para 5 min:
    A taxa do BoC é uma decisão discreta (reuniões periódicas do Governing
    Council). O valor vigente é mantido via forward-fill até a próxima
    decisão — nenhuma interpolação é aplicada.

Sem chave de API necessária.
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
logger = logging.getLogger("boc_5min")

CAMINHO_DADOS: str = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "dados_macro_5min"
)

DATA_INICIO_PADRAO: str = "01/01/2021"
DATA_FIM_PADRAO: str = "10/11/2025"

URL_BASE_VALET: str = "https://www.bankofcanada.ca/valet/observations/{serie}/json"

# ⚠️ Confirmar vigência do código antes de uso em produção
BOC_SERIE: str = "V39079"

FREQ_5MIN: str = "5min"
HORA_ABERTURA: str = "09:00"
HORA_FECHAMENTO: str = "17:55"


# ---------------------------------------------------------------------------
# PARÂMETROS
# ---------------------------------------------------------------------------

def obter_parametros() -> tuple[datetime, datetime]:
    parser = argparse.ArgumentParser(description="Coleta BoC Rate — 5 min")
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
# COLETA
# ---------------------------------------------------------------------------

def buscar_boc(data_inicio: datetime, data_fim: datetime) -> Optional[pd.DataFrame]:
    logger.warning(
        "Série '%s' (BoC Overnight Rate) — confirmar vigência do código em "
        "https://www.bankofcanada.ca/valet/docs antes de uso em produção.",
        BOC_SERIE,
    )

    url    = URL_BASE_VALET.format(serie=BOC_SERIE)
    params = {
        "start_date": data_inicio.strftime("%Y-%m-%d"),
        "end_date":   data_fim.strftime("%Y-%m-%d"),
    }

    logger.info("Consultando Valet API/BoC — série '%s'...", BOC_SERIE)

    try:
        resposta = requests.get(url, params=params, timeout=30)
        resposta.raise_for_status()
        observacoes = resposta.json().get("observations", [])

        registros = []
        for obs in observacoes:
            data_str   = obs.get("d")
            valor_dict = obs.get(BOC_SERIE, {})
            valor_str  = valor_dict.get("v") if isinstance(valor_dict, dict) else None
            if data_str is not None and valor_str is not None:
                registros.append({"time": data_str, "boc_rate": valor_str})

        if not registros:
            logger.warning("Nenhum registro retornado pela Valet API para '%s'.", BOC_SERIE)
            return None

        df = pd.DataFrame(registros)
        df["time"]     = pd.to_datetime(df["time"])
        df["boc_rate"] = pd.to_numeric(df["boc_rate"], errors="coerce")
        df = df.dropna().sort_values("time").reset_index(drop=True)

        logger.info("BoC Rate coletado: %d observações (%s a %s).",
                    len(df), df["time"].min().date(), df["time"].max().date())
        return df

    except requests.exceptions.RequestException as erro:
        logger.error("Falha na requisição à Valet API do BoC: %s", erro)
        return None
    except (KeyError, ValueError) as erro:
        logger.error("Falha ao processar resposta da Valet API do BoC: %s", erro)
        return None


# ---------------------------------------------------------------------------
# EXPANSÃO PARA 5 MINUTOS
# ---------------------------------------------------------------------------

def expandir_para_5min(df_fonte: pd.DataFrame, coluna: str) -> pd.DataFrame:
    data_inicio = df_fonte["time"].min()
    data_fim    = df_fonte["time"].max()

    idx_5min = pd.date_range(
        start=data_inicio.strftime("%Y-%m-%d") + " " + HORA_ABERTURA,
        end=  data_fim.strftime("%Y-%m-%d")    + " " + HORA_FECHAMENTO,
        freq=FREQ_5MIN,
    )
    idx_5min = idx_5min[idx_5min.dayofweek < 5]

    df_5min = pd.DataFrame({"time": idx_5min})

    df_ref = df_fonte.copy()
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
    logger.info("Coleta BOC RATE — granularidade 5 minutos")
    logger.info("=" * 60)

    data_inicio, data_fim = obter_parametros()

    df_fonte = buscar_boc(data_inicio, data_fim)
    if df_fonte is None or df_fonte.empty:
        logger.error("Coleta da BoC Rate falhou. Encerrando.")
        sys.exit(1)

    df_5min = expandir_para_5min(df_fonte, "boc_rate")
    sucesso = salvar(df_5min, "BOC_RATE_5min")

    logger.info("=" * 60)
    logger.info("[%s] BOC_RATE_5min", "OK" if sucesso else "FALHA")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
