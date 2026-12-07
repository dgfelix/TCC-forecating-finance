# -*- coding: utf-8 -*-
"""
1_Macro_Economic.py

Pipeline de coleta de variáveis macroeconômicas do projeto de TCC/IC.
A documentação completa (objetivo, fonte, metodologia e referências de
cada função) está centralizada no arquivo:

    1_Macro_Economic_Documentacao.md

Este arquivo contém apenas a implementação. Consulte o .md correspondente
sempre que precisar entender o racional por trás de uma função específica.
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


# ==================================================================================================
# CONFIGURAÇÃO GERAL
# ==================================================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("macro_economic")

# Diretório de saída dos dados coletados
CAMINHO_DADOS: str = r"C:\Users\Administrator\Desktop\UTF\TCC e IC\Dados\IndicesPaises"

# Chave de API do FRED (gratuita: https://fredaccount.stlouisfed.org/apikeys)
from credenciais import FRED_API_KEY  # raiz do projeto - nao versionado

# Período padrão sugerido quando o usuário não informar datas via CLI/input
DATA_INICIO_PADRAO: str = "01/01/2021"
DATA_FIM_PADRAO: str = "10/11/2025"

# Tolerância (em dias) usada nas verificações de cobertura temporal dos dados
TOLERANCIA_DIAS_COBERTURA: int = 90

URL_BASE_SGS: str = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{codigo}/dados"
URL_BASE_FRED: str = "https://api.stlouisfed.org/fred/series/observations"
URL_BASE_VALET: str = "https://www.bankofcanada.ca/valet/observations/{serie}/json"


# ==================================================================================================
# ENTRADA DE PARÂMETROS (DATA INICIAL / FINAL)
# ==================================================================================================

def obter_parametros_execucao() -> tuple[datetime, datetime]:
    """Ver documentação: seção 'obter_parametros_execucao'."""
    parser = argparse.ArgumentParser(
        description="Coleta de variáveis macroeconômicas (Selic, Fed Funds, BoJ, BoC, PIBs)."
    )
    parser.add_argument("--data_inicio", type=str, default=None, help="Data inicial no formato DD/MM/AAAA")
    parser.add_argument("--data_fim", type=str, default=None, help="Data final no formato DD/MM/AAAA")
    args = parser.parse_args()

    str_inicio = args.data_inicio
    str_fim = args.data_fim

    if str_inicio is None:
        entrada = input(f"Data inicial (DD/MM/AAAA) [padrão {DATA_INICIO_PADRAO}]: ").strip()
        str_inicio = entrada if entrada else DATA_INICIO_PADRAO

    if str_fim is None:
        entrada = input(f"Data final (DD/MM/AAAA) [padrão {DATA_FIM_PADRAO}]: ").strip()
        str_fim = entrada if entrada else DATA_FIM_PADRAO

    try:
        data_inicio = datetime.strptime(str_inicio, "%d/%m/%Y")
        data_fim = datetime.strptime(str_fim, "%d/%m/%Y")
    except ValueError:
        logger.error("Formato de data inválido. Utilize DD/MM/AAAA. Encerrando execução.")
        sys.exit(1)

    if data_inicio >= data_fim:
        logger.error("A data inicial deve ser anterior à data final. Encerrando execução.")
        sys.exit(1)

    logger.info("Período de coleta definido: %s a %s", data_inicio.date(), data_fim.date())
    return data_inicio, data_fim


# ==================================================================================================
# FUNÇÕES DE APOIO (TRATAMENTO, VERIFICAÇÃO E PERSISTÊNCIA)
# ==================================================================================================

def interpolar_diario(df: Optional[pd.DataFrame], coluna: str, metodo: str = "time") -> Optional[pd.DataFrame]:
    """Ver documentação: seção 'interpolar_diario'."""
    if df is None:
        return None

    df_indexado = df.set_index("time").sort_index()
    df_diario = df_indexado.resample("D").interpolate(method=metodo)
    df_diario = df_diario.reset_index()

    logger.info("Interpolação [%s]: %d obs. trimestrais -> %d dias", coluna, len(df), len(df_diario))
    return df_diario


def verificar_dados(
    df: Optional[pd.DataFrame],
    nome_variavel: str,
    coluna_valor: str,
    data_inicio: datetime,
    data_fim: datetime,
    tolerancia_dias: int = TOLERANCIA_DIAS_COBERTURA,
) -> bool:
    """Ver documentação: seção 'verificar_dados'."""
    if df is None:
        logger.error("[%s] Verificação falhou: DataFrame ausente (None).", nome_variavel)
        return False

    if df.empty:
        logger.error("[%s] Verificação falhou: DataFrame vazio.", nome_variavel)
        return False

    colunas_esperadas = {"time", coluna_valor}
    if not colunas_esperadas.issubset(set(df.columns)):
        logger.error("[%s] Verificação falhou: colunas esperadas %s não encontradas.", nome_variavel, colunas_esperadas)
        return False

    if df[coluna_valor].isna().any():
        n_nan = df[coluna_valor].isna().sum()
        logger.warning("[%s] %d valor(es) ausente(s) na coluna '%s' após a coleta.", nome_variavel, n_nan, coluna_valor)

    if df["time"].duplicated().any():
        n_dup = df["time"].duplicated().sum()
        logger.error("[%s] Verificação falhou: %d timestamp(s) duplicado(s).", nome_variavel, n_dup)
        return False

    if not df["time"].is_monotonic_increasing:
        logger.error("[%s] Verificação falhou: série não está ordenada cronologicamente.", nome_variavel)
        return False

    primeira_data = df["time"].min()
    ultima_data = df["time"].max()

    if (primeira_data - data_inicio).days > tolerancia_dias:
        logger.warning(
            "[%s] Primeira observação (%s) está %d dias após o início solicitado (%s). "
            "Pode ser normal se a série não existir antes dessa data na fonte.",
            nome_variavel, primeira_data.date(), (primeira_data - data_inicio).days, data_inicio.date(),
        )

    if (data_fim - ultima_data).days > tolerancia_dias:
        logger.warning(
            "[%s] Última observação (%s) está %d dias antes do fim solicitado (%s). "
            "Pode ser normal em séries com defasagem de divulgação (ex.: PIB).",
            nome_variavel, ultima_data.date(), (data_fim - ultima_data).days, data_fim.date(),
        )

    logger.info(
        "[%s] Verificação concluída: %d observações válidas (%s a %s).",
        nome_variavel, len(df), primeira_data.date(), ultima_data.date(),
    )
    return True


def salvar_dados(df: pd.DataFrame, nome_variavel: str, caminho_base: str = CAMINHO_DADOS) -> bool:
    """Ver documentação: seção 'salvar_dados'."""
    try:
        os.makedirs(caminho_base, exist_ok=True)

        caminho_csv = os.path.join(caminho_base, f"{nome_variavel}.csv")
        caminho_xlsx = os.path.join(caminho_base, f"{nome_variavel}.xlsx")

        df.to_csv(caminho_csv, sep="\t", index=False, encoding="utf-8")
        df.to_excel(caminho_xlsx, index=False, engine="openpyxl")

        logger.info("[%s] Dados salvos: %s | %s", nome_variavel, caminho_csv, caminho_xlsx)
        return True

    except Exception as erro:
        logger.error("[%s] Falha ao salvar os dados: %s", nome_variavel, erro)
        return False


def buscar_serie_fred(
    series_id: str,
    nome_variavel: str,
    api_key: str,
    data_inicio: datetime,
    data_fim: datetime,
) -> Optional[pd.DataFrame]:
    """Ver documentação: seção 'buscar_serie_fred'."""
    params = {
        "series_id": series_id,
        "api_key": api_key,
        "file_type": "json",
        "observation_start": data_inicio.strftime("%Y-%m-%d"),
        "observation_end": data_fim.strftime("%Y-%m-%d"),
    }

    logger.info("Consultando FRED - série '%s' (%s)...", series_id, nome_variavel)

    try:
        resposta = requests.get(URL_BASE_FRED, params=params, timeout=30)
        resposta.raise_for_status()
        observacoes = resposta.json().get("observations", [])

        if not observacoes:
            logger.warning("Nenhuma observação retornada pelo FRED para a série '%s'.", series_id)
            return None

        df = pd.DataFrame(observacoes)
        df["time"] = pd.to_datetime(df["date"])
        df[nome_variavel] = pd.to_numeric(df["value"], errors="coerce")
        df = df[["time", nome_variavel]].dropna().sort_values("time").reset_index(drop=True)

        if df.empty:
            logger.warning("Série '%s' retornou apenas valores ausentes no período solicitado.", series_id)
            return None

        return df

    except requests.exceptions.RequestException as erro:
        logger.error("Falha na requisição ao FRED para a série '%s': %s", series_id, erro)
        return None
    except (KeyError, ValueError) as erro:
        logger.error("Falha ao processar a resposta do FRED para a série '%s': %s", series_id, erro)
        return None


def buscar_serie_bacen_sgs(
    codigo_serie: int,
    nome_variavel: str,
    data_inicio: datetime,
    data_fim: datetime,
) -> Optional[pd.DataFrame]:
    """Ver documentação: seção 'buscar_serie_bacen_sgs'."""
    url = URL_BASE_SGS.format(codigo=codigo_serie)
    params = {
        "formato": "json",
        "dataInicial": data_inicio.strftime("%d/%m/%Y"),
        "dataFinal": data_fim.strftime("%d/%m/%Y"),
    }

    logger.info("Consultando SGS/Bacen - série %d (%s)...", codigo_serie, nome_variavel)

    try:
        resposta = requests.get(url, params=params, timeout=30)
        resposta.raise_for_status()
        dados_json = resposta.json()

        if not dados_json:
            logger.warning("Nenhum dado retornado pelo SGS para a série %d.", codigo_serie)
            return None

        df = pd.DataFrame(dados_json)
        df["data"] = pd.to_datetime(df["data"], format="%d/%m/%Y")
        df["valor"] = pd.to_numeric(df["valor"], errors="coerce")
        df = df.rename(columns={"data": "time", "valor": nome_variavel})
        df = df[["time", nome_variavel]].dropna().sort_values("time").reset_index(drop=True)

        return df

    except requests.exceptions.RequestException as erro:
        logger.error("Falha na requisição ao SGS/Bacen para a série %d: %s", codigo_serie, erro)
        return None
    except (KeyError, ValueError) as erro:
        logger.error("Falha ao processar a resposta do SGS/Bacen para a série %d: %s", codigo_serie, erro)
        return None


# ==================================================================================================
# FUNÇÕES DE COLETA (UMA POR VARIÁVEL MACROECONÔMICA)
# ==================================================================================================

def coletar_selic_bacen(data_inicio: datetime, data_fim: datetime) -> Optional[pd.DataFrame]:
    """Ver documentação: seção 'coletar_selic_bacen'."""
    nome_variavel = "SELIC"
    coluna_valor = "selic"
    codigo_serie = 432  # Meta Selic definida pelo Copom (% a.a.)

    df = buscar_serie_bacen_sgs(codigo_serie, coluna_valor, data_inicio, data_fim)

    if not verificar_dados(df, nome_variavel, coluna_valor, data_inicio, data_fim):
        return None

    salvar_dados(df, nome_variavel)
    return df


def coletar_fed_funds_fred(data_inicio: datetime, data_fim: datetime, api_key: str) -> Optional[pd.DataFrame]:
    """Ver documentação: seção 'coletar_fed_funds_fred'."""
    nome_variavel = "FED_FUNDS"
    coluna_valor = "fed_funds"
    series_id = "FEDFUNDS"  # Effective Federal Funds Rate (mensal)

    df = buscar_serie_fred(series_id, coluna_valor, api_key, data_inicio, data_fim)

    if not verificar_dados(df, nome_variavel, coluna_valor, data_inicio, data_fim):
        return None

    salvar_dados(df, nome_variavel)
    return df


def coletar_boj_fred(data_inicio: datetime, data_fim: datetime, api_key: str) -> Optional[pd.DataFrame]:
    """Ver documentação: seção 'coletar_boj_fred'."""
    nome_variavel = "BOJ_RATE"
    coluna_valor = "boj_rate"
    series_id = "IRSTCI01JPM156N"  # ATENÇÃO: confirmar no FRED antes de uso em produção

    logger.warning("[%s] Identificador de série '%s' requer validação manual no FRED.", nome_variavel, series_id)

    df = buscar_serie_fred(series_id, coluna_valor, api_key, data_inicio, data_fim)

    if not verificar_dados(df, nome_variavel, coluna_valor, data_inicio, data_fim):
        return None

    salvar_dados(df, nome_variavel)
    return df


def coletar_boc_valet(data_inicio: datetime, data_fim: datetime) -> Optional[pd.DataFrame]:
    """Ver documentação: seção 'coletar_boc_valet'."""
    nome_variavel = "BOC_RATE"
    coluna_valor = "boc_rate"
    serie_valet = "V39079"  # Target for the overnight rate

    url = URL_BASE_VALET.format(serie=serie_valet)
    params = {
        "start_date": data_inicio.strftime("%Y-%m-%d"),
        "end_date": data_fim.strftime("%Y-%m-%d"),
    }

    logger.info("Consultando Valet API/BoC - série '%s'...", serie_valet)

    df = None
    try:
        resposta = requests.get(url, params=params, timeout=30)
        resposta.raise_for_status()
        observacoes = resposta.json().get("observations", [])

        registros = []
        for obs in observacoes:
            data_str = obs.get("d")
            valor_dict = obs.get(serie_valet, {})
            valor_str = valor_dict.get("v") if isinstance(valor_dict, dict) else None
            if data_str is not None and valor_str is not None:
                registros.append({"time": data_str, coluna_valor: valor_str})

        if registros:
            df = pd.DataFrame(registros)
            df["time"] = pd.to_datetime(df["time"])
            df[coluna_valor] = pd.to_numeric(df[coluna_valor], errors="coerce")
            df = df.dropna().sort_values("time").reset_index(drop=True)

    except requests.exceptions.RequestException as erro:
        logger.error("Falha na requisição à Valet API do BoC: %s", erro)
    except (KeyError, ValueError) as erro:
        logger.error("Falha ao processar a resposta da Valet API do BoC: %s", erro)

    if not verificar_dados(df, nome_variavel, coluna_valor, data_inicio, data_fim):
        return None

    salvar_dados(df, nome_variavel)
    return df


def coletar_pib_brasil(data_inicio: datetime, data_fim: datetime) -> Optional[pd.DataFrame]:
    """Ver documentação: seção 'coletar_pib_brasil'."""
    nome_variavel = "PIB_BRASIL"
    coluna_valor = "pib_br"
    codigo_serie = 4380  # ATENÇÃO: confirmar definição exata no SGS

    df_trimestral = buscar_serie_bacen_sgs(codigo_serie, coluna_valor, data_inicio, data_fim)

    if not verificar_dados(df_trimestral, f"{nome_variavel} (trimestral)", coluna_valor, data_inicio, data_fim):
        return None

    df_diario = interpolar_diario(df_trimestral, coluna_valor)

    if not verificar_dados(df_diario, nome_variavel, coluna_valor, data_inicio, data_fim):
        return None

    salvar_dados(df_diario, nome_variavel)
    return df_diario


def coletar_pib_eua(data_inicio: datetime, data_fim: datetime, api_key: str) -> Optional[pd.DataFrame]:
    """Ver documentação: seção 'coletar_pib_eua'."""
    nome_variavel = "PIB_EUA"
    coluna_valor = "pib_us"
    series_id = "GDPC1"  # Real Gross Domestic Product (trimestral)

    df_trimestral = buscar_serie_fred(series_id, coluna_valor, api_key, data_inicio, data_fim)

    if not verificar_dados(df_trimestral, f"{nome_variavel} (trimestral)", coluna_valor, data_inicio, data_fim):
        return None

    df_diario = interpolar_diario(df_trimestral, coluna_valor)

    if not verificar_dados(df_diario, nome_variavel, coluna_valor, data_inicio, data_fim):
        return None

    salvar_dados(df_diario, nome_variavel)
    return df_diario


def coletar_pib_japao(data_inicio: datetime, data_fim: datetime, api_key: str) -> Optional[pd.DataFrame]:
    """Ver documentação: seção 'coletar_pib_japao'."""
    nome_variavel = "PIB_JAPAO"
    coluna_valor = "pib_jp"
    series_id = "JPNRGDPEXP"  # ATENÇÃO: confirmar no FRED antes de uso em produção

    logger.warning("[%s] Identificador de série '%s' requer validação manual no FRED.", nome_variavel, series_id)

    df_trimestral = buscar_serie_fred(series_id, coluna_valor, api_key, data_inicio, data_fim)

    if not verificar_dados(df_trimestral, f"{nome_variavel} (trimestral)", coluna_valor, data_inicio, data_fim):
        return None

    df_diario = interpolar_diario(df_trimestral, coluna_valor)

    if not verificar_dados(df_diario, nome_variavel, coluna_valor, data_inicio, data_fim):
        return None

    salvar_dados(df_diario, nome_variavel)
    return df_diario


# ==================================================================================================
# EXECUÇÃO PRINCIPAL
# ==================================================================================================

def main() -> None:
    logger.info("=" * 70)
    logger.info("Pipeline de coleta de variáveis macroeconômicas")
    logger.info("=" * 70)

    data_inicio, data_fim = obter_parametros_execucao()

    fred_disponivel = FRED_API_KEY != "SUA_CHAVE_FRED_AQUI"
    if not fred_disponivel:
        logger.warning(
            "FRED_API_KEY não configurada. As coletas dependentes do FRED "
            "(Fed Funds, BoJ, PIB EUA, PIB Japão) serão ignoradas nesta execução."
        )

    resultados: dict[str, bool] = {}

    logger.info("-" * 70)
    resultados["SELIC"] = coletar_selic_bacen(data_inicio, data_fim) is not None

    logger.info("-" * 70)
    resultados["BOC_RATE"] = coletar_boc_valet(data_inicio, data_fim) is not None

    logger.info("-" * 70)
    resultados["PIB_BRASIL"] = coletar_pib_brasil(data_inicio, data_fim) is not None

    if fred_disponivel:
        logger.info("-" * 70)
        resultados["FED_FUNDS"] = coletar_fed_funds_fred(data_inicio, data_fim, FRED_API_KEY) is not None

        logger.info("-" * 70)
        resultados["BOJ_RATE"] = coletar_boj_fred(data_inicio, data_fim, FRED_API_KEY) is not None

        logger.info("-" * 70)
        resultados["PIB_EUA"] = coletar_pib_eua(data_inicio, data_fim, FRED_API_KEY) is not None

        logger.info("-" * 70)
        resultados["PIB_JAPAO"] = coletar_pib_japao(data_inicio, data_fim, FRED_API_KEY) is not None

    logger.info("=" * 70)
    logger.info("Resumo da execução:")
    for nome_variavel, sucesso in resultados.items():
        status = "OK" if sucesso else "FALHA"
        logger.info("  [%s] %s", status, nome_variavel)
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
