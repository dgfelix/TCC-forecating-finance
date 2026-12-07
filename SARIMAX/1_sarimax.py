# -*- coding: utf-8 -*-
"""
1_sarimax.py

Ajuste e avaliação de modelos SARIMAX sobre os dados tratados por
`Tratamento/1_tratamento.py`.

Entrada:  {SIMBOLO}_{TIMEFRAME}_tratado.csv
Saída:    {SIMBOLO}_{TIMEFRAME}_{VERSAO}_metricas.json
          {SIMBOLO}_{TIMEFRAME}_{VERSAO}_previsoes.csv
          {SIMBOLO}_{TIMEFRAME}_{VERSAO}_resumo.txt

Organização interna (seções numeradas, na ordem de execução):

    §1   CONFIGURAÇÃO
    §2   RECEITAS DE DADOS      — A/B/C/D: alvo, ordem de diferenciação, exógenas
    §3   CARGA
    §4   FEATURES DE CALENDÁRIO — Fourier + fração da semana
    §5   MONTAGEM               — y, X, defasagem, aquecimento
    §6   DIVISÃO TEMPORAL       — treino / validação / teste com purga
    §7   ESCALONAMENTO          — ajustado SOMENTE no treino
    §8   DIAGNÓSTICO            — ADF e KPSS
    §9   BASELINES              — random walk e variantes
    §10  SELEÇÃO DE ORDEM       — grid de AIC
    §11  AJUSTE E WALK-FORWARD
    §12  MÉTRICAS
    §13  AVALIAÇÃO POR RSI
    §14  PERSISTÊNCIA
    §15  ORQUESTRAÇÃO / CLI

Uso:
    python 1_sarimax.py --entrada "..\\Tratamento\\dados_tratados\\EURUSD_H4_tratado.csv"
    python 1_sarimax.py --entrada "...csv" --versao C --horizonte 1
    python 1_sarimax.py --entrada "...csv" --versao B --auto --fourier 3

Dependências: pandas, numpy, statsmodels.
"""

from __future__ import annotations

import sys
import json
import logging
import argparse
import warnings
import itertools
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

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

# Proporções do corte temporal.
FRACAO_TREINO, FRACAO_VALIDACAO = 0.70, 0.15

# Grade de ordens testadas quando --auto está ativo.
GRADE_P = (0, 1, 2)
GRADE_Q = (0, 1, 2)

JANELA_RSI_AVALIACAO = 14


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
        "descricao": "Nível de preço, diferenciação dentro do modelo (d=1)",
        "alvo": "close",
        "d": 1,
        "natureza": "nivel",
        "exogenas": ["high", "low", "sma_curta", "sma_longa", "atr", "bb_pct"],
    },
    "B": {
        "descricao": "Retorno logarítmico, exógenas adimensionais (d=0)",
        "alvo": "log_return",
        "d": 0,
        "natureza": "retorno",
        "exogenas": ["dist_sma_curta", "dist_sma_longa", "vol_longa",
                     "atr_pct", "bb_pct", "amplitude"],
    },
    "C": {
        # O alvo é a amplitude DA BARRA, não um desvio móvel. Um desvio de 50
        # barras compartilha 49 observações com o valor anterior, então é quase
        # uma série integrada e o random walk já é ótimo ali — não sobra nada
        # para o modelo explicar. A amplitude por barra não tem sobreposição:
        # é ruidosa, é um estimador de volatilidade (família Parkinson) e é
        # onde a previsão agrega de fato.
        "descricao": "Amplitude da barra como alvo — proxy de volatilidade (d=0)",
        "alvo": "amplitude",
        "d": 0,
        "natureza": "nivel",
        "exogenas": ["vol_longa", "atr_pct", "spread", "dist_sma_curta"],
    },
    "D": {
        "descricao": "Retorno com diferencial de juros (requer coleta macro)",
        "alvo": "log_return",
        "d": 0,
        "natureza": "retorno",
        "exogenas": ["dif_juros", "dias_desde_mudanca", "dist_sma_curta", "vol_longa"],
    },
}

# Nome lógico -> prefixo procurado no arquivo tratado. Quando há mais de uma janela
# disponível (sma_12 e sma_50), "curta" pega a menor e "longa" a maior.
MAPA_COLUNAS: dict[str, tuple[str, str]] = {
    "close":           ("close", "exato"),
    "high":            ("high", "exato"),
    "low":             ("low", "exato"),
    "spread":          ("spread", "exato"),
    "corpo":           ("corpo", "exato"),
    "amplitude":       ("amplitude", "exato"),
    "log_return":      ("log_return", "exato"),
    "sma_curta":       ("sma_", "menor"),
    "sma_longa":       ("sma_", "maior"),
    "dist_sma_curta":  ("dist_sma_", "menor"),
    "dist_sma_longa":  ("dist_sma_", "maior"),
    "vol_curta":       ("vol_realizada_", "menor"),
    "vol_longa":       ("vol_realizada_", "maior"),
    "atr":             ("atr_", "menor"),
    "atr_pct":         ("atr_pct_", "menor"),
    "bb_pct":          ("bb_pct_", "menor"),
    "dif_juros":       ("dif_juros", "exato"),
    "dias_desde_mudanca": ("dias_desde_mudanca", "exato"),
}


# ==========================================================================================
# §3  CARGA
# ==========================================================================================

def carregar(caminho: Path) -> tuple[pd.DataFrame, str, str]:
    """Lê o CSV tratado e devolve (df indexado por tempo, símbolo, timeframe)."""
    df = pd.read_csv(caminho, sep="\t", encoding="utf-8")
    if "time" not in df.columns:
        raise ValueError(f"{caminho.name} não parece saída de 1_tratamento.py.")

    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df = df.dropna(subset=["time"]).set_index("time").sort_index()

    simbolo = str(df["symbol"].iloc[0]) if "symbol" in df.columns else caminho.stem
    timeframe = str(df["timeframe"].iloc[0]) if "timeframe" in df.columns else "?"

    logger.info("Carregado: %s %s | %d barras | %s -> %s",
                simbolo, timeframe, len(df), df.index.min(), df.index.max())
    return df, simbolo, timeframe


def _numero_da_janela(nome: str, prefixo: str) -> int:
    """Extrai o número final do nome da coluna (sma_50 -> 50)."""
    try:
        return int(nome[len(prefixo):].split("_")[0])
    except (ValueError, IndexError):
        return 0


def resolver_colunas(df: pd.DataFrame, logicos: Sequence[str]) -> dict[str, str]:
    """Traduz nomes lógicos da receita para os nomes reais presentes no arquivo.

    Existe para o script sobreviver a renomeações: se as janelas migrarem de
    `sma_12`/`sma_50` para `sma_dia`/`sma_semana`, o seletor "menor"/"maior"
    deixa de funcionar e o script avisa qual coluna faltou, em vez de quebrar
    com KeyError no meio do ajuste.
    """
    resolvidas: dict[str, str] = {}

    for logico in logicos:
        if logico not in MAPA_COLUNAS:
            logger.warning("  Nome lógico desconhecido, ignorado: %s", logico)
            continue

        prefixo, modo = MAPA_COLUNAS[logico]

        if modo == "exato":
            if prefixo in df.columns:
                resolvidas[logico] = prefixo
            else:
                logger.warning("  Coluna ausente, ignorada: %s", prefixo)
            continue

        # Modo "menor"/"maior": procura todas as variantes do prefixo.
        # `atr_` casaria com `atr_pct_14`, por isso a exclusão explícita.
        candidatas = [c for c in df.columns
                      if c.startswith(prefixo) and not c.startswith(prefixo + "pct")]
        if not candidatas:
            logger.warning("  Nenhuma coluna com prefixo '%s' — %s ignorado.", prefixo, logico)
            continue

        escolhida = (min if modo == "menor" else max)(
            candidatas, key=lambda c: _numero_da_janela(c, prefixo))
        resolvidas[logico] = escolhida

    return resolvidas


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
    """Monta o bloco de exógenas de calendário adequado ao timeframe."""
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

def montar(df: pd.DataFrame, receita: dict, timeframe: str,
           k_fourier: int, horizonte: int) -> tuple[pd.Series, pd.DataFrame, dict]:
    """Constrói y e X segundo a receita, com as exógenas já defasadas.

    A DEFASAGEM é o ponto central desta função. O SARIMAX usa x[t] para explicar
    y[t], e não defasa nada por conta própria. Como `high`, `low`, médias e
    indicadores de uma barra só existem depois que ela fecha, usá-los
    contemporaneamente produz um ajuste excelente e uma previsão impossível.
    Tudo que deriva de preço entra deslocado em `horizonte` barras; só o
    calendário fica contemporâneo, porque é conhecido no futuro.
    """
    alvo_logico = receita["alvo"]
    mapa_alvo = resolver_colunas(df, [alvo_logico])
    if alvo_logico not in mapa_alvo:
        raise ValueError(f"Coluna alvo '{alvo_logico}' não encontrada no arquivo.")
    coluna_alvo = mapa_alvo[alvo_logico]

    y = df[coluna_alvo].astype(float).copy()
    y.name = coluna_alvo

    logger.info("Alvo: %s (%s, d=%d)", coluna_alvo, receita["natureza"], receita["d"])

    # --- Exógenas derivadas de preço, defasadas ------------------------------------------
    mapa_exog = filtrar_proibidas(resolver_colunas(df, receita["exogenas"]))
    if mapa_exog:
        logger.info("Exógenas de preço (defasadas em %d): %s",
                    horizonte, ", ".join(mapa_exog.values()))
        X_preco = df[list(mapa_exog.values())].astype(float).shift(horizonte)
    else:
        logger.warning("Nenhuma exógena de preço disponível — só calendário.")
        X_preco = pd.DataFrame(index=df.index)

    # --- Calendário, contemporâneo -------------------------------------------------------
    X_cal = montar_calendario(df.index, timeframe, k_fourier)

    X = pd.concat([X_preco, X_cal], axis=1)

    # Uma coluna inteiramente NaN zeraria o dataset no corte abaixo. Isso indica
    # defeito a montante (indicador que não foi calculado), não dado faltante —
    # então a coluna sai com aviso, em vez de levar a série junto.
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
        "exogenas_calendario": list(X_cal.columns),
        "linhas_descartadas": descartadas,
        "horizonte": horizonte,
    }
    return y, X, info


# ==========================================================================================
# §6  DIVISÃO TEMPORAL
# ==========================================================================================

def dividir(y: pd.Series, X: pd.DataFrame, horizonte: int) -> dict[str, slice]:
    """Corta a série em treino / validação / teste, em ordem cronológica.

    A PURGA de `horizonte` barras entre os blocos existe porque a última
    observação do treino e a primeira do teste compartilham janelas de
    indicador. Sem o vão, parte do teste já foi vista pelo modelo.

    Nunca embaralhar: a ordem temporal é a informação.
    """
    n = len(y)
    fim_treino = int(n * FRACAO_TREINO)
    fim_validacao = int(n * (FRACAO_TREINO + FRACAO_VALIDACAO))

    cortes = {
        "treino": slice(0, fim_treino),
        "validacao": slice(fim_treino + horizonte, fim_validacao),
        "teste": slice(fim_validacao + horizonte, n),
    }

    for nome, corte in cortes.items():
        bloco = y.iloc[corte]
        logger.info("  %-10s %5d barras | %s -> %s",
                    nome, len(bloco), bloco.index.min(), bloco.index.max())
    return cortes


# ==========================================================================================
# §7  ESCALONAMENTO
# ==========================================================================================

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
                        ordem: tuple[int, int, int],
                        horizonte: int) -> tuple[pd.Series, object]:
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

    logger.info("Ajustando SARIMAX%s no treino (%d barras)...", ordem, len(y_treino))
    modelo = SARIMAX(y_treino, exog=X_treino, order=ordem,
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
    add(f"SARIMAX — {r['simbolo']} {r['timeframe']} — versão {r['versao']}")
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

def executar(caminho: Path, pasta_saida: Path, versao: str, horizonte: int,
             k_fourier: int, auto: bool, ordem_fixa: tuple[int, int, int]) -> dict:
    """Pipeline completo para um arquivo e uma receita."""
    receita = RECEITAS[versao]

    logger.info("=" * 72)
    logger.info("SARIMAX — versão %s: %s", versao, receita["descricao"])
    logger.info("=" * 72)

    # §3 Carga
    df, simbolo, timeframe = carregar(caminho)

    # §5 Montagem
    y, X, info = montar(df, receita, timeframe, k_fourier, horizonte)
    if len(y) < 100:
        raise ValueError(f"Série curta demais após o aquecimento: {len(y)} barras.")

    # §6 Divisão
    logger.info("Divisão temporal (purga de %d barra(s)):", horizonte)
    cortes = dividir(y, X, horizonte)
    y_tr, y_va, y_te = y.iloc[cortes["treino"]], y.iloc[cortes["validacao"]], y.iloc[cortes["teste"]]
    X_tr, X_va, X_te = X.iloc[cortes["treino"]], X.iloc[cortes["validacao"]], X.iloc[cortes["teste"]]

    # §7 Escalonamento ajustado no treino
    params = ajustar_escalonador(X_tr)
    X_tr, X_va, X_te = (aplicar_escalonador(b, params) for b in (X_tr, X_va, X_te))

    # §8 Diagnóstico
    diagnostico = diagnosticar(y_tr, info["coluna_alvo"])
    if diagnostico["veredito"] == "nao_estacionaria" and receita["d"] == 0:
        logger.warning("Alvo não estacionário com d=0 — considere a versão A ou d=1.")

    # §10 Ordem
    if auto:
        logger.info("Selecionando ordem na validação...")
        ordem = selecionar_ordem(pd.concat([y_tr, y_va]),
                                 pd.concat([X_tr, X_va]), receita["d"])
    else:
        ordem = (ordem_fixa[0], receita["d"], ordem_fixa[2])
        logger.info("Ordem fixa: SARIMAX%s", ordem)

    # §11 Ajuste e walk-forward (treino + validação viram a base de ajuste)
    y_ajuste = pd.concat([y_tr, y_va])
    X_ajuste = pd.concat([X_tr, X_va])
    previsao, ajustado = prever_walk_forward(y_ajuste, X_ajuste, y_te, X_te, ordem, horizonte)

    # §9 Baselines sobre o mesmo recorte de teste
    natureza = receita["natureza"]
    rw = baseline_random_walk(y_ajuste, y_te, natureza, horizonte)
    drift = baseline_drift(y_ajuste, y_te, natureza, horizonte)
    media = baseline_media(y_ajuste, y_te, BARRAS_POR_SEMANA.get(timeframe, 20))

    # §12 Métricas — tudo comparado contra o random walk
    metricas = {
        "sarimax": avaliar(y_te, previsao, y_ajuste, rw, horizonte),
        "random_walk": avaliar(y_te, rw, y_ajuste, None, horizonte),
        "rw_drift": avaliar(y_te, drift, y_ajuste, rw, horizonte),
        "media_movel": avaliar(y_te, media, y_ajuste, rw, horizonte),
    }

    # §13 Avaliação por RSI
    preco_real = df["close"].reindex(y_te.index) if "close" in df.columns else None
    rsi_resultado = (avaliar_por_rsi(preco_real, previsao, natureza)
                     if preco_real is not None else {"erro": "coluna close ausente"})

    # §14 Persistência
    previsoes_df = pd.DataFrame({
        "real": y_te, "sarimax": previsao, "random_walk": rw,
        "rw_drift": drift, "media_movel": media,
    })

    relatorio = {
        "simbolo": simbolo, "timeframe": timeframe, "versao": versao,
        "receita": receita, "montagem": info, "diagnostico": diagnostico,
        "ordem": list(ordem),
        "ajuste": {"aic": round(float(ajustado.aic), 2),
                   "bic": round(float(ajustado.bic), 2),
                   "llf": round(float(ajustado.llf), 2)},
        "tamanhos": {"treino": len(y_tr), "validacao": len(y_va), "teste": len(y_te)},
        "metricas": metricas,
        "rsi": rsi_resultado,
    }

    base = f"{simbolo}_{timeframe}_{versao}"
    salvar(pasta_saida, base, relatorio, previsoes_df)
    print("\n" + formatar_resumo(relatorio) + "\n")
    return relatorio


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="SARIMAX sobre dados tratados, com baseline de random walk."
    )
    p.add_argument("--entrada", required=True, help="Arquivo *_tratado.csv.")
    p.add_argument("--saida", default="resultados", help="Pasta de saída.")
    p.add_argument("--versao", default="B", choices=sorted(RECEITAS),
                   help="Receita de dados (padrão: B).")
    p.add_argument("--horizonte", type=int, default=1,
                   help="Barras à frente previstas a cada passo (padrão: 1).")
    p.add_argument("--fourier", type=int, default=2,
                   help="Harmônicos de Fourier do ciclo diário (padrão: 2).")
    p.add_argument("--auto", action="store_true",
                   help="Busca (p,q) por AIC em vez de usar --ordem.")
    p.add_argument("--ordem", default="1,0,1",
                   help="Ordem fixa 'p,d,q'. O d da receita prevalece. Padrão: 1,0,1.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    entrada = Path(args.entrada)
    if not entrada.exists():
        logger.error("Arquivo não encontrado: %s", entrada)
        sys.exit(1)

    try:
        ordem_fixa = tuple(int(v) for v in args.ordem.split(","))
        if len(ordem_fixa) != 3:
            raise ValueError
    except ValueError:
        logger.error("--ordem deve ter o formato 'p,d,q'.")
        sys.exit(1)

    if args.versao == "D":
        logger.error("Versão D exige as colunas macro (dif_juros), ainda não coletadas.")
        sys.exit(1)

    if args.horizonte > 1:
        logger.warning(
            "Horizonte > 1: as exógenas de preço são defasadas em %d, mas confirme "
            "que todas são conhecidas no futuro antes de usar em produção.", args.horizonte)

    try:
        executar(entrada, Path(args.saida), args.versao, args.horizonte,
                 args.fourier, args.auto, ordem_fixa)
    except Exception as e:
        logger.error("Falha: %s", e)
        raise


if __name__ == "__main__":
    main()
