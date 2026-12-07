# -*- coding: utf-8 -*-
"""
2_visualizacao.py

Visualização dos dados já tratados — NÃO calcula indicadores.

Entrada:  CSV gerado por `1_tratamento.py` (`*_tratado.csv`).
Saída:    arquivos PNG numerados, em uma pasta por símbolo/timeframe.

Este script é consumidor: ele só lê e desenha. Se um gráfico precisa de uma
coluna que não existe, o painel é pulado com aviso — a coluna deve ser criada
em `1_tratamento.py`, nunca aqui. Essa separação é o que mantém os dois scripts
independentes.

Organização interna:

    §1  CONFIGURAÇÃO E ESTILO
    §2  CARGA
    §3  UTILITÁRIOS DE PLOTAGEM
    §4  PAINÉIS — PREÇO E VOLUME
    §5  PAINÉIS — RETORNO E VOLATILIDADE
    §6  PAINÉIS — INDICADORES DE MOMENTO
    §7  PAINÉIS — DECOMPOSIÇÃO
    §8  PAINÉIS — CORRELAÇÃO
    §9  PAINÉIS — SAZONALIDADE E COBERTURA
    §10 ORQUESTRAÇÃO / CLI

Uso:
    python 2_visualizacao.py --entrada "dados_tratados\\EURUSD_M5_tratado.csv"
    python 2_visualizacao.py --entrada "dados_tratados\\EURUSD_M5_tratado.csv" --mostrar
    python 2_visualizacao.py --entrada dados_tratados --lote

Dependências: pandas, numpy, matplotlib.
Opcionais (o painel correspondente é pulado se faltarem): statsmodels, PyWavelets, scipy.
"""

from __future__ import annotations

import sys
import logging
import argparse
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # Backend sem janela; trocado para interativo com --mostrar.
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


# ==========================================================================================
# §1  CONFIGURAÇÃO E ESTILO
# ==========================================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("visualizacao")

# Paleta categórica validada para daltonismo (protan/deutan/tritan).
# A ordem é fixa: a série 1 é sempre azul, a 2 sempre laranja, e assim por diante.
# Nunca reciclar nem reordenar — a cor identifica a série, não a posição dela.
COR = {
    "serie1": "#2a78d6",   # azul
    "serie2": "#eb6834",   # laranja
    "serie3": "#1baf7a",   # verde-água
    "serie4": "#eda100",   # amarelo
    "tinta": "#1a1a19",    # texto principal
    "tinta2": "#52514e",   # texto secundário
    "grade": "#dcdcd8",    # grade recessiva
    "fundo": "#fcfcfb",
    "neutro": "#9a9a95",
}

# Escala divergente para a matriz de correlação: dois polos + cinza no meio.
ESCALA_DIVERGENTE = "RdBu_r"

LARGURA_LINHA = 1.4
MAX_PONTOS_PADRAO = 20_000  # Acima disso, a série é reamostrada só para desenhar.
BARRAS_RECORTE = 600        # Janela dos painéis de oscilador (Bollinger, RSI, MACD).
DPI = 130


def aplicar_estilo() -> None:
    """Define o estilo global: grade discreta, sem molduras supérfluas."""
    plt.rcParams.update({
        "figure.facecolor": COR["fundo"],
        "axes.facecolor": COR["fundo"],
        "axes.edgecolor": COR["grade"],
        "axes.labelcolor": COR["tinta2"],
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlecolor": COR["tinta"],
        "axes.labelsize": 9,
        "axes.grid": True,
        "axes.axisbelow": True,   # grade atrás dos dados, nunca por cima
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": COR["grade"],
        "grid.linewidth": 0.6,
        "grid.alpha": 0.8,
        "xtick.color": COR["tinta2"],
        "ytick.color": COR["tinta2"],
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": LARGURA_LINHA,
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "font.size": 9,
    })


# ==========================================================================================
# §2  CARGA
# ==========================================================================================

def carregar_tratado(caminho: Path) -> pd.DataFrame:
    """Lê o CSV produzido por 1_tratamento.py e devolve com índice temporal."""
    df = pd.read_csv(caminho, sep="\t", encoding="utf-8")
    if "time" not in df.columns:
        raise ValueError(
            f"{caminho.name} não parece ser saída de 1_tratamento.py "
            "(coluna 'time' ausente)."
        )
    df["time"] = pd.to_datetime(df["time"], errors="coerce", utc=False)
    df = df.dropna(subset=["time"]).set_index("time").sort_index()
    logger.info("Carregado: %s | %d linhas x %d colunas", caminho.name, len(df), df.shape[1])
    return df


def identificar(df: pd.DataFrame, caminho: Path) -> tuple[str, str]:
    """Extrai símbolo e timeframe das colunas de metadado, com o nome como reserva."""
    simbolo = str(df["symbol"].iloc[0]) if "symbol" in df.columns else caminho.stem
    timeframe = str(df["timeframe"].iloc[0]) if "timeframe" in df.columns else "?"
    return simbolo, timeframe


# ==========================================================================================
# §3  UTILITÁRIOS DE PLOTAGEM
# ==========================================================================================

def tem_colunas(df: pd.DataFrame, colunas: Sequence[str], painel: str) -> bool:
    """Verifica a presença das colunas exigidas; avisa e pula o painel se faltar."""
    faltando = [c for c in colunas if c not in df.columns]
    if faltando:
        logger.warning("Painel '%s' pulado — colunas ausentes: %s", painel, faltando)
        return False
    return True


def reduzir(df: pd.DataFrame, max_pontos: int) -> pd.DataFrame:
    """Reamostra a série para desenho quando ela é grande demais.

    Desenhar 500 mil pontos num PNG produz uma mancha sólida e demora minutos.
    A redução é APENAS visual — nenhuma estatística deste script usa o resultado.
    """
    if len(df) <= max_pontos:
        return df
    passo = max(1, len(df) // max_pontos)
    logger.info("Série reduzida para desenho: 1 a cada %d pontos (%d -> ~%d).",
                passo, len(df), len(df) // passo)
    return df.iloc[::passo]


def recorte_recente(df: pd.DataFrame, barras: int) -> pd.DataFrame:
    """Devolve as últimas `barras` linhas.

    Osciladores de janela curta (RSI de 14, MACD de 12/26) só são legíveis num
    recorte curto: desenhados sobre meses de dados M5, viram uma faixa sólida de
    ruído. O comportamento de longo prazo deles aparece melhor nos painéis de
    volatilidade e correlação.
    """
    return df.iloc[-barras:] if len(df) > barras else df


def salvar(fig: plt.Figure, pasta: Path, nome: str, mostrar: bool) -> Path:
    """Grava a figura em PNG e fecha (ou exibe, se solicitado)."""
    pasta.mkdir(parents=True, exist_ok=True)
    caminho = pasta / f"{nome}.png"
    fig.savefig(caminho)
    logger.info("  -> %s", caminho.name)
    if mostrar:
        plt.show()
    plt.close(fig)
    return caminho


def titulo(ax: plt.Axes, texto: str, subtitulo: Optional[str] = None) -> None:
    """Título com subtítulo opcional em tom secundário.

    Quando há subtítulo, ambos são posicionados explicitamente em coordenadas de
    eixo. `set_title` mede a partir da caixa dos eixos, que muda de altura entre
    um gráfico de linha e um `imshow` — e aí título e subtítulo se sobrepõem.
    """
    if subtitulo:
        ax.text(0, 1.075, texto, transform=ax.transAxes, fontsize=11,
                fontweight="bold", color=COR["tinta"], va="bottom")
        ax.text(0, 1.012, subtitulo, transform=ax.transAxes,
                fontsize=8, color=COR["tinta2"], va="bottom")
    else:
        ax.set_title(texto, loc="left")


# ==========================================================================================
# §4  PAINÉIS — PREÇO E VOLUME
# ==========================================================================================
# Preço e volume vão em FIGURAS SEPARADAS, nunca em eixos gêmeos sobrepostos.
# Duas escalas no mesmo par de eixos permitem sugerir qualquer correlação só
# escolhendo os limites — é o erro mais comum em gráfico financeiro.
# ==========================================================================================

def painel_preco(df: pd.DataFrame, pasta: Path, rot: str, mostrar: bool) -> None:
    """Fechamento com médias móveis e banda de ±1 desvio-padrão."""
    if not tem_colunas(df, ["close"], "preço"):
        return

    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.plot(df.index, df["close"], color=COR["serie1"], label="Fechamento", linewidth=1.1)

    medias = [c for c in df.columns if c.startswith("sma_")]
    for cor, coluna in zip((COR["serie2"], COR["serie3"]), sorted(medias)[:2]):
        ax.plot(df.index, df[coluna], color=cor, linewidth=1.6,
                linestyle="--", label=coluna.replace("sma_", "Média móvel "))

    # Banda de incerteza em torno da média mais longa disponível.
    if medias:
        longa = sorted(medias, key=lambda c: int(c.split("_")[1]))[-1]
        janela = longa.split("_")[1]
        desvio = f"desvio_{janela}"
        if desvio in df.columns:
            ax.fill_between(df.index,
                            df[longa] - df[desvio], df[longa] + df[desvio],
                            color=COR["neutro"], alpha=0.18, linewidth=0,
                            label=f"±1 desvio ({janela})")

    titulo(ax, f"Preço de fechamento — {rot}",
           "Linha cheia: fechamento. Tracejadas: médias móveis simples.")
    ax.set_ylabel("Preço")
    ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, -0.12))
    salvar(fig, pasta, "01_preco", mostrar)


def painel_volume(df: pd.DataFrame, pasta: Path, rot: str, mostrar: bool) -> None:
    """Volume de ticks ao longo do tempo."""
    if not tem_colunas(df, ["tick_volume"], "volume"):
        return

    fig, ax = plt.subplots(figsize=(12, 2.6))
    ax.fill_between(df.index, df["tick_volume"], color=COR["serie1"],
                    alpha=0.55, linewidth=0)
    titulo(ax, f"Volume de ticks — {rot}",
           "Número de cotações por barra. É o proxy de volume disponível em câmbio.")
    ax.set_ylabel("Ticks")
    salvar(fig, pasta, "02_volume", mostrar)


def painel_bollinger(df: pd.DataFrame, pasta: Path, rot: str, mostrar: bool,
                     barras: int = BARRAS_RECORTE) -> None:
    """Preço dentro das Bandas de Bollinger, no recorte mais recente."""
    sup = [c for c in df.columns if c.startswith("bb_sup_")]
    inf = [c for c in df.columns if c.startswith("bb_inf_")]
    if not (sup and inf) or not tem_colunas(df, ["close"], "bollinger"):
        return

    df = recorte_recente(df, barras)
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.fill_between(df.index, df[inf[0]], df[sup[0]],
                    color=COR["serie1"], alpha=0.14, linewidth=0, label="Banda")
    ax.plot(df.index, df[sup[0]], color=COR["serie1"], linewidth=0.8, alpha=0.7)
    ax.plot(df.index, df[inf[0]], color=COR["serie1"], linewidth=0.8, alpha=0.7)
    ax.plot(df.index, df["close"], color=COR["tinta"], linewidth=1.0, label="Fechamento")

    janela = sup[0].split("_")[-1]
    titulo(ax, f"Bandas de Bollinger ({janela}) — {rot}",
           f"Últimas {len(df):,} barras. A banda estreita em calmaria e alarga em estresse."
           .replace(",", "."))
    ax.set_ylabel("Preço")
    ax.legend(ncol=2, loc="upper left", bbox_to_anchor=(0, -0.12))
    salvar(fig, pasta, "03_bollinger", mostrar)


# ==========================================================================================
# §5  PAINÉIS — RETORNO E VOLATILIDADE
# ==========================================================================================

def painel_retornos(df_completo: pd.DataFrame, df_reduzido: pd.DataFrame,
                    pasta: Path, rot: str, mostrar: bool) -> None:
    """Série, histograma e QQ-plot dos retornos logarítmicos.

    O histograma e o QQ usam a série COMPLETA — reduzir a amostra distorceria
    a distribuição, que é justamente o que se quer enxergar.
    """
    if not tem_colunas(df_completo, ["log_return"], "retornos"):
        return

    retornos = df_completo["log_return"].dropna()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))

    # (a) Série
    axes[0].plot(df_reduzido.index, df_reduzido["log_return"],
                 color=COR["serie1"], linewidth=0.6)
    axes[0].set_title("Série", loc="left")
    axes[0].set_ylabel("Retorno log")
    axes[0].xaxis.set_major_locator(MaxNLocator(4))

    # (b) Distribuição, com a normal de mesma média e desvio como referência
    axes[1].hist(retornos, bins=120, color=COR["serie1"], alpha=0.75,
                 density=True, edgecolor="none")
    grade = np.linspace(retornos.min(), retornos.max(), 400)
    normal = (1 / (retornos.std() * np.sqrt(2 * np.pi))) * np.exp(
        -0.5 * ((grade - retornos.mean()) / retornos.std()) ** 2)
    axes[1].plot(grade, normal, color=COR["serie2"], linewidth=1.6, label="Normal teórica")
    axes[1].set_title("Distribuição", loc="left")
    axes[1].legend(loc="upper right")

    # (c) QQ-plot — evidencia as caudas pesadas típicas de retorno financeiro
    try:
        from scipy import stats
        stats.probplot(retornos, dist="norm", plot=axes[2])
        axes[2].get_lines()[0].set_markerfacecolor(COR["serie1"])
        axes[2].get_lines()[0].set_markeredgecolor("none")
        axes[2].get_lines()[0].set_markersize(2.5)
        axes[2].get_lines()[1].set_color(COR["serie2"])
        # `probplot` grava o próprio título no slot central; sem limpar, os dois
        # títulos aparecem sobrepostos (matplotlib mantém left/center/right).
        axes[2].set_title("", loc="center")
        axes[2].set_title("QQ-plot vs normal", loc="left")
        axes[2].set_xlabel("Quantis teóricos")
        axes[2].set_ylabel("Quantis observados")
    except ImportError:
        axes[2].text(0.5, 0.5, "scipy não instalado", ha="center", va="center",
                     transform=axes[2].transAxes, color=COR["tinta2"])
        axes[2].set_axis_off()

    curtose = retornos.kurtosis()
    fig.suptitle(f"Retornos logarítmicos — {rot}   "
                 f"(assimetria {retornos.skew():.2f} · curtose em excesso {curtose:.2f})",
                 x=0.01, ha="left", fontsize=11, fontweight="bold", color=COR["tinta"])
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    salvar(fig, pasta, "04_retornos", mostrar)


def painel_volatilidade(df: pd.DataFrame, pasta: Path, rot: str, mostrar: bool) -> None:
    """Volatilidade realizada e ATR relativo — ambos adimensionais, mesmo eixo."""
    vols = sorted([c for c in df.columns if c.startswith("vol_realizada_")])
    atrs = [c for c in df.columns if c.startswith("atr_pct_")]
    if not vols and not atrs:
        logger.warning("Painel 'volatilidade' pulado — nenhuma coluna de volatilidade.")
        return

    fig, ax = plt.subplots(figsize=(12, 3.2))
    cores = (COR["serie1"], COR["serie2"], COR["serie3"])
    for cor, coluna in zip(cores, vols[:2] + atrs[:1]):
        rotulo = (coluna.replace("vol_realizada_", "Vol. realizada ")
                        .replace("atr_pct_", "ATR relativo "))
        ax.plot(df.index, df[coluna], color=cor, linewidth=1.0, label=rotulo)

    titulo(ax, f"Volatilidade — {rot}",
           "Todas as séries são frações do preço, então compartilham a mesma escala.")
    ax.set_ylabel("Fração do preço")
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.14))
    salvar(fig, pasta, "05_volatilidade", mostrar)


# ==========================================================================================
# §6  PAINÉIS — INDICADORES DE MOMENTO
# ==========================================================================================

def painel_momento(df: pd.DataFrame, pasta: Path, rot: str, mostrar: bool,
                   barras: int = BARRAS_RECORTE) -> None:
    """RSI e MACD em subplots empilhados — escalas diferentes, eixos separados."""
    rsis = [c for c in df.columns if c.startswith("rsi_")]
    tem_macd = {"macd", "macd_sinal", "macd_hist"} <= set(df.columns)
    if not rsis and not tem_macd:
        logger.warning("Painel 'momento' pulado — sem RSI nem MACD.")
        return

    df = recorte_recente(df, barras)

    linhas = int(bool(rsis)) + int(tem_macd)
    fig, axes = plt.subplots(linhas, 1, figsize=(12, 2.6 * linhas), sharex=True)
    axes = np.atleast_1d(axes)
    i = 0

    if rsis:
        ax = axes[i]
        ax.plot(df.index, df[rsis[0]], color=COR["serie1"], linewidth=1.0,
                label=rsis[0].upper().replace("_", " "))
        # Limiares convencionais de sobrecompra/sobrevenda.
        for nivel in (30, 70):
            ax.axhline(nivel, color=COR["neutro"], linewidth=0.8, linestyle=":")
        ax.set_ylim(0, 100)
        ax.set_ylabel("RSI")
        ax.legend(loc="upper right")
        titulo(ax, f"Momento — {rot}",
               f"Últimas {len(df):,} barras. Pontilhados: limiares de 30 e 70."
               .replace(",", "."))
        i += 1

    if tem_macd:
        ax = axes[i]
        # `fill_between` no lugar de `bar`: com dezenas de milhares de barras o
        # matplotlib cria um retângulo por ponto e leva dezenas de segundos.
        hist = df["macd_hist"]
        ax.fill_between(df.index, 0, hist, where=hist >= 0, color=COR["serie3"],
                        alpha=0.45, linewidth=0, interpolate=True, label="Histograma +")
        ax.fill_between(df.index, 0, hist, where=hist < 0, color=COR["serie2"],
                        alpha=0.45, linewidth=0, interpolate=True, label="Histograma −")
        ax.plot(df.index, df["macd"], color=COR["serie1"], linewidth=1.1, label="MACD")
        ax.plot(df.index, df["macd_sinal"], color=COR["serie4"], linewidth=1.1, label="Sinal")
        ax.axhline(0, color=COR["neutro"], linewidth=0.8)
        ax.set_ylabel("MACD")
        ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, -0.16))

    fig.tight_layout()
    salvar(fig, pasta, "06_momento", mostrar)


# ==========================================================================================
# §7  PAINÉIS — DECOMPOSIÇÃO
# ==========================================================================================
# A decomposição é feita sobre o fechamento REAMOSTRADO EM DIAS, não sobre as
# barras intradiárias.
#
# Motivo: STL e seasonal_decompose contam POSIÇÕES, não relógio. Numa série M5
# com buracos de fim de semana, "288 barras atrás" vai escorregando de horário
# ao longo do tempo e a sazonalidade estimada sai borrada. No agregado diário o
# ciclo semanal (período 5) é posicionalmente consistente.
#
# A sazonalidade intradiária aparece no painel §9, por perfil horário — que é
# imune a gaps por construção.
# ==========================================================================================

def painel_decomposicao(df: pd.DataFrame, pasta: Path, rot: str, mostrar: bool) -> None:
    """Decomposição STL do fechamento diário (ciclo semanal)."""
    if not tem_colunas(df, ["close"], "decomposição"):
        return
    try:
        from statsmodels.tsa.seasonal import STL
    except ImportError:
        logger.warning("Painel 'decomposição' pulado — statsmodels não instalado.")
        return

    diario = df["close"].resample("1D").last().dropna()
    if len(diario) < 30:
        logger.warning("Painel 'decomposição' pulado — menos de 30 dias de dados.")
        return

    try:
        resultado = STL(diario, period=5, robust=True).fit()
    except Exception as e:
        logger.warning("Painel 'decomposição' pulado — STL falhou: %s", e)
        return

    fig, axes = plt.subplots(4, 1, figsize=(12, 7.5), sharex=True)
    partes = [
        ("Série (fechamento diário)", diario, COR["serie1"]),
        ("Tendência", resultado.trend, COR["serie2"]),
        ("Sazonalidade (ciclo de 5 dias úteis)", resultado.seasonal, COR["serie3"]),
        ("Resíduo", resultado.resid, COR["neutro"]),
    ]
    for ax, (nome, serie, cor) in zip(axes, partes):
        ax.plot(serie.index, serie, color=cor, linewidth=1.0)
        ax.set_title(nome, loc="left", fontsize=9)

    fig.suptitle(f"Decomposição STL — {rot}", x=0.01, ha="left",
                 fontsize=11, fontweight="bold", color=COR["tinta"])
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    salvar(fig, pasta, "07_decomposicao_stl", mostrar)


def painel_wavelet(df: pd.DataFrame, pasta: Path, rot: str, mostrar: bool) -> None:
    """Coeficientes da transformada wavelet discreta do fechamento."""
    if not tem_colunas(df, ["close"], "wavelet"):
        return
    try:
        import pywt
    except ImportError:
        logger.warning("Painel 'wavelet' pulado — PyWavelets não instalado.")
        return

    # np.array(..., copy=True): o pandas pode devolver um buffer somente-leitura,
    # e o pywt escreve no array de entrada ("buffer source array is read-only").
    sinal = np.array(df["close"].dropna().to_numpy(), dtype=float, copy=True)
    coeficientes = pywt.wavedec(sinal, "db1", level=5)
    fig, axes = plt.subplots(len(coeficientes), 1, figsize=(12, 1.35 * len(coeficientes)))
    for i, (ax, coef) in enumerate(zip(axes, coeficientes)):
        ax.plot(coef, color=COR["serie1"] if i == 0 else COR["serie2"], linewidth=0.7)
        nome = "Aproximação (nível 5)" if i == 0 else f"Detalhe — nível {len(coeficientes) - i}"
        ax.set_title(nome, loc="left", fontsize=8)
        ax.tick_params(labelbottom=(i == len(coeficientes) - 1))

    fig.suptitle(f"Decomposição wavelet (db1) — {rot}", x=0.01, ha="left",
                 fontsize=11, fontweight="bold", color=COR["tinta"])
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    salvar(fig, pasta, "08_wavelet", mostrar)


# ==========================================================================================
# §8  PAINÉIS — CORRELAÇÃO
# ==========================================================================================
# A correlação é calculada sobre RETORNOS e indicadores, nunca sobre níveis de
# preço. Open, high, low e close de uma mesma barra correlacionam ~0,99 por
# construção, e duas séries não-estacionárias produzem coeficientes altos sem
# qualquer relação real (correlação espúria).
# ==========================================================================================

def painel_correlacao(df: pd.DataFrame, pasta: Path, rot: str, mostrar: bool) -> None:
    """Matriz de correlação entre retorno, volatilidade e indicadores."""
    candidatas = (
        ["log_return", "amplitude", "corpo", "tick_volume", "spread"]
        + [c for c in df.columns if c.startswith(("vol_realizada_", "atr_pct_",
                                                  "rsi_", "dist_sma_", "bb_pct_"))]
        + (["macd_hist"] if "macd_hist" in df.columns else [])
    )
    colunas = [c for c in candidatas if c in df.columns and df[c].notna().sum() > 10]
    if len(colunas) < 3:
        logger.warning("Painel 'correlação' pulado — menos de 3 colunas utilizáveis.")
        return

    matriz = df[colunas].corr(method="spearman")

    tamanho = max(6.0, 0.55 * len(colunas) + 3)
    fig, ax = plt.subplots(figsize=(tamanho, tamanho * 0.86))
    imagem = ax.imshow(matriz, cmap=ESCALA_DIVERGENTE, vmin=-1, vmax=1)

    ax.set_xticks(range(len(colunas)))
    ax.set_yticks(range(len(colunas)))
    ax.set_xticklabels(colunas, rotation=45, ha="right", fontsize=7.5)
    ax.set_yticklabels(colunas, fontsize=7.5)
    ax.grid(False)

    # Valor impresso em cada célula — a cor sozinha não deve carregar a informação.
    for i in range(len(colunas)):
        for j in range(len(colunas)):
            valor = matriz.iloc[i, j]
            ax.text(j, i, f"{valor:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(valor) > 0.55 else COR["tinta"])

    barra = fig.colorbar(imagem, ax=ax, shrink=0.75)
    barra.set_label("Correlação de Spearman", fontsize=8, color=COR["tinta2"])
    titulo(ax, f"Correlação entre features — {rot}",
           "Spearman sobre retornos e indicadores; níveis de preço ficam de fora.")
    fig.tight_layout()
    salvar(fig, pasta, "09_correlacao", mostrar)


# ==========================================================================================
# §9  PAINÉIS — SAZONALIDADE E COBERTURA
# ==========================================================================================

def painel_sazonalidade(df: pd.DataFrame, pasta: Path, rot: str, mostrar: bool) -> None:
    """Perfil médio de atividade por hora do dia e por dia da semana.

    Alternativa ao `period=288` do notebook: agrupa pelo RELÓGIO, então gaps de
    fim de semana não deslocam nada.
    """
    if not tem_colunas(df, ["log_return", "hora", "dia_semana"], "sazonalidade"):
        return

    movimento = df["log_return"].abs()
    por_hora = movimento.groupby(df["hora"]).mean()
    por_dia = movimento.groupby(df["dia_semana"]).mean()
    nomes_dias = ["Seg", "Ter", "Qua", "Qui", "Sex", "Sáb", "Dom"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.2),
                             gridspec_kw={"width_ratios": [2.2, 1]})

    axes[0].bar(por_hora.index, por_hora.values, color=COR["serie1"], width=0.74)
    axes[0].set_title("Movimento médio por hora do dia", loc="left")
    axes[0].set_xlabel("Hora")
    axes[0].set_ylabel("|retorno| médio")
    axes[0].set_xticks(range(0, 24, 2))

    axes[1].bar([nomes_dias[d] for d in por_dia.index], por_dia.values,
                color=COR["serie2"], width=0.66)
    axes[1].set_title("Por dia da semana", loc="left")
    axes[1].set_ylabel("|retorno| médio")

    fig.suptitle(f"Sazonalidade — {rot}", x=0.01, ha="left",
                 fontsize=11, fontweight="bold", color=COR["tinta"])
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    salvar(fig, pasta, "10_sazonalidade", mostrar)


def painel_cobertura(df: pd.DataFrame, pasta: Path, rot: str, mostrar: bool) -> None:
    """Barras por dia ao longo do tempo — revela buracos de coleta."""
    por_dia = df.resample("1D").size()
    por_dia = por_dia[por_dia > 0]
    if por_dia.empty:
        return

    esperado = por_dia.median()
    fig, ax = plt.subplots(figsize=(12, 2.8))
    incompleto = por_dia < esperado * 0.9
    ax.bar(por_dia.index[~incompleto], por_dia.values[~incompleto],
           color=COR["serie1"], width=1.0, linewidth=0, label="Dia completo")
    if incompleto.any():
        ax.bar(por_dia.index[incompleto], por_dia.values[incompleto],
               color=COR["serie2"], width=1.0, linewidth=0, label="Dia incompleto")
    ax.axhline(esperado, color=COR["tinta2"], linewidth=0.9, linestyle="--",
               label=f"Mediana ({esperado:.0f} barras)")

    titulo(ax, f"Cobertura temporal — {rot}",
           "Cada barra é um dia de pregão. Dias curtos indicam falha de coleta ou feriado.")
    ax.set_ylabel("Barras no dia")
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.16))
    salvar(fig, pasta, "11_cobertura", mostrar)


# ==========================================================================================
# §10  ORQUESTRAÇÃO / CLI
# ==========================================================================================

def visualizar(caminho: Path, pasta_saida: Path, max_pontos: int,
               barras_recorte: int, mostrar: bool) -> None:
    """Gera todos os painéis para um arquivo tratado."""
    logger.info("=" * 70)
    logger.info("Visualizando: %s", caminho.name)
    logger.info("=" * 70)

    df = carregar_tratado(caminho)
    simbolo, timeframe = identificar(df, caminho)
    rotulo = f"{simbolo} {timeframe}"
    pasta = pasta_saida / f"{simbolo}_{timeframe}"

    reduzido = reduzir(df, max_pontos)

    painel_preco(reduzido, pasta, rotulo, mostrar)
    painel_volume(reduzido, pasta, rotulo, mostrar)
    painel_bollinger(df, pasta, rotulo, mostrar, barras_recorte)
    painel_retornos(df, reduzido, pasta, rotulo, mostrar)
    painel_volatilidade(reduzido, pasta, rotulo, mostrar)
    painel_momento(df, pasta, rotulo, mostrar, barras_recorte)
    painel_decomposicao(df, pasta, rotulo, mostrar)
    painel_wavelet(reduzido, pasta, rotulo, mostrar)
    painel_correlacao(df, pasta, rotulo, mostrar)
    painel_sazonalidade(df, pasta, rotulo, mostrar)
    painel_cobertura(df, pasta, rotulo, mostrar)

    logger.info("Painéis salvos em: %s", pasta)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Visualização de candles já tratados por 1_tratamento.py."
    )
    p.add_argument("--entrada", required=True,
                   help="Arquivo *_tratado.csv, ou pasta quando usado com --lote.")
    p.add_argument("--saida", default="graficos", help="Pasta de saída (padrão: graficos).")
    p.add_argument("--lote", action="store_true",
                   help="Processa todos os *_tratado.csv da pasta informada.")
    p.add_argument("--max-pontos", type=int, default=MAX_PONTOS_PADRAO,
                   help=f"Pontos máximos por gráfico (padrão: {MAX_PONTOS_PADRAO}).")
    p.add_argument("--barras-recorte", type=int, default=BARRAS_RECORTE,
                   help=f"Barras exibidas nos painéis de oscilador (padrão: {BARRAS_RECORTE}).")
    p.add_argument("--mostrar", action="store_true",
                   help="Abre as janelas além de salvar os PNG.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.mostrar:
        matplotlib.use("TkAgg", force=True)
    aplicar_estilo()

    entrada = Path(args.entrada)
    if args.lote:
        # Os arquivos saem como {PAR}_{TF}_{perfil}.csv — "tratado" deixou de
        # ser sufixo fixo quando os perfis entraram.
        arquivos = sorted(a for a in entrada.glob("*.csv")
                          if not a.stem.endswith("_qualidade"))
        if not arquivos:
            logger.error("Nenhum .csv encontrado em %s", entrada)
            sys.exit(1)
    else:
        if not entrada.exists():
            logger.error("Arquivo não encontrado: %s", entrada)
            sys.exit(1)
        arquivos = [entrada]

    sucesso, falha = 0, 0
    for arq in arquivos:
        try:
            visualizar(arq, Path(args.saida), args.max_pontos,
                       args.barras_recorte, args.mostrar)
            sucesso += 1
        except Exception as e:
            logger.error("Falha em %s: %s", arq.name, e)
            falha += 1

    logger.info("=" * 70)
    logger.info("Concluído: %d sucesso(s), %d falha(s).", sucesso, falha)


if __name__ == "__main__":
    main()
