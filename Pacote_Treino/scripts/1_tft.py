# -*- coding: utf-8 -*-
"""
Temporal Fusion Transformer sobre os datasets _02_base e _03_tecnico.

O TFT e o unico dos tres modelos que separa variavel conhecida no futuro de
variavel so observada no passado. O calendario entra como conhecida, o preco e
os indicadores como observados, e o simbolo como estatica - o que permite
treinar as moedas juntas e dar algum folego ao D1.

Corte pela coluna janela, igual ao SARIMAX V2 e ao BiLSTM. A rede trabalha em
escala normalizada e a metrica volta para unidade natural pelo JSON.

    python 1_tft.py
    python 1_tft.py --timeframe H4 --conjunto 03 --moeda todas
"""

import os
import sys
import platform
import hashlib
import socket
import re
import json
import time
import argparse
import logging
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# Console do Windows nem sempre esta em UTF-8; sem isso, acentos e texto colado
# quebram a leitura.
for _fluxo in (sys.stdin, sys.stdout, sys.stderr):
    try:
        _fluxo.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
import torch
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data.encoders import TorchNormalizer
from pytorch_forecasting.metrics import QuantileLoss, RMSE

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tratamento"))
try:
    import config as cfg
except ImportError:
    cfg = None

warnings.filterwarnings("ignore")
for _nome in ("lightning.pytorch", "lightning.pytorch.utilities.rank_zero",
              "lightning.fabric.utilities.rank_zero", "pytorch_lightning"):
    logging.getLogger(_nome).setLevel(logging.ERROR)
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

SEED = 42
VERSAO_METRICAS = "1"
FRACAO_VALIDACAO = 0.15

NOME_MODELO = "TFT"
VERSAO_CATALOGO = "2"
BIBLIOTECAS = ("numpy", "pandas", "torch", "pytorch_forecasting", "lightning")

# A linha do catalogo e UMA MEDICAO DE UMA MOEDA. Um treino conjunto escreve
# cinco linhas, uma por moeda, mais uma linha agregada. As quatro ultimas
# colunas dizem de onde a linha veio.
COLUNAS_CATALOGO = [
    "id", "data", "maquina", "modelo", "variante", "diretorio_dados",
    "simbolo", "timeframe", "conjunto", "escala", "alvo", "n_features",
    "features", "ordem", "sazonal", "rmse", "mae", "mase", "razao_naive",
    "dm_p", "acuracia_direcional", "janelas", "linhas_treino", "linhas_avaliacao",
    "segundos", "previsoes_salvas", "modelo_salvo", "fingerprint", "pasta",
    "modo", "n_series", "series", "agregado", "versao_catalogo",
]

# Preenchimento das colunas novas ao migrar um catalogo da versao 1.
PADRAO_COLUNA_NOVA = {"modo": "separado", "n_series": "1", "series": "", "agregado": "0"}

CALENDARIO = {"C_data_trat", "C_fracao_semana", "C_hora_sin", "C_hora_cos",
              "C_diasemana_sin", "C_diasemana_cos", "C_pos_gap"}
CONTROLE_COLS = {"janela", "symbol", "timeframe"}

MIN_FEATURES = 4
TITULO = "TFT — treino"
EXT_MODELO = ".ckpt"
SUGERIDO = "10 a 20"
EXPLICACAO = """
  O TFT separa variavel conhecida no futuro de variavel so observada no passado,
  e tem selecao de features embutida: ele mesmo aprende a zerar o peso do que
  nao serve.

  Minimo  : 4 features, sendo pelo menos 1 conhecida no futuro.
            As conhecidas sao o calendario: C_data_trat, C_fracao_semana,
            C_hora_sin, C_hora_cos, C_diasemana_sin, C_diasemana_cos, C_pos_gap.
            Sem nenhuma delas o decoder fica cego e o modelo perde justamente o
            que o diferencia dos outros dois.
  Sugerido: 10 a 20
  Maximo  : sem limite pratico

  Em D1 prefira --moeda todas: o symbol entra como variavel estatica e as cinco
  moedas juntas viram ~3.000 observacoes em vez de 651."""

# Cinco quantis igualmente espacados, com a mediana no centro. Dao dois
# intervalos aninhados (80% e 40%) mais o ponto. A mediana PRECISA estar na
# lista: e a posicao dela que o pytorch-forecasting usa como previsao pontual.
QUANTIS = [0.1, 0.3, 0.5, 0.7, 0.9]


def validar_quantis(valores):
    if len(valores) != len(set(valores)):
        raise ValueError("quantis repetidos")
    if list(valores) != sorted(valores):
        raise ValueError("quantis fora de ordem crescente")
    if not all(0.0 < q < 1.0 for q in valores):
        raise ValueError("todo quantil precisa estar entre 0 e 1, exclusive")
    if 0.5 not in valores:
        raise ValueError("a mediana (0.5) precisa estar na lista: e ela que "
                         "vira a previsao pontual")
    return list(valores)


def pares_de_intervalo(quantis):
    """Os quantis simetricos, de fora para dentro: (0.1, 0.9), (0.3, 0.7)..."""
    n = len(quantis)
    return [(quantis[i], quantis[n - 1 - i]) for i in range(n // 2)]


def nome_quantil(q):
    return f"q{round(q * 100):02d}"

CONTROLE = ("janela", "symbol", "timeframe", "time_idx")

CONJUNTOS = {
    "02": ("_02_base", "base", "fechamento", "nivel"),
    "03": ("_03_tecnico", "tecnico", "log_return", "retorno"),
}

TF_PASTA = {"M30": "30min", "H1": "1h", "H4": "4h", "D1": "1d"}

CONJUNTOS_PASTA = {k: (v[0], v[1]) for k, v in CONJUNTOS.items()}

# Conhecidas no futuro: calendario puro, sem nenhuma dependencia de preco.
CONHECIDAS = {"C_data_trat", "C_fracao_semana", "C_hora_sin", "C_hora_cos",
              "C_diasemana_sin", "C_diasemana_cos", "C_pos_gap"}

HIPER = {
    "M30": {"encoder": 96, "hidden": 32, "cabecas": 4, "continuo": 16, "dropout": 0.10, "lote": 128},
    "H1":  {"encoder": 48, "hidden": 32, "cabecas": 4, "continuo": 16, "dropout": 0.10, "lote": 64},
    "H4":  {"encoder": 24, "hidden": 24, "cabecas": 2, "continuo": 12, "dropout": 0.15, "lote": 64},
    "D1":  {"encoder": 20, "hidden": 16, "cabecas": 2, "continuo": 8,  "dropout": 0.20, "lote": 32},
}


# --------------------------------------------------------------------------- dados

def selecionar_colunas(df, escala):
    candidatas = [c for c in df.columns if c not in CONTROLE]
    if escala == "cru":
        return [c for c in candidatas if not c.startswith("T_")]

    sufixo = f"_{escala}"
    usadas = []
    for c in candidatas:
        if c.startswith("T_"):
            if c.endswith(sufixo):
                usadas.append(c)
        elif f"T_{c.split('_', 1)[1]}{sufixo}" not in df.columns:
            usadas.append(c)
    return usadas


def nome_alvo(df, alvo, escala):
    if escala != "cru":
        candidato = f"T_{alvo}_{escala}"
        if candidato in df.columns:
            return candidato
    for p in ("M_", "C_"):
        if p + alvo in df.columns:
            return p + alvo
    raise ValueError(f"Alvo '{alvo}' nao encontrado.")


def parametros_escala(meta, coluna):
    """O 02 guarda escalador por grupo, o 03 por coluna."""
    esc = meta.get("normalizacao", {}).get("escaladores", {})
    if coluna in esc:
        return esc[coluna]
    if not coluna.startswith("T_"):
        return None
    base, metodo = coluna[2:].rsplit("_", 1)
    for grupo, colunas in meta.get("normalizacao", {}).get("grupos", {}).items():
        if any(c.split("_", 1)[1] == base for c in colunas):
            return esc.get(f"{grupo}_{metodo}")
    return None


def desfazer(valores, par):
    if par is None:
        return valores
    if par["metodo"] == "minmax":
        return valores * (par["max"] - par["min"]) + par["min"]
    return valores * par["desvio"] + par["media"]


def carregar(caminhos, conjunto, escala, alvo, features):
    """Empilha as moedas em formato longo, com time_idx compartilhado.

    O time_idx vem da uniao ordenada dos instantes de todas as series: assim o
    corte por janela e um numero so, valido para todas, mesmo quando uma moeda
    comeca depois da outra.
    """
    _, sufixo, _, _ = CONJUNTOS[conjunto]
    quadros, metas = [], {}
    pedidas = list(dict.fromkeys(list(features) + [alvo]))

    for caminho in caminhos:
        df = pd.read_csv(caminho, sep="\t", encoding="utf-8",
                         index_col="time", parse_dates=["time"])
        with open(str(caminho).replace(".csv", ".json"), encoding="utf-8") as f:
            meta = json.load(f)

        simbolo = caminho.stem.replace(f"_{meta['timeframe']}_{sufixo}", "")
        ausentes = [c for c in pedidas if c not in df.columns]
        if ausentes:
            raise ValueError(f"{simbolo}: colunas ausentes — {', '.join(ausentes)}")

        bruto = df[pedidas + ["janela"]]
        bloco = bruto.dropna().copy()
        if len(bloco) < len(bruto):
            fora = len(bruto) - len(bloco)
            culpadas = [c for c in pedidas if bruto[c].isna().any()]
            print(f"  {simbolo}: {fora:,} linha(s) descartadas por NaN "
                  f"({fora / len(bruto) * 100:.1f}%) — {', '.join(culpadas)}")
        bloco["symbol"] = simbolo
        quadros.append(bloco)
        metas[simbolo] = meta

    longo = pd.concat(quadros).sort_index()
    instantes = {t: i for i, t in enumerate(sorted(longo.index.unique()))}
    longo["time_idx"] = longo.index.map(instantes).astype("int64")
    longo = longo.reset_index()

    comuns = sorted(set.intersection(*[set(q.columns) for q in quadros]) - {"janela", "symbol"})
    return longo, comuns, alvo, metas


def cortes(longo, encoder):
    """Ultimo time_idx da janela 0, e a subdivisao de validacao dentro dela."""
    zero = longo.loc[longo["janela"] == 0, "time_idx"]
    fim_base = int(zero.max())
    marcos = np.sort(zero.unique())
    corte_val = int(marcos[int(len(marcos) * (1 - FRACAO_VALIDACAO))])
    # Purga: a validacao comeca depois de um encoder inteiro de distancia.
    return {"fim_treino": corte_val - encoder, "fim_base": fim_base,
            "inicio_validacao": corte_val, "inicio_avaliacao": fim_base + 1}


def montar_datasets(longo, colunas, alvo, hiper, c, escala):
    """Conhecida no futuro vs observada no passado — e o que distingue o TFT.

    Calendario e conhecido antes de acontecer e entra no decoder; preco e
    indicador so existem depois que a barra fecha e ficam no encoder.
    """
    conhecidas = [x for x in colunas if x in CALENDARIO and x != alvo]
    observadas = [x for x in colunas if x not in CALENDARIO or x == alvo]

    # Com escala tratada os dados ja vieram padronizados na janela 0; deixar o
    # pytorch-forecasting padronizar de novo mudaria a referencia do corte.
    identidade = escala != "cru"
    escaladores = {x: None for x in colunas if x != alvo} if identidade else {}
    normalizador = (TorchNormalizer(method="identity", center=False)
                    if identidade else TorchNormalizer(method="standard"))

    comum = dict(
        time_idx="time_idx", target=alvo, group_ids=["symbol"],
        max_encoder_length=hiper["encoder"], min_encoder_length=hiper["encoder"],
        max_prediction_length=1, min_prediction_length=1,
        static_categoricals=["symbol"],
        time_varying_known_reals=conhecidas,
        time_varying_unknown_reals=observadas,
        target_normalizer=normalizador,
        scalers=escaladores,
        add_relative_time_idx=False, add_target_scales=False,
        allow_missing_timesteps=True,
    )

    treino = TimeSeriesDataSet(longo[longo.time_idx <= c["fim_treino"]], **comum)
    validacao = TimeSeriesDataSet.from_dataset(
        treino, longo[longo.time_idx <= c["fim_base"]],
        min_prediction_idx=c["inicio_validacao"], stop_randomization=True)
    avaliacao = TimeSeriesDataSet.from_dataset(
        treino, longo, min_prediction_idx=c["inicio_avaliacao"], stop_randomization=True)
    return treino, validacao, avaliacao, conhecidas, observadas


# --------------------------------------------------------------------------- metricas

def _mase(real, previsto, escala_naive):
    return float(np.mean(np.abs(real - previsto)) / escala_naive) if escala_naive else float("nan")


def _diebold_mariano(erro_a, erro_b, h=1):
    """Variancia por Newey-West com h-1 defasagens."""
    d = erro_a ** 2 - erro_b ** 2
    n = len(d)
    if n < 10:
        return None, None
    media = d.mean()
    gamma = [np.sum((d[k:] - media) * (d[:n - k] - media)) / n for k in range(h)]
    var = gamma[0] + 2 * sum(gamma[1:])
    if var <= 0:
        return None, None
    est = media / np.sqrt(var / n)
    from math import erfc, sqrt
    return float(est), float(erfc(abs(est) / sqrt(2)))


def avaliar(real, previsto, naive, passos_treino, natureza):
    """`passos_treino` ja vem como |y[t]-y[t-1]| da janela 0, serie a serie."""
    erro = real - previsto
    erro_naive = real - naive
    escala = float(np.mean(passos_treino)) if len(passos_treino) else 0.0

    direcional = None
    if natureza == "retorno" and np.unique(np.sign(real)).size > 1 and np.unique(np.sign(previsto)).size > 1:
        direcional = float(np.mean(np.sign(real) == np.sign(previsto)))

    est, p = _diebold_mariano(erro, erro_naive)
    return {
        "n": int(len(real)),
        "rmse": float(np.sqrt(np.mean(erro ** 2))),
        "mae": float(np.mean(np.abs(erro))),
        "mase": _mase(real, previsto, escala),
        "rmse_naive": float(np.sqrt(np.mean(erro_naive ** 2))),
        "razao_rmse_naive": float(np.sqrt(np.mean(erro ** 2)) / np.sqrt(np.mean(erro_naive ** 2))),
        "acuracia_direcional": direcional,
        "dm_estatistica": est,
        "dm_p_valor": p,
        "versao_metricas": VERSAO_METRICAS,
    }


def avaliar_por_serie(previsoes, passos_por_serie, natureza):
    """Um bloco de metricas por moeda.

    Medir as cinco juntas somaria erro em dolar do EURUSD com erro em iene do
    USDJPY: o RMSE do monte fica dominado pela serie de maior escala e nao
    significa nada. O Diebold-Mariano tambem pressupoe uma serie so.
    """
    saida = {}
    for simbolo, bloco in previsoes.groupby("symbol", sort=True):
        ok = (np.isfinite(bloco["real"]) & np.isfinite(bloco["previsto"])
              & np.isfinite(bloco["naive"]))
        bloco = bloco[ok]
        if bloco.empty:
            continue
        saida[str(simbolo)] = avaliar(
            bloco["real"].to_numpy("float64"),
            bloco["previsto"].to_numpy("float64"),
            bloco["naive"].to_numpy("float64"),
            passos_por_serie.get(simbolo, np.array([])),
            natureza)
    return saida


def resumo_entre_series(por_serie):
    """O que da para somar entre moedas: so o que e adimensional.

    RMSE e MAE ficam de fora de proposito. Media de RMSE entre series de
    escalas diferentes nao tem unidade nem significado, e numero guardado
    acaba citado.
    """
    if not por_serie:
        return None
    razoes = [m["razao_rmse_naive"] for m in por_serie.values()]
    mases = [m["mase"] for m in por_serie.values()]
    direcionais = [m["acuracia_direcional"] for m in por_serie.values()
                   if m["acuracia_direcional"] is not None]
    return {
        "n_series": len(por_serie),
        "n": int(sum(m["n"] for m in por_serie.values())),
        "mase": float(np.mean(mases)),
        "razao_rmse_naive": float(np.mean(razoes)),
        "acuracia_direcional": float(np.mean(direcionais)) if direcionais else None,
        "series_que_batem_naive": int(sum(1 for r in razoes if r < 1.0)),
        "pior_razao": float(max(razoes)),
        "melhor_razao": float(min(razoes)),
        "rmse": None, "mae": None, "dm_p_valor": None,
        "aviso": "medias adimensionais entre moedas; RMSE e MAE nao se somam "
                 "entre series de escalas diferentes",
        "versao_metricas": VERSAO_METRICAS,
    }


def cobertura_intervalos(previsoes, quantis):
    """O intervalo de 80% contem mesmo 80% dos valores?

    Sem isto os quantis sao colunas que ninguem confere. E a unica coisa que o
    TFT entrega e os outros dois modelos nao.
    """
    pares = pares_de_intervalo(quantis)
    if not pares:
        return {}
    saida = {}
    for simbolo, bloco in previsoes.groupby("symbol", sort=True):
        linhas = []
        for baixo, alto in pares:
            c_baixo, c_alto = nome_quantil(baixo), nome_quantil(alto)
            if c_baixo not in bloco.columns or c_alto not in bloco.columns:
                continue
            inf = bloco[c_baixo].to_numpy("float64")
            sup = bloco[c_alto].to_numpy("float64")
            real = bloco["real"].to_numpy("float64")
            ok = np.isfinite(inf) & np.isfinite(sup) & np.isfinite(real)
            if not ok.any():
                continue
            dentro = (real[ok] >= np.minimum(inf, sup)[ok]) & \
                     (real[ok] <= np.maximum(inf, sup)[ok])
            linhas.append({
                "intervalo": f"{c_baixo}-{c_alto}",
                "nominal": round(alto - baixo, 4),
                "observado": float(np.mean(dentro)),
                "largura_media": float(np.mean(np.abs(sup - inf)[ok])),
                "n": int(ok.sum()),
            })
        if linhas:
            saida[str(simbolo)] = linhas
    return saida


# --------------------------------------------------------------------------- execucao

def ajustar_lote(lote_base, dispositivo):
    if dispositivo == "cpu" or not torch.cuda.is_available():
        return lote_base, "cpu"
    props = torch.cuda.get_device_properties(0)
    gb = props.total_memory / 1e9
    # Pascal de consumo nao tem Tensor Core: sem precisao mista, e lote menor.
    return (lote_base if gb >= 3.5 else min(lote_base, 32)), f"{props.name} ({gb:.1f} GB)"


def executar(caminhos, args, hiper, cfg, modo="separado"):
    inicio_total = time.time()
    alvo, features, natureza = cfg["alvo"], cfg["features"], cfg["natureza"]

    longo, colunas, alvo, metas = carregar(caminhos, args.conjunto, args.escala,
                                           alvo, features)
    c = cortes(longo, hiper["encoder"])
    treino, validacao, avaliacao, conhecidas, observadas = montar_datasets(
        longo, colunas, alvo, hiper, c, args.escala)

    lote, nome_dev = ajustar_lote(hiper["lote"], args.dispositivo)
    print(f"  {len(longo)} linhas | {longo.symbol.nunique()} serie(s) | "
          f"{len(conhecidas)} conhecidas + {len(observadas)} observadas")
    print(f"  amostras: treino {len(treino)} | validacao {len(validacao)} | "
          f"avaliacao {len(avaliacao)}")
    print(f"  dispositivo: {nome_dev} | lote {lote} | encoder {hiper['encoder']}")

    pl.seed_everything(SEED, workers=True)

    # num_workers=0: no Windows o spawn reimporta o script e trava o DataLoader.
    dl_tr = treino.to_dataloader(train=True, batch_size=lote, num_workers=0)
    dl_va = validacao.to_dataloader(train=False, batch_size=lote * 2, num_workers=0)
    dl_av = avaliacao.to_dataloader(train=False, batch_size=lote * 2, num_workers=0)

    perda = QuantileLoss(QUANTIS) if args.perda == "quantil" else RMSE()
    modelo = TemporalFusionTransformer.from_dataset(
        treino,
        learning_rate=args.lr,
        hidden_size=hiper["hidden"],
        attention_head_size=hiper["cabecas"],
        dropout=hiper["dropout"],
        hidden_continuous_size=hiper["continuo"],
        loss=perda,
        log_interval=-1,
        optimizer="adam",
    )
    n_param = sum(p.numel() for p in modelo.parameters())
    print(f"  TFT: {n_param:,} parametros ({n_param / max(1, len(treino)):.1f} por amostra)")

    parada = EarlyStopping(monitor="val_loss", patience=args.paciencia,
                           mode="min", verbose=False)

    class ProgressoEpocas(pl.Callback):
        def on_validation_epoch_end(self, trainer, pl_module):
            if trainer.sanity_checking:
                return
            epoca = trainer.current_epoch + 1
            total = trainer.max_epochs
            val = trainer.callback_metrics.get("val_loss")
            val_txt = f" | val {float(val):.6f}" if val is not None else ""
            print(f"    progresso {epoca / total * 100:5.1f}%"
                  f" | epoca {epoca}/{total}{val_txt}", flush=True)

    treinador = pl.Trainer(
        max_epochs=args.epocas,
        accelerator="cpu" if nome_dev == "cpu" else "gpu",
        devices=1,
        gradient_clip_val=0.1,
        callbacks=[parada, ProgressoEpocas()],
        enable_checkpointing=False,
        logger=False,
        enable_model_summary=False,
        enable_progress_bar=args.verboso,
    )

    inicio = time.time()
    treinador.fit(modelo, train_dataloaders=dl_tr, val_dataloaders=dl_va)
    segundos = time.time() - inicio
    epocas = int(treinador.current_epoch)
    melhor_val = float(parada.best_score) if parada.best_score is not None else float("nan")
    print(f"    {epocas} epocas em {segundos:.1f}s | melhor val {melhor_val:.6f}")

    saida = modelo.predict(dl_av, mode="prediction", return_index=True, return_y=True)
    previsto = para_numpy_cpu(saida.output).reshape(-1)
    real = para_numpy_cpu(saida.y[0]).reshape(-1)
    indice = saida.index.copy()

    bandas = None
    if args.perda == "quantil":
        q = modelo.predict(dl_av, mode="quantiles")
        bandas = para_numpy_cpu(q).reshape(len(previsto), -1)

    # O alvo pode ter escalador diferente por moeda; desfaz serie a serie.
    simbolos = indice["symbol"].to_numpy()
    real_nat = np.empty_like(real, dtype="float64")
    prev_nat = np.empty_like(previsto, dtype="float64")
    for s in np.unique(simbolos):
        par = parametros_escala(metas[s], alvo)
        m = simbolos == s
        real_nat[m] = desfazer(real[m].astype("float64"), par)
        prev_nat[m] = desfazer(previsto[m].astype("float64"), par)

    # Naive: em nivel repete o valor anterior da propria serie, em retorno preve zero.
    chave = longo.set_index(["symbol", "time_idx"])[alvo]
    if natureza == "nivel":
        anterior = np.array([
            chave.get((s, t - 1), np.nan)
            for s, t in zip(simbolos, indice["time_idx"].to_numpy())])
        naive = np.empty_like(real_nat)
        for s in np.unique(simbolos):
            m = simbolos == s
            naive[m] = desfazer(anterior[m].astype("float64"), parametros_escala(metas[s], alvo))
    else:
        naive = np.zeros_like(real_nat)

    # O descarte de NaN agora acontece dentro de avaliar_por_serie, moeda a moeda.

    # O passo do naive e medido DENTRO de cada serie: diferenciar atravessando a
    # fronteira entre moedas inventaria um salto que nao existe.
    passos_por_serie = {}
    base_treino = longo[longo.janela == 0]
    for s_nome, bloco in base_treino.groupby("symbol", sort=True):
        serie = desfazer(bloco.sort_values("time_idx")[alvo].to_numpy("float64"),
                         parametros_escala(metas[s_nome], alvo))
        passos_por_serie[s_nome] = np.abs(np.diff(serie))

    janela_por_idx = longo.drop_duplicates("time_idx").set_index("time_idx")["janela"]
    previsoes = pd.DataFrame({
        "symbol": simbolos,
        "time_idx": indice["time_idx"].to_numpy(),
        "janela": janela_por_idx.reindex(indice["time_idx"]).to_numpy(),
        "real": real_nat, "previsto": prev_nat, "naive": naive,
    })
    if bandas is not None:
        for i, qq in enumerate(QUANTIS):
            previsoes[nome_quantil(qq)] = bandas[:, i]

    # Metricas por moeda; o agregado so guarda o que e adimensional.
    por_serie = avaliar_por_serie(previsoes, passos_por_serie, natureza)
    agregado = resumo_entre_series(por_serie) if len(por_serie) > 1 else None
    cobertura = cobertura_intervalos(previsoes, QUANTIS) if bandas is not None else {}

    # RMSE por janela tambem por moeda: empilhar aqui misturaria as unidades.
    por_janela = {}
    for s_nome, bloco in previsoes.groupby("symbol", sort=True):
        serie_janela = (bloco.assign(e2=(bloco["real"] - bloco["previsto"]) ** 2)
                        .groupby("janela")["e2"].mean().pow(0.5).round(10))
        por_janela[str(s_nome)] = {str(k): float(v) for k, v in serie_janela.items()}

    pasta_treinos = Path(args.saida) if args.saida else Path(__file__).resolve().parent / "treinos"
    id_treino = proximo_id(pasta_treinos, args.maquina)

    relatorio = {
        "gerado_por": Path(__file__).name,
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "origem": [str(x) for x in caminhos],
        "conjunto": args.conjunto, "escala": args.escala,
        "natureza_alvo": natureza, "alvo": alvo,
        "n_features": len(features), "arquitetura": args.perda,
        "series": sorted(metas),
        "variaveis": {"estaticas": ["symbol"], "conhecidas": conhecidas,
                      "observadas": observadas},
        "hiperparametros": {**hiper, "lote_efetivo": lote, "lr": args.lr,
                            "epocas_max": args.epocas, "paciencia": args.paciencia,
                            "gradient_clip_val": 0.1, "perda": args.perda,
                            "quantis": QUANTIS if args.perda == "quantil" else None,
                            "precisao_mista": False},
        "parametros_modelo": n_param,
        "dispositivo": nome_dev, "seed": SEED,
        "split": {**{k: int(v) for k, v in c.items()},
                  "amostras_treino": len(treino), "amostras_validacao": len(validacao),
                  "amostras_avaliacao": len(avaliacao),
                  "fracao_validacao": FRACAO_VALIDACAO, "purga": hiper["encoder"]},
        "treino": {"epocas_rodadas": epocas, "melhor_perda_validacao": melhor_val,
                   "segundos": round(segundos, 1)},
        "modo": modo,
        "metricas": por_serie,
        "metricas_agregado": agregado,
        "cobertura_intervalos": cobertura,
        "rmse_por_janela": por_janela,
    }
    parametros = {
        "id": id_treino, "modelo": NOME_MODELO, "variante": args.perda,
        "diretorio_dados": cfg["diretorio"],
        "simbolo": "TODAS" if len(metas) > 1 else sorted(metas)[0],
        "modo": modo, "n_series": len(metas),
        "timeframe": args.timeframe, "conjunto": args.conjunto,
        "escala": args.escala, "alvo": alvo, "features": features,
        "ordem": "", "sazonal": "", "natureza_alvo": natureza,
        "series": sorted(metas), "variaveis": relatorio["variaveis"],
        "hiperparametros": relatorio["hiperparametros"],
        "parametros_modelo": n_param, "dispositivo": nome_dev, "seed": SEED,
        "split": relatorio["split"], "janelas": int(janela_por_idx.max()),
        "linhas_treino": len(treino), "linhas_avaliacao": len(avaliacao),
        "origem": [str(x) for x in caminhos], "versao_metricas": VERSAO_METRICAS,
    }
    parametros["fingerprint"] = fingerprint(
        {k: v for k, v in parametros.items() if k not in ("id", "split")})

    if not args.forcar:
        anterior = procurar_fingerprint(pasta_treinos, parametros["fingerprint"])
        if anterior is not None:
            print(f"\n  ja existe treino com estes parametros: {anterior.get('pasta')} "
                  f"({anterior.get('data')}) RMSE {anterior.get('rmse')}")
            if ler_linha("  rodar de novo? [s/N] ").strip().lower() not in ("s", "sim"):
                return None, None

    parametros["segundos"] = round(time.time() - inicio_total, 1)
    nome_pasta = (f"{id_treino}_{parametros['simbolo']}_{args.timeframe}_"
                  f"{args.conjunto}_{args.perda}_{modo}")

    def gravar_modelo(caminho_base):
        destino = Path(str(caminho_base) + ".ckpt")
        treinador.save_checkpoint(str(destino))
        return destino

    registrar(pasta_treinos, nome_pasta, parametros, relatorio,
              previsoes=previsoes.set_index("time") if "time" in previsoes.columns
              else previsoes,
              salvar_modelo=gravar_modelo if cfg["salvar_modelo"] else None,
              resumo=resumir(relatorio, nome_pasta))
    return previsoes, relatorio


def _tabela_por_serie(por_serie):
    """Uma linha por moeda. Sem total: as unidades nao se somam."""
    linhas = [f"  {'moeda':<8} {'RMSE':>12} {'naive':>12} {'razao':>7} "
              f"{'MASE':>7} {'DM p':>7} {'direc':>7}"]
    for simbolo in sorted(por_serie):
        m = por_serie[simbolo]
        dm = f"{m['dm_p_valor']:.4f}" if m["dm_p_valor"] is not None else "—"
        direc = f"{m['acuracia_direcional']:.4f}" if m["acuracia_direcional"] is not None else "—"
        linhas.append(f"  {simbolo:<8} {m['rmse']:>12.6g} {m['rmse_naive']:>12.6g} "
                      f"{m['razao_rmse_naive']:>7.4f} {m['mase']:>7.4f} {dm:>7} {direc:>7}")
    return linhas


def _tabela_cobertura(cobertura):
    linhas = []
    for simbolo in sorted(cobertura):
        linhas.append(f"  {simbolo}")
        linhas.append(f"    {'intervalo':<12} {'nominal':>8} {'observado':>10} {'largura':>12}")
        for item in cobertura[simbolo]:
            linhas.append(f"    {item['intervalo']:<12} {item['nominal']:>7.1%} "
                          f"{item['observado']:>9.1%} {item['largura_media']:>12.6g}")
    return linhas


def resumir(relatorio, nome_pasta):
    por_serie = relatorio["metricas"]
    linhas = [nome_pasta, "=" * len(nome_pasta), ""]
    linhas.append(f"  alvo .......: {relatorio['alvo']}")
    linhas.append(f"  features ...: {relatorio['n_features']}")
    linhas.append(f"  arquitetura : {relatorio['arquitetura']}")
    linhas.append(f"  modo .......: {relatorio.get('modo', 'separado')}"
                  f"  ({len(por_serie)} serie(s))")
    linhas.append(f"  epocas .....: {relatorio['treino']['epocas_rodadas']}"
                  f" em {relatorio['treino']['segundos']}s")
    linhas.append("")
    linhas.append("  DESEMPENHO POR MOEDA")
    linhas += _tabela_por_serie(por_serie)

    ag = relatorio.get("metricas_agregado")
    if ag:
        linhas.append("")
        linhas.append("  AGREGADO (so o que e adimensional)")
        linhas.append(f"    MASE medio .........: {ag['mase']:.4f}")
        linhas.append(f"    razao media ........: {ag['razao_rmse_naive']:.4f}")
        linhas.append(f"    batem o naive ......: {ag['series_que_batem_naive']}"
                      f"/{ag['n_series']}")
        linhas.append(f"    melhor / pior razao : {ag['melhor_razao']:.4f}"
                      f" / {ag['pior_razao']:.4f}")
        linhas.append("    RMSE e MAE ficam de fora: nao se somam entre moedas.")

    cobertura = relatorio.get("cobertura_intervalos") or {}
    if cobertura:
        linhas.append("")
        linhas.append("  COBERTURA DOS INTERVALOS")
        linhas += _tabela_cobertura(cobertura)
    return "\n".join(linhas)


def imprimir_resultado(relatorio, nome_pasta):
    print()
    for linha in _tabela_por_serie(relatorio["metricas"]):
        print(linha)
    ag = relatorio.get("metricas_agregado")
    if ag:
        print(f"  agregado: MASE medio {ag['mase']:.4f} | razao media "
              f"{ag['razao_rmse_naive']:.4f} | batem o naive "
              f"{ag['series_que_batem_naive']}/{ag['n_series']}")
    cobertura = relatorio.get("cobertura_intervalos") or {}
    if cobertura:
        print("  cobertura dos intervalos:")
        for linha in _tabela_cobertura(cobertura):
            print(f"  {linha}")
    print(f"  gravado em {nome_pasta}")


# --------------------------------------------------------------------------- interface

# ==========================================================================================
# CATALOGO DE TREINOS
# ==========================================================================================
# Duplicado em cada script de modelo, por decisao de projeto. As colunas e a
# ordem precisam ser IDENTICAS nos quatro, senao a comparacao final nao casa —
# por isso a conferencia de esquema em `registrar`.

def grupo_da_coluna(nome: str) -> str:
    if nome in CONTROLE_COLS:
        return "controle"
    if nome in CALENDARIO:
        return "calendario"
    corpo = nome.split("_", 1)[1] if nome[:2] in ("M_", "C_", "T_") else nome
    if corpo.startswith("sp_"):
        return "sp500"
    if corpo.startswith("sazonal_"):
        return "sazonal"
    return "base"


def agrupar(colunas):
    saida: dict[str, list[str]] = {}
    for c in colunas:
        saida.setdefault(grupo_da_coluna(c), []).append(c)
    return saida


def proximo_id(pasta_treinos: Path, prefixo: str = "") -> str:
    """Maior ID gravado na pasta, mais um.

    Varre as pastas em vez de guardar contador: duas maquinas que sincronizam
    a pasta continuam a mesma sequencia, sem estado escondido.
    """
    if not pasta_treinos.exists():
        return f"{prefixo}0001"
    padrao = re.compile(rf"^{re.escape(prefixo)}(\d{{4}})_")
    numeros = [int(m.group(1)) for d in pasta_treinos.iterdir() if d.is_dir()
               for m in [padrao.match(d.name)] if m]
    return f"{prefixo}{max(numeros, default=0) + 1:04d}"


def fingerprint(parametros: dict) -> str:
    texto = json.dumps(parametros, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(texto.encode("utf-8")).hexdigest()[:8]


def procurar_fingerprint(pasta_treinos: Path, fp: str):
    arquivo = pasta_treinos / "catalogo.csv"
    if not arquivo.exists():
        return None
    try:
        cat = pd.read_csv(arquivo, sep="\t", dtype=str)
    except Exception:
        return None
    achadas = cat[cat.get("fingerprint", pd.Series(dtype=str)) == fp]
    return achadas.iloc[-1].to_dict() if len(achadas) else None


def ambiente() -> dict:
    info = {
        "maquina": socket.gethostname(),
        "sistema": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "executado_em": datetime.now().isoformat(timespec="seconds"),
        "bibliotecas": {},
    }
    for nome in BIBLIOTECAS:
        try:
            info["bibliotecas"][nome] = getattr(__import__(nome), "__version__", "?")
        except Exception:
            pass
    return info


def registrar(pasta_treinos: Path, nome_pasta: str, parametros: dict, metricas: dict,
              previsoes=None, salvar_modelo=None, resumo: str = "") -> Path:
    destino = pasta_treinos / nome_pasta
    destino.mkdir(parents=True, exist_ok=True)

    for arquivo, dado in (("parametros.json", parametros), ("metricas.json", metricas),
                          ("ambiente.json", ambiente())):
        with open(destino / arquivo, "w", encoding="utf-8") as f:
            json.dump(dado, f, ensure_ascii=False, indent=2, default=str)
    if resumo:
        (destino / "resumo.txt").write_text(resumo, encoding="utf-8")

    salvou_prev = previsoes is not None
    if salvou_prev:
        previsoes.to_csv(destino / "previsoes.csv", sep="\t", encoding="utf-8",
                         float_format="%.10g")

    arquivo_modelo = ""
    if salvar_modelo is not None:
        try:
            caminho = salvar_modelo(destino / "modelo")
            arquivo_modelo = Path(caminho).name if caminho else ""
        except Exception as e:
            print(f"  nao consegui salvar o modelo: {type(e).__name__}: {e}")

    series = parametros.get("series") or [parametros.get("simbolo", "")]
    comum = {
        "id": parametros.get("id", ""), "data": ambiente()["executado_em"],
        "maquina": socket.gethostname(), "modelo": NOME_MODELO,
        "variante": parametros.get("variante", ""),
        "diretorio_dados": parametros.get("diretorio_dados", ""),
        "timeframe": parametros.get("timeframe", ""),
        "conjunto": parametros.get("conjunto", ""),
        "escala": parametros.get("escala", ""), "alvo": parametros.get("alvo", ""),
        "n_features": len(parametros.get("features", [])),
        "features": ",".join(parametros.get("features", [])),
        "ordem": str(parametros.get("ordem", "")),
        "sazonal": str(parametros.get("sazonal", "")),
        "janelas": parametros.get("janelas", ""),
        "linhas_treino": parametros.get("linhas_treino", ""),
        "linhas_avaliacao": parametros.get("linhas_avaliacao", ""),
        "segundos": parametros.get("segundos", ""),
        "previsoes_salvas": int(salvou_prev), "modelo_salvo": arquivo_modelo,
        "fingerprint": parametros.get("fingerprint", ""), "pasta": nome_pasta,
        "modo": parametros.get("modo", "separado"),
        "n_series": len(series), "series": ",".join(sorted(series)),
        "versao_catalogo": VERSAO_CATALOGO,
    }

    def montar(simbolo, m, agregado):
        # O V1 nomeia razao_rmse e dm_pvalor; os scripts neurais usam
        # razao_rmse_naive e dm_p_valor. O catalogo aceita os dois nomes para
        # que a coluna signifique a mesma coisa nos quatro modelos.
        def num(valor):
            return "" if valor is None else valor
        return {**comum, "simbolo": simbolo, "agregado": int(agregado),
                "rmse": num(m.get("rmse")), "mae": num(m.get("mae")),
                "mase": num(m.get("mase")),
                "razao_naive": num(m.get("razao_rmse_naive", m.get("razao_rmse"))),
                "dm_p": num(m.get("dm_p_valor", m.get("dm_pvalor"))),
                "acuracia_direcional": num(m.get("acuracia_direcional"))}

    por_serie = metricas.get("metricas", {})
    if por_serie and not isinstance(next(iter(por_serie.values()), None), dict):
        por_serie = {parametros.get("simbolo", ""): por_serie}   # formato antigo

    linhas = [montar(s, por_serie[s], False) for s in sorted(por_serie)]
    agregado = metricas.get("metricas_agregado")
    if agregado:
        linhas.append(montar("TODAS", agregado, True))
    if not linhas:
        linhas = [montar(parametros.get("simbolo", ""), {}, False)]

    arquivo = pasta_treinos / "catalogo.csv"
    cabecalho = migrar_catalogo(arquivo)
    pd.DataFrame(linhas, columns=COLUNAS_CATALOGO).to_csv(
        arquivo, sep="\t", index=False, encoding="utf-8", mode="a", header=cabecalho)
    return destino


def migrar_catalogo(arquivo: Path) -> bool:
    """Deixa o catalogo com o cabecalho atual. Devolve se precisa escrever cabecalho.

    A versao antiga so avisava que o esquema divergia e escrevia por cima,
    desalinhando as colunas sem ninguem notar. Aqui o arquivo e reescrito com
    as colunas novas, guardando copia do anterior.
    """
    if not arquivo.exists():
        return True
    atual = pd.read_csv(arquivo, sep="\t", nrows=0).columns.tolist()
    if atual == COLUNAS_CATALOGO:
        return False

    antigo = pd.read_csv(arquivo, sep="\t", dtype=str)
    copia = arquivo.with_name(f"{arquivo.stem}_antes_v{VERSAO_CATALOGO}.csv")
    if not copia.exists():
        antigo.to_csv(copia, sep="\t", index=False, encoding="utf-8")
    for coluna in COLUNAS_CATALOGO:
        if coluna not in antigo.columns:
            antigo[coluna] = PADRAO_COLUNA_NOVA.get(coluna, "")
    if "series" in antigo.columns and "simbolo" in antigo.columns:
        vazio = antigo["series"].isna() | (antigo["series"] == "")
        antigo.loc[vazio, "series"] = antigo.loc[vazio, "simbolo"]
    antigo[COLUNAS_CATALOGO].to_csv(arquivo, sep="\t", index=False, encoding="utf-8")
    print(f"  catalogo migrado para a versao {VERSAO_CATALOGO}"
          f" ({len(antigo)} linha(s)); copia do anterior em {copia.name}")
    return False


def localizar(raiz, timeframe, conjunto):
    subpasta, sufixo, _, _ = CONJUNTOS[conjunto]
    pasta = Path(raiz) / TF_PASTA[timeframe] / subpasta
    if not pasta.exists():
        sys.exit(f"Pasta nao encontrada: {pasta}\nRode o script de tratamento antes.")
    arquivos = sorted(pasta.glob(f"*_{timeframe}_{sufixo}.csv"))
    if not arquivos:
        sys.exit(f"Nenhum arquivo *_{timeframe}_{sufixo}.csv em {pasta}")
    return arquivos


def simbolo_de(caminho, timeframe, conjunto):
    return caminho.stem.replace(f"_{timeframe}_{CONJUNTOS[conjunto][1]}", "")


def ler_linha(prompt=""):
    """input() que sobrevive a console com encoding errado.

    No PyCharm do Windows, colar texto pode entregar bytes UTF-16 com BOM
    (FF FE). O decodificador padrao espera UTF-8, levanta UnicodeDecodeError e
    derruba o script — e o processo ainda fica pendurado por causa das threads
    do runtime Fortran que vem com o scipy.
    """
    while True:
        try:
            texto = input(prompt)
        except UnicodeDecodeError:
            print("\n  (nao consegui ler o que foi digitado — provavelmente o "
                  "console mandou UTF-16.")
            print("   Digite em vez de colar, ou defina PYTHONIOENCODING=utf-8.)")
            continue
        except EOFError:
            sys.exit("\nEntrada encerrada.")
        # BOM, nulos e os "?" que sobram quando o console manda UTF-16
        for lixo in ("\ufeff", "\x00", "\ufffd"):
            texto = texto.replace(lixo, "")
        return texto.strip()


def menu(titulo, opcoes):
    """Aceita indice ou o proprio valor da opcao."""
    validos = {v for _, v in opcoes}
    print(f"\n [{titulo}]")
    for k, (rotulo, _) in enumerate(opcoes, 1):
        print(f"       {k}) {rotulo}")
    while True:
        r = ler_linha("     > ").strip()
        if r in validos:
            escolha = r
        elif r.isdigit() and 1 <= int(r) <= len(opcoes):
            escolha = opcoes[int(r) - 1][1]
        else:
            print("     opcao invalida.")
            continue
        print(f"     selecionado: {escolha}")
        return escolha


def inventario_tratado(pasta):
    """Quais conjuntos ja foram gerados aqui, e em quais timeframes.

    O menu precisa disso: a pasta crua existir nao significa que o 02 ou o 03
    ja rodaram ali. Sem essa checagem o usuario escolhe tres opcoes e so no
    fim descobre que nao ha dado tratado.
    """
    achado = {}
    for conj, (subpasta, sufixo) in CONJUNTOS_PASTA.items():
        tfs = [tf for tf, nome in TF_PASTA.items()
               if any((pasta / nome / subpasta).glob(f"*_{tf}_{sufixo}.csv"))]
        if tfs:
            achado[conj] = tfs
    return achado


def escolher_diretorio(raiz_dados):
    """Lista os diretorios de dados, com o periodo e o que ja foi tratado."""
    opcoes, inventarios = [], {}
    for nome in ("Moedas", "Moedas_Lote", "Moedas_Agregado"):
        pasta = Path(raiz_dados) / nome
        if not pasta.exists():
            continue
        amostra = next(iter(sorted(pasta.glob("*/*.csv"))), None)
        periodo = ""
        if amostra is not None:
            try:
                t = pd.read_csv(amostra, sep="\t", usecols=["time"],
                                parse_dates=["time"])["time"]
                periodo = f"{t.min().date()} -> {t.max().date()}"
            except Exception:
                pass
        inv = inventario_tratado(pasta)
        inventarios[nome] = inv
        tratado = (", ".join(f"{c} ({len(tfs)} tf)" for c, tfs in sorted(inv.items()))
                   if inv else "SEM dados tratados")
        opcoes.append((f"{nome:<18}{periodo:<26}tratado: {tratado}", nome))

    if not opcoes:
        sys.exit(f"Nenhum diretorio de dados em {raiz_dados}")
    if len(opcoes) == 1:
        escolha = opcoes[0][1]
        print(f"\n [Diretorio dos dados] {escolha} (unico disponivel)")
    else:
        escolha = menu("Diretorio dos dados", opcoes)

    if not inventarios.get(escolha):
        sys.exit(
            f"\n{escolha} nao tem dados tratados. Gere primeiro:\n"
            f'    python Tratamento\\02_dataset_base.py --raiz "{Path(raiz_dados) / escolha}"\n'
            f'    python Tratamento\\03_dataset_tecnico.py --raiz "{Path(raiz_dados) / escolha}"')
    return escolha, inventarios[escolha]


def inferir_natureza(coluna):
    return "retorno" if ("log_return" in coluna or "retorno" in coluna) else "nivel"


def para_numpy_cpu(valores):
    """Converte saidas do PyTorch para NumPy, copiando da GPU se necessario."""
    if isinstance(valores, torch.Tensor):
        return valores.detach().cpu().numpy()
    return np.asarray(valores)


def colunas_candidatas(df, escala, alvo):
    """Features possiveis: a escala pedida, mais as que ja nascem limitadas."""
    fora = CONTROLE_COLS | {alvo}
    sufixo = f"_{escala}"
    saida = []
    for c in df.columns:
        if c in fora or c.startswith("M_") or "_" not in c:
            continue
        if c.startswith("T_"):
            if escala != "cru" and c.endswith(sufixo):
                saida.append(c)
        elif escala == "cru" or f"T_{c.split('_', 1)[1]}{sufixo}" not in df.columns:
            saida.append(c)
    return saida


def pedir_quantidade(disponivel):
    """Quantas features usar. Quem decide e o usuario; o modelo so informa."""
    print(EXPLICACAO)
    print(f"\n  disponiveis neste arquivo: {disponivel}")
    print(f"  minimo {MIN_FEATURES} | sugerido {SUGERIDO} | sem teto rigido")
    while True:
        r = ler_linha(f"\n  quantas colunas voce quer usar? [{MIN_FEATURES}-{disponivel}] ").strip()
        if not r.isdigit():
            print("  informe um numero.")
        elif int(r) < MIN_FEATURES:
            print(f"  minimo {MIN_FEATURES}.")
        elif int(r) > disponivel:
            print(f"  so ha {disponivel} colunas disponiveis.")
        else:
            return int(r)


def escolher_colunas(disponiveis, quantidade):
    """Lista por grupo e exige exatamente `quantidade` escolhas."""
    grupos = agrupar(disponiveis)
    ordem = [g for g in ("base", "calendario", "sp500", "sazonal") if g in grupos]
    indice, n = {}, 0
    print()
    for g in ordem:
        print(f"  grupo {g}")
        for c in grupos[g]:
            n += 1
            indice[str(n)] = c
            indice[c] = c
            print(f"    {n:>3}) {c}")
    print(f"\n  aceita indice, nome ou grupo ({', '.join(ordem)})")

    while True:
        r = ler_linha(f"  escolha {quantidade}: ").strip()
        escolhidos, erro = [], None
        for parte in [x.strip() for x in r.split(",")]:
            if parte in grupos:
                escolhidos.extend(grupos[parte])
            elif parte in indice:
                escolhidos.append(indice[parte])
            else:
                erro = parte
                break
        escolhidos = list(dict.fromkeys(escolhidos))
        if erro is not None:
            print(f"  nao reconheci {erro!r}.")
        elif len(escolhidos) != quantidade:
            print(f"  voce escolheu {len(escolhidos)}, precisa de {quantidade}.")
        else:
            print(f"  selecionado: {', '.join(escolhidos)}")
            return escolhidos


def perguntar(args, raiz_dados):
    print("\n" + "=" * 58 + f"\n  {TITULO}\n" + "=" * 58)

    if args.diretorio:
        diretorio = args.diretorio
        inventario = inventario_tratado(Path(raiz_dados) / diretorio)
        if not inventario:
            sys.exit(f"{diretorio} nao tem dados tratados. Rode o 02 e o 03 apontando "
                     f'--raiz "{Path(raiz_dados) / diretorio}" antes.')
    else:
        diretorio, inventario = escolher_diretorio(raiz_dados)
    raiz = Path(raiz_dados) / diretorio


    # Conjunto ANTES do timeframe: so o conjunto escolhido diz quais
    # timeframes tem dado tratado nesta pasta.
    rotulos = {"02": "02_base     — suas colunas",
               "03": "03_tecnico  — colunas sugeridas"}
    if args.conjunto:
        if args.conjunto not in inventario:
            sys.exit(f"{diretorio} nao tem o conjunto {args.conjunto} tratado. "
                     f"Disponivel: {', '.join(sorted(inventario)) or 'nenhum'}")
    else:
        args.conjunto = menu("Conjunto de dados", [
            (f"{rotulos[c]}   ({len(inventario[c])} timeframe(s))", c)
            for c in sorted(inventario)])

    if not args.timeframe:
        args.timeframe = menu("Timeframe", [(t, t) for t in inventario[args.conjunto]])
    elif args.timeframe not in inventario[args.conjunto]:
        sys.exit(f"{diretorio}/{args.conjunto}: {args.timeframe} nao tratado. "
                 f"Disponivel: {', '.join(inventario[args.conjunto])}")

    arquivos = localizar(raiz, args.timeframe, args.conjunto)
    if not args.moeda:
        opcoes = [(simbolo_de(a, args.timeframe, args.conjunto),
                   simbolo_de(a, args.timeframe, args.conjunto)) for a in arquivos]
        opcoes.append(("todas (as cinco moedas)", "todas"))
        args.moeda = menu("Moeda", opcoes)

    varias = len(arquivos) > 1 and (not args.moeda or args.moeda.lower() == "todas")
    if not varias:
        args.modo = "separado"
    elif not args.modo:
        print("\n  Com mais de uma moeda ha dois jeitos de treinar, e eles")
        print("  respondem perguntas diferentes:")
        print("    separado — um modelo por moeda. E o que o SARIMAX e a BiLSTM")
        print("               fazem, entao a comparacao entre modelos fica direta.")
        print("    conjunto — um modelo so, com o symbol como variavel estatica.")
        print("               As cinco series somam observacoes e o modelo pode")
        print("               aproveitar o que aprende numa moeda nas outras.")
        print("               Em D1 isso importa: 651 barras viram ~3.000.")
        print("    ambos    — roda os dois, um apos o outro, e grava o tempo de")
        print("               cada um. E o unico jeito de saber se o treino")
        print("               conjunto ajudou ou atrapalhou cada moeda.")
        args.modo = menu("Modo de treino", [
            ("separado — um modelo por moeda", "separado"),
            ("conjunto — um modelo multi-serie", "conjunto"),
            ("ambos    — os dois, um apos o outro", "ambos")])

    if not args.escala:
        args.escala = menu("Escala", [("zscore", "zscore"), ("minmax", "minmax"),
                                      ("cru", "cru")])
    if not args.perda:
        faixas = " / ".join(f"{nome_quantil(a)}-{nome_quantil(b)}"
                            for a, b in pares_de_intervalo(QUANTIS))
        args.perda = menu("Perda", [
            (f"quantil {'/'.join(str(q) for q in QUANTIS)} "
             f"— {len(pares_de_intervalo(QUANTIS))} intervalo(s): {faixas}", "quantil"),
            ("rmse — so ponto", "rmse")])

    amostra = pd.read_csv(arquivos[0], sep="\t", nrows=5)
    alvos = [c for c in amostra.columns
             if c.startswith("T_") and c.endswith(f"_{args.escala}")] \
        if args.escala != "cru" else \
        [c for c in amostra.columns if c.startswith(("M_", "C_")) and "_" in c]
    alvo = args.alvo or menu("Coluna alvo (o que prever)", [(c, c) for c in alvos])
    natureza = inferir_natureza(alvo)
    print(f"     natureza: {natureza}")

    candidatas = colunas_candidatas(amostra, args.escala, alvo)
    if args.features:
        features = [c.strip() for c in args.features.split(",") if c.strip()]
        ausentes = [c for c in features if c not in amostra.columns]
        if ausentes:
            sys.exit(f"Colunas inexistentes no arquivo: {', '.join(ausentes)}")
        if len(features) < MIN_FEATURES:
            sys.exit(f"{len(features)} features; o minimo deste modelo e {MIN_FEATURES}.")
    else:
        features = escolher_colunas(candidatas, pedir_quantidade(len(candidatas)))

    # Sem nenhuma conhecida no futuro o decoder do TFT fica cego, e o modelo
    # perde justamente o que o diferencia da BiLSTM.
    if not any(c in CALENDARIO for c in features):
        sys.exit("O TFT precisa de ao menos 1 coluna conhecida no futuro "
                 f"(calendario): {', '.join(sorted(CALENDARIO))}")

    salvar_prev = args.salvar_previsoes
    if salvar_prev is None:
        print("\n [Salvar previsoes]")
        print("       o previsoes.csv permite reanalisar residuo depois;")
        print("       sem ele so ficam as metricas e o RMSE por janela.")
        salvar_prev = ler_linha("     salvar previsoes? [S/n] ").strip().lower() not in ("n", "nao")

    salvar_mod = args.salvar_modelo
    if salvar_mod is None:
        salvar_mod = ler_linha(f"     salvar o modelo treinado ({EXT_MODELO})? [S/n] ") \
            .strip().lower() not in ("n", "nao")

    return {"diretorio": diretorio, "raiz": raiz, "arquivos": arquivos, "alvo": alvo,
            "natureza": natureza, "features": features,
            "salvar_previsoes": salvar_prev, "salvar_modelo": salvar_mod}


def parse_args():
    p = argparse.ArgumentParser(description=f"{TITULO} sobre os datasets tratados.")
    p.add_argument("--raiz", default=None, help="Pasta Dados/ (contem Moedas, Moedas_Lote...)")
    p.add_argument("--diretorio", default=None,
                   choices=("Moedas", "Moedas_Lote", "Moedas_Agregado"))
    p.add_argument("--timeframe", default=None, choices=sorted(HIPER))
    p.add_argument("--conjunto", default=None, choices=sorted(CONJUNTOS))
    p.add_argument("--moeda", default=None)
    p.add_argument("--escala", default=None, choices=("zscore", "minmax", "cru"))
    p.add_argument("--perda", default=None, choices=("quantil", "rmse"))
    p.add_argument("--quantis", default=None,
                   help="Lista separada por virgula; precisa conter 0.5. "
                        f"Padrao: {','.join(str(q) for q in QUANTIS)}")
    p.add_argument("--modo", default=None, choices=("separado", "conjunto", "ambos"),
                   help="separado: um modelo por moeda. conjunto: um modelo "
                        "multi-serie. ambos: os dois, um apos o outro.")
    p.add_argument("--encoder", type=int, default=None)
    p.add_argument("--verboso", action="store_true")
    p.add_argument("--alvo", default=None)
    p.add_argument("--features", default=None, help="Lista separada por virgula.")
    p.add_argument("--epocas", type=int, default=60)
    p.add_argument("--paciencia", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--dispositivo", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--maquina", default="", help="Prefixo do ID, para nao colidir entre maquinas.")
    p.add_argument("--salvar-previsoes", dest="salvar_previsoes", default=None,
                   action=argparse.BooleanOptionalAction)
    p.add_argument("--salvar-modelo", dest="salvar_modelo", default=None,
                   action=argparse.BooleanOptionalAction)
    p.add_argument("--forcar", action="store_true")
    p.add_argument("--saida", default=None)
    return p.parse_args()


def main():
    global QUANTIS
    args = parse_args()
    if args.quantis:
        try:
            QUANTIS = validar_quantis([float(q) for q in args.quantis.split(",") if q.strip()])
        except ValueError as erro_q:
            sys.exit(f"--quantis invalido: {erro_q}")

    raiz_dados = Path(args.raiz) if args.raiz else (
        Path(getattr(cfg, "RAIZ_MOEDAS", ".")).parent if cfg else None)
    if raiz_dados is None or not Path(raiz_dados).exists():
        sys.exit("Informe --raiz apontando para a pasta Dados/.")

    cfg_treino = perguntar(args, raiz_dados)
    arquivos = cfg_treino["arquivos"]

    if args.moeda and args.moeda.lower() != "todas":
        arquivos = [a for a in arquivos
                    if simbolo_de(a, args.timeframe, args.conjunto) == args.moeda.upper()]
        if not arquivos:
            sys.exit(f"Moeda '{args.moeda}' nao encontrada neste timeframe.")

    hiper = dict(HIPER[args.timeframe])
    if args.encoder:
        hiper["encoder"] = args.encoder

    modo = args.modo or "separado"
    if len(arquivos) == 1:
        modo = "separado"

    # Cada tarefa e um treino independente, com pasta e ID proprios.
    tarefas = []
    if modo in ("separado", "ambos"):
        tarefas += [("separado", [a],
                     simbolo_de(a, args.timeframe, args.conjunto)) for a in arquivos]
    if modo in ("conjunto", "ambos"):
        tarefas.append(("conjunto", list(arquivos), "TODAS"))

    print(f"\n{args.timeframe} | {args.conjunto} | {args.escala} | {args.perda} "
          f"| alvo {cfg_treino['alvo']} | modo {modo}")
    if len(tarefas) > 1:
        print(f"  {len(tarefas)} treino(s) nesta execucao")

    ok = erro = 0
    tempos = []
    for n, (modo_tarefa, caminhos, marca) in enumerate(tarefas, 1):
        print(f"\n[{n}/{len(tarefas)}] {marca} — modo {modo_tarefa}")
        comeco = time.time()
        try:
            previsoes, relatorio = executar(caminhos, args, hiper, cfg_treino,
                                            modo=modo_tarefa)
            segundos = round(time.time() - comeco, 1)
            if relatorio is not None:
                imprimir_resultado(relatorio, marca)
                ok += 1
                tempos.append((modo_tarefa, marca, segundos,
                               relatorio["treino"]["epocas_rodadas"]))
            else:
                print(f"  pulado ({segundos}s)")
        except Exception as e:
            print(f"  FALHA - {type(e).__name__}: {e}")
            erro += 1

    if modo == "ambos" and tempos:
        imprimir_tempos(tempos)

    destino = Path(args.saida) if args.saida else Path(__file__).resolve().parent / "treinos"
    print(f"\n{ok} treino(s) concluido(s), {erro} falha(s). "
          f"Catalogo: {destino / 'catalogo.csv'}")


def imprimir_tempos(tempos):
    """Quanto custou cada jeito. E metade da resposta de 'vale treinar junto?'"""
    print("\n" + "=" * 66)
    print("  TEMPO POR TREINO")
    print("=" * 66)
    print(f"  {'modo':<10} {'moeda':<9} {'segundos':>10} {'epocas':>8}")
    for modo_tarefa, marca, segundos, epocas in tempos:
        print(f"  {modo_tarefa:<10} {marca:<9} {segundos:>10.1f} {epocas:>8}")

    soma = {}
    for modo_tarefa, _, segundos, _ in tempos:
        soma[modo_tarefa] = soma.get(modo_tarefa, 0.0) + segundos
    print("  " + "-" * 40)
    for modo_tarefa, total in sorted(soma.items()):
        horas, resto = divmod(int(total), 3600)
        minutos, seg = divmod(resto, 60)
        print(f"  {modo_tarefa:<10} {'TOTAL':<9} {total:>10.1f}"
              f"   ({horas:02d}:{minutos:02d}:{seg:02d})")
    if len(soma) == 2 and soma.get("conjunto"):
        razao = soma["separado"] / soma["conjunto"]
        print(f"\n  o separado levou {razao:.2f}x o tempo do conjunto")


if __name__ == "__main__":
    # os._exit em vez de sair normalmente: o runtime Fortran que vem com o
    # scipy deixa threads nao-daemon vivas e o processo fica pendurado depois
    # que main() ja terminou (ou morreu).
    codigo = 0
    inicio = datetime.now()
    cronometro = time.perf_counter()
    print(f"\nInicio do processamento: {inicio:%d/%m/%Y %H:%M:%S}", flush=True)
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrompido.")
        codigo = 130
    except SystemExit as e:
        codigo = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        if e.code not in (None, 0):
            print(e.code)
    except Exception:
        import traceback
        traceback.print_exc()
        codigo = 1
    fim = datetime.now()
    decorrido = int(time.perf_counter() - cronometro)
    horas, resto = divmod(decorrido, 3600)
    minutos, segundos = divmod(resto, 60)
    print(f"\nFim do processamento:    {fim:%d/%m/%Y %H:%M:%S}")
    print(f"Tempo total:             {horas:02d}:{minutos:02d}:{segundos:02d}")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(codigo)
