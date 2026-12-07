# -*- coding: utf-8 -*-
"""
BiLSTM em Keras/TensorFlow sobre os datasets _02_base e _03_tecnico.

Mesmo preparo, mesmo corte e mesmas metricas do 1_bilstm_torch.py, trocando so
o framework. Serve para conferir se o resultado depende da implementacao.

Instale uma pilha de cada vez: TensorFlow e PyTorch com CUDA no mesmo ambiente
disputam VRAM e versoes de driver.

    python 2_bilstm_keras.py
    python 2_bilstm_keras.py --timeframe H4 --conjunto 03 --moeda EURUSD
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
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd

# Console do Windows nem sempre esta em UTF-8; sem isso, acentos e texto colado
# quebram a leitura.
for _fluxo in (sys.stdin, sys.stdout, sys.stderr):
    try:
        _fluxo.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Tratamento"))
try:
    import config as cfg
except ImportError:
    cfg = None

SEED = 42
VERSAO_METRICAS = "1"
FRACAO_VALIDACAO = 0.15

NOME_MODELO = "BILSTM-KERAS"
VERSAO_CATALOGO = "2"
BIBLIOTECAS = ("numpy", "pandas", "tensorflow", "keras")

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

MIN_FEATURES = 3
TITULO = "BiLSTM (Keras/TensorFlow) — treino"
EXT_MODELO = ".keras"
SUGERIDO = "8 a 16"
EXPLICACAO = """
  A rede aprende combinacoes nao-lineares das colunas, entao coluna redundante
  nao atrapalha como no SARIMAX. O limite aqui e dado por LINHA, nao por coluna.

  Minimo  : 3 features  (abaixo disso nao ha o que a recorrencia combine)
  Sugerido: 8 a 16
  Maximo  : sem limite pratico no nosso volume

  Atencao em D1: 651 linhas de treino. Com 16 features o modelo fica com ~22
  parametros por observacao, o que e muito. Prefira 8 a 10 colunas ali.

  Atencao com o grupo sp500: 14,6% das barras nao tem S&P500 valido. Essas
  linhas caem do treino. O script avisa quantas."""


CONTROLE = ("janela", "symbol", "timeframe")

CONJUNTOS = {
    "02": ("_02_base", "base", "fechamento", "nivel"),
    "03": ("_03_tecnico", "tecnico", "log_return", "retorno"),
}

TF_PASTA = {"M30": "30min", "H1": "1h", "H4": "4h", "D1": "1d"}

CONJUNTOS_PASTA = {k: (v[0], v[1]) for k, v in CONJUNTOS.items()}

HIPER = {
    "M30": {"lookback": 48, "camadas": 2, "unidades": 64, "dropout": 0.20, "lote": 128},
    "H1":  {"lookback": 24, "camadas": 2, "unidades": 64, "dropout": 0.20, "lote": 64},
    "H4":  {"lookback": 12, "camadas": 1, "unidades": 48, "dropout": 0.20, "lote": 64},
    "D1":  {"lookback": 10, "camadas": 1, "unidades": 32, "dropout": 0.30, "lote": 32},
}


# --------------------------------------------------------------------------- dados

def selecionar_colunas(df, escala):
    """Features na escala pedida; a coluna com gemea T_ cede o lugar para ela."""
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


def carregar(caminho):
    df = pd.read_csv(caminho, sep="\t", encoding="utf-8",
                     index_col="time", parse_dates=["time"])
    with open(str(caminho).replace(".csv", ".json"), encoding="utf-8") as f:
        meta = json.load(f)
    return df, meta


def janelar(X, y, L):
    """Entrada [t-L, t-1], alvo em t."""
    vis = np.lib.stride_tricks.sliding_window_view(X, L, axis=0).transpose(0, 2, 1)
    return np.ascontiguousarray(vis[:-1]), y[L:]


def preparar(df, meta, alvo, features, L):
    """Monta X e y com as colunas que o usuario escolheu.

    O dropna e onde o grupo sp500 cobra o preco: 14,6% das barras nao tem
    S&P500 valido. O descarte e contado e impresso — comparar um treino de
    4.748 linhas com outro de 5.557 sem saber invalida a comparacao.
    """
    colunas = list(dict.fromkeys(list(features) + [alvo]))
    bruto = df[colunas + ["janela"]]
    bloco = bruto.dropna()
    descartadas = len(bruto) - len(bloco)
    if descartadas:
        culpadas = [c for c in colunas if bruto[c].isna().any()]
        print(f"  {descartadas:,} linha(s) descartadas por NaN "
              f"({descartadas / len(bruto) * 100:.1f}%) — colunas com buraco: "
              f"{', '.join(culpadas)}")

    X = bloco[colunas].to_numpy("float32")
    y = bloco[alvo].to_numpy("float32")
    Xj, yj = janelar(X, y, L)
    return Xj, yj, bloco["janela"].to_numpy()[L:], bloco.index[L:], colunas, descartadas


def cortar(janela, L):
    """Validacao e o rabo cronologico da janela 0, com purga de L janelas."""
    zero = np.flatnonzero(janela == 0)
    corte = int(len(zero) * (1 - FRACAO_VALIDACAO))
    return zero[:max(1, corte - L)], zero[corte:], np.flatnonzero(janela > 0)


# --------------------------------------------------------------------------- rede

def construir(arq, n_features, lookback, unidades, camadas, dropout, lr):
    entrada = keras.Input(shape=(lookback, n_features))

    if arq == "mlp":
        x = layers.Flatten()(entrada)
        x = layers.Dropout(dropout)(layers.Dense(128, activation="relu")(x))
        x = layers.Dropout(dropout)(layers.Dense(64, activation="relu")(x))
    else:
        x = entrada
        for i in range(camadas):
            ultima = i == camadas - 1
            celula = layers.LSTM(unidades, return_sequences=not ultima)
            x = layers.Bidirectional(celula)(x) if arq == "bilstm" else celula(x)
            if not ultima:
                x = layers.Dropout(dropout)(x)

    x = layers.Dropout(dropout)(layers.Dense(32, activation="relu")(x))
    saida = layers.Dense(1, activation="linear")(x)

    modelo = keras.Model(entrada, saida)
    # clipnorm faz o papel do clip_grad_norm_ do PyTorch.
    modelo.compile(optimizer=keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0),
                   loss="mse")
    return modelo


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
    """`passos_treino` ja vem como |y[t]-y[t-1]| da janela 0."""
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


# --------------------------------------------------------------------------- execucao

def preparar_dispositivo(pedido):
    gpus = tf.config.list_physical_devices("GPU")
    if pedido == "cpu" or not gpus:
        tf.config.set_visible_devices([], "GPU")
        return "cpu", 1.0
    # Sem isso o TF reserva toda a VRAM na primeira alocacao e nao sobra para mais nada.
    for g in gpus:
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except RuntimeError:
            pass
    detalhes = tf.config.experimental.get_device_details(gpus[0])
    return detalhes.get("device_name", gpus[0].name), 0.0


def executar(caminho, args, hiper, cfg):
    inicio_total = time.time()
    alvo, features, natureza = cfg["alvo"], cfg["features"], cfg["natureza"]

    df, meta = carregar(caminho)
    L = hiper["lookback"]
    X, y, janela, indice, colunas, descartadas = preparar(df, meta, alvo, features, L)
    i_tr, i_va, i_av = cortar(janela, L)

    print(f"  {len(colunas)} features | janela {L} | "
          f"treino {len(i_tr)} | validacao {len(i_va)} | avaliacao {len(i_av)} "
          f"em {int(janela.max())} semanas")

    nome_dev, _ = preparar_dispositivo(args.dispositivo)
    lote = hiper["lote"] if nome_dev == "cpu" else min(hiper["lote"], args.lote_gpu)
    print(f"  dispositivo: {nome_dev} | lote {lote}")

    keras.utils.set_random_seed(SEED)

    modelo = construir(args.arquitetura, X.shape[2], L, hiper["unidades"],
                       hiper["camadas"], hiper["dropout"], args.lr)
    n_param = int(modelo.count_params())
    print(f"  {args.arquitetura}: {n_param:,} parametros "
          f"({n_param / max(1, len(i_tr)):.1f} por observacao de treino)")

    parada = keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.paciencia,
                                           restore_best_weights=True, verbose=0)

    class ProgressoEpocas(keras.callbacks.Callback):
        def on_epoch_end(self, epoca, logs=None):
            logs = logs or {}
            concluida = epoca + 1
            val = logs.get("val_loss")
            val_txt = f" | val {val:.6f}" if val is not None else ""
            print(f"    progresso {concluida / args.epocas * 100:5.1f}%"
                  f" | epoca {concluida}/{args.epocas}{val_txt}", flush=True)

    inicio = time.time()
    hist = modelo.fit(X[i_tr], y[i_tr], validation_data=(X[i_va], y[i_va]),
                      batch_size=lote, epochs=args.epocas,
                      callbacks=[parada, ProgressoEpocas()],
                      shuffle=True, verbose=2 if args.verboso else 0)
    segundos = time.time() - inicio

    historico = [{"epoca": i + 1, "treino": float(a), "validacao": float(b)}
                 for i, (a, b) in enumerate(zip(hist.history["loss"],
                                                hist.history["val_loss"]))]
    melhor_val = float(min(hist.history["val_loss"]))
    print(f"    {len(historico)} epocas em {segundos:.1f}s | melhor val {melhor_val:.6f}")

    previsto = modelo.predict(X[i_av], batch_size=lote, verbose=0).ravel()

    par = parametros_escala(meta, alvo)
    real_nat = desfazer(y[i_av].astype("float64"), par)
    prev_nat = desfazer(previsto.astype("float64"), par)
    treino_nat = desfazer(y[i_tr].astype("float64"), par)

    if natureza == "nivel":
        naive = desfazer(y.astype("float64"), par)[i_av - 1]
    else:
        naive = np.zeros_like(real_nat)

    resultado = avaliar(real_nat, prev_nat, naive, np.abs(np.diff(treino_nat)), natureza)

    previsoes = pd.DataFrame(
        {"janela": janela[i_av], "real": real_nat, "previsto": prev_nat, "naive": naive},
        index=indice[i_av])
    previsoes.index.name = "time"

    por_janela = (previsoes.assign(e2=(previsoes.real - previsoes.previsto) ** 2)
                  .groupby("janela")["e2"].mean().pow(0.5).round(10).to_dict())

    pasta_treinos = Path(args.saida) if args.saida else Path(__file__).resolve().parent / "treinos"
    id_treino = proximo_id(pasta_treinos, args.maquina)
    simbolo = simbolo_de(caminho, args.timeframe, args.conjunto)

    relatorio = {
        "gerado_por": Path(__file__).name,
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "origem": str(caminho),
        "framework": f"tensorflow {tf.__version__}",
        "conjunto": args.conjunto, "escala": args.escala,
        "arquitetura": args.arquitetura, "natureza_alvo": natureza,
        "alvo": alvo, "features": colunas, "n_features": len(colunas),
        "hiperparametros": {**hiper, "lote_efetivo": lote, "lr": args.lr,
                            "epocas_max": args.epocas, "paciencia": args.paciencia,
                            "clipnorm": 1.0, "mixed_precision": False},
        "parametros_modelo": n_param,
        "dispositivo": nome_dev,
        "seed": SEED,
        "split": {"treino": len(i_tr), "validacao": len(i_va), "avaliacao": len(i_av),
                  "fracao_validacao": FRACAO_VALIDACAO, "purga": L,
                  "janelas": int(janela.max())},
        "treino": {"epocas_rodadas": len(historico), "melhor_perda_validacao": melhor_val,
                   "segundos": round(segundos, 1), "historico": historico},
        "metricas": resultado,
        "rmse_por_janela": {str(k): v for k, v in por_janela.items()},
    }
    parametros = {
        "id": id_treino, "modelo": NOME_MODELO, "variante": args.arquitetura,
        "diretorio_dados": cfg["diretorio"], "simbolo": simbolo,
        "timeframe": args.timeframe, "conjunto": args.conjunto,
        "escala": args.escala, "alvo": alvo, "features": features,
        "ordem": "", "sazonal": "", "natureza_alvo": natureza,
        "arquitetura": args.arquitetura, "hiperparametros": relatorio["hiperparametros"],
        "parametros_modelo": n_param, "dispositivo": nome_dev, "seed": SEED,
        "split": relatorio["split"], "linhas_descartadas_nan": descartadas,
        "janelas": int(janela.max()), "linhas_treino": len(i_tr),
        "linhas_avaliacao": len(i_av), "origem": str(caminho),
        "versao_metricas": VERSAO_METRICAS,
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
    nome_pasta = f"{id_treino}_{simbolo}_{args.timeframe}_{args.conjunto}_{args.arquitetura}"

    def gravar_modelo(caminho_base):
        destino = Path(str(caminho_base) + ".keras")
        modelo.save(destino)
        return destino

    registrar(pasta_treinos, nome_pasta, parametros, relatorio,
              previsoes=previsoes if cfg["salvar_previsoes"] else None,
              salvar_modelo=gravar_modelo if cfg["salvar_modelo"] else None,
              resumo=resumir(relatorio, nome_pasta))
    return previsoes, relatorio


def resumir(relatorio, nome_pasta):
    m = relatorio["metricas"]
    linhas = [nome_pasta, "=" * len(nome_pasta), ""]
    linhas.append(f"  alvo .......: {relatorio['alvo']}")
    linhas.append(f"  features ...: {relatorio['n_features']}")
    linhas.append(f"  arquitetura : {relatorio['arquitetura']}")
    linhas.append(f"  epocas .....: {relatorio['treino']['epocas_rodadas']}"
                  f" em {relatorio['treino']['segundos']}s")
    linhas.append("")
    linhas.append(f"  RMSE .......: {m['rmse']:.8g}")
    linhas.append(f"  naive ......: {m['rmse_naive']:.8g}")
    linhas.append(f"  razao ......: {m['razao_rmse_naive']:.4f}"
                  f"  ({'bate' if m['razao_rmse_naive'] < 1 else 'NAO bate'} o naive)")
    linhas.append(f"  MASE .......: {m['mase']:.4f}")
    if m["dm_p_valor"] is not None:
        linhas.append(f"  Diebold-Mariano: {m['dm_estatistica']:+.3f} (p={m['dm_p_valor']:.4f})")
    if m["acuracia_direcional"] is not None:
        linhas.append(f"  acuracia direcional: {m['acuracia_direcional']:.4f}")
    return "\n".join(linhas)


def imprimir_resultado(relatorio, nome_pasta):
    m = relatorio["metricas"]
    print(f"\n  RMSE {m['rmse']:.8g} | naive {m['rmse_naive']:.8g} "
          f"| razao {m['razao_rmse_naive']:.4f} | MASE {m['mase']:.4f}")
    if m["dm_p_valor"] is not None:
        melhor = "modelo" if m["razao_rmse_naive"] < 1 else "naive"
        print(f"  Diebold-Mariano: {m['dm_estatistica']:+.3f} (p={m['dm_p_valor']:.4f}) "
              f"— vantagem para o {melhor}")
    if m["acuracia_direcional"] is not None:
        print(f"  acuracia direcional: {m['acuracia_direcional']:.4f}")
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



def migrar_catalogo(arquivo) -> bool:
    """Deixa o catalogo com o cabecalho atual. Devolve se precisa de cabecalho.

    A versao antiga so avisava que o esquema divergia e escrevia por cima,
    desalinhando as colunas sem ninguem notar.
    """
    from pathlib import Path as _P
    arquivo = _P(arquivo)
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

    m = metricas.get("metricas", metricas)
    linha = {
        "id": parametros.get("id", ""), "data": ambiente()["executado_em"],
        "maquina": socket.gethostname(), "modelo": NOME_MODELO,
        "variante": parametros.get("variante", ""),
        "diretorio_dados": parametros.get("diretorio_dados", ""),
        "simbolo": parametros.get("simbolo", ""),
        "timeframe": parametros.get("timeframe", ""),
        "conjunto": parametros.get("conjunto", ""),
        "escala": parametros.get("escala", ""), "alvo": parametros.get("alvo", ""),
        "n_features": len(parametros.get("features", [])),
        "features": ",".join(parametros.get("features", [])),
        "ordem": str(parametros.get("ordem", "")),
        "sazonal": str(parametros.get("sazonal", "")),
        "rmse": m.get("rmse", ""), "mae": m.get("mae", ""), "mase": m.get("mase", ""),
        # O V1 nomeia razao_rmse e dm_pvalor; os scripts neurais usam
        # razao_rmse_naive e dm_p_valor. O catalogo aceita os dois nomes para
        # que a coluna signifique a mesma coisa nos quatro modelos.
        "razao_naive": m.get("razao_rmse_naive", m.get("razao_rmse", "")),
        "dm_p": m.get("dm_p_valor", m.get("dm_pvalor", "")),
        "acuracia_direcional": m.get("acuracia_direcional", ""),
        "janelas": parametros.get("janelas", ""),
        "linhas_treino": parametros.get("linhas_treino", ""),
        "linhas_avaliacao": parametros.get("linhas_avaliacao", ""),
        "segundos": parametros.get("segundos", ""),
        "previsoes_salvas": int(salvou_prev), "modelo_salvo": arquivo_modelo,
        "fingerprint": parametros.get("fingerprint", ""), "pasta": nome_pasta,
        "modo": "separado", "n_series": 1,
        "series": str(parametros.get("simbolo", "")), "agregado": 0,
        "versao_catalogo": VERSAO_CATALOGO,
    }

    arquivo = pasta_treinos / "catalogo.csv"
    cabecalho = migrar_catalogo(arquivo)
    pd.DataFrame([linha], columns=COLUNAS_CATALOGO).to_csv(
        arquivo, sep="\t", index=False, encoding="utf-8", mode="a", header=cabecalho)
    return destino


def localizar(raiz, tf_codigo, conjunto):
    subpasta, sufixo, _, _ = CONJUNTOS[conjunto]
    pasta = Path(raiz) / TF_PASTA[tf_codigo] / subpasta
    if not pasta.exists():
        sys.exit(f"Pasta nao encontrada: {pasta}\nRode o script de tratamento antes.")
    arquivos = sorted(pasta.glob(f"*_{tf_codigo}_{sufixo}.csv"))
    if not arquivos:
        sys.exit(f"Nenhum arquivo *_{tf_codigo}_{sufixo}.csv em {pasta}")
    return arquivos


def simbolo_de(caminho, tf_codigo, conjunto):
    return caminho.stem.replace(f"_{tf_codigo}_{CONJUNTOS[conjunto][1]}", "")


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
        opcoes.append(("todas", "__todas__"))
        escolha = menu("Moeda", opcoes)
        args.moeda = None if escolha == "__todas__" else escolha

    if not args.escala:
        args.escala = menu("Escala", [("zscore", "zscore"), ("minmax", "minmax"),
                                      ("cru", "cru")])
    if not args.arquitetura:
        args.arquitetura = menu("Arquitetura", [
            ("bilstm  — bidirecional", "bilstm"),
            ("lstm    — unidirecional (ablacao)", "lstm"),
            ("mlp     — janela achatada (ablacao)", "mlp")])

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
    p.add_argument("--arquitetura", default=None, choices=("bilstm", "lstm", "mlp"))
    p.add_argument("--alvo", default=None)
    p.add_argument("--features", default=None, help="Lista separada por virgula.")
    p.add_argument("--lookback", type=int, default=None)
    p.add_argument("--epocas", type=int, default=100)
    p.add_argument("--paciencia", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--dispositivo", default="auto", choices=("auto", "cpu", "gpu"))
    p.add_argument("--lote-gpu", type=int, default=64)
    p.add_argument("--verboso", action="store_true")
    p.add_argument("--maquina", default="", help="Prefixo do ID, para nao colidir entre maquinas.")
    p.add_argument("--salvar-previsoes", dest="salvar_previsoes", default=None,
                   action=argparse.BooleanOptionalAction)
    p.add_argument("--salvar-modelo", dest="salvar_modelo", default=None,
                   action=argparse.BooleanOptionalAction)
    p.add_argument("--forcar", action="store_true")
    p.add_argument("--saida", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    raiz_dados = Path(args.raiz) if args.raiz else (
        Path(getattr(cfg, "RAIZ_MOEDAS", ".")).parent if cfg else None)
    if raiz_dados is None or not Path(raiz_dados).exists():
        sys.exit("Informe --raiz apontando para a pasta Dados/.")

    cfg_treino = perguntar(args, raiz_dados)
    arquivos = cfg_treino["arquivos"]

    if args.moeda:
        arquivos = [a for a in arquivos
                    if simbolo_de(a, args.timeframe, args.conjunto) == args.moeda.upper()]
        if not arquivos:
            sys.exit(f"Moeda '{args.moeda}' nao encontrada neste timeframe.")

    hiper = dict(HIPER[args.timeframe])
    if args.lookback:
        hiper["lookback"] = args.lookback

    ok = erro = 0
    for caminho in arquivos:
        simbolo = simbolo_de(caminho, args.timeframe, args.conjunto)
        print(f"\n{simbolo} {args.timeframe} | {args.conjunto} | {args.escala} "
              f"| {args.arquitetura} | alvo {cfg_treino['alvo']}")
        try:
            previsoes, relatorio = executar(caminho, args, hiper, cfg_treino)
            if relatorio is None:
                continue
            imprimir_resultado(relatorio, relatorio.get("pasta", simbolo))
            ok += 1
        except Exception as e:
            print(f"  FALHA - {type(e).__name__}: {e}")
            erro += 1

    destino = Path(args.saida) if args.saida else Path(__file__).resolve().parent / "treinos"
    print(f"\n{ok} treino(s) concluido(s), {erro} falha(s). "
          f"Catalogo: {destino / 'catalogo.csv'}")


if __name__ == "__main__":
    # os._exit em vez de sair normalmente: o runtime Fortran que vem com o
    # scipy deixa threads nao-daemon vivas e o processo fica pendurado depois
    # que main() ja terminou (ou morreu).
    codigo = 0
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
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(codigo)
