# -*- coding: utf-8 -*-
"""
Conjunto base, direto dos CSV de Dados/Moedas. Indice datetime.

Entrega cada coluna de escala em tres versoes - crua, MinMax e z-score - para
comparacao. Os escaladores sao ajustados so na janela 0 (treino inicial).

Nome da coluna marcado por procedencia: M_ master, C_ calculado, T_ normalizado.

    python 02_dataset_base.py                 pergunta o timeframe
    python 02_dataset_base.py --timeframe H4
"""

import sys
import json
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import config as cfg
except ImportError:
    cfg = None

SAIDA = "_02_base"
CONJUNTO = "base"
EXCLUIR = {s.upper() for s in getattr(cfg, "EXCLUIR_SIMBOLOS", ["SP500"])}
FRACAO_TREINO = getattr(cfg, "FRACAO_TREINO", 0.70)

TF = {"1min": "M1", "5min": "M5", "15min": "M15", "30min": "M30",
      "1h": "H1", "4h": "H4", "1d": "D1"}

# (curta, longa) em barras: um dia e uma semana de pregao. Em D1 sobe um degrau.
JANELAS = {"M1": (1440, 7200), "M5": (288, 1440), "M15": (96, 480),
           "M30": (48, 240), "H1": (24, 120), "H4": (6, 30), "D1": (5, 22)}

JANELA_ATR = 14
JANELA_BB = 20

# O S&P500 nao e alvo, entra como indicador de regime. Alinhado pelo ultimo
# fechamento JA ENCERRADO antes da barra do par (ffill + shift de 1).
SP500 = "SP500"
SP_VALIDADE_DIAS = 3

# As cinco de preco dividem um escalador unico: com escaladores independentes a
# alta pode acabar abaixo da minima e a estrutura do candle se desfaz.
COLS_PRECO = ["alta", "minima", "fechamento", "mm_curta", "mm_longa"]
COLS_VOL = ["volatilidade"]

# Prefixo por procedencia: M veio do master sem conta, C o script calculou e o
# valor segue em unidade interpretavel, T passou por MinMax ou z-score. As de
# controle ficam sem prefixo.
CONTROLE = ("janela",)
MASTER = ("alta", "minima", "fechamento", "sp_fechamento")


def prefixar(nome):
    if nome in CONTROLE:
        return nome
    if nome.endswith(("_minmax", "_zscore")):
        return f"T_{nome}"
    return f"M_{nome}" if nome in MASTER else f"C_{nome}"


def carregar_sp500(pasta, indice):
    """Fechamento e volatilidade do S&P500 alinhados ao indice do par.

    O S&P500 tem buraco de 558 dias e pregao mais curto que o cambio: passando
    de SP_VALIDADE_DIAS sem fechamento novo, o valor e marcado indisponivel.
    """
    arquivo = pasta / f"{SP500}_{pasta.name}.csv"
    if not arquivo.exists():
        return None

    sp = pd.read_csv(arquivo, sep="\t", encoding="utf-8")
    sp["time"] = pd.to_datetime(sp["time"], errors="coerce")
    sp = sp.dropna(subset=["time"]).drop_duplicates("time").sort_values("time").set_index("time")

    uniao = indice.union(sp.index)
    reind = sp.reindex(uniao).ffill()
    carimbo = pd.Series(sp.index, index=sp.index).reindex(uniao).ffill()

    bloco = pd.DataFrame({
        "sp_fechamento": reind["close"],
        "sp_volatilidade": atr_pct(reind),
    }, index=uniao)

    # shift(1): so a barra anterior do S&P500 esta fechada quando a do par abre.
    bloco = bloco.shift(1).reindex(indice)
    valido = (indice.to_series() - carimbo.reindex(indice)) <= pd.Timedelta(days=SP_VALIDADE_DIAS)
    bloco[~valido] = np.nan
    bloco["sp_disponivel"] = valido.astype("int8").to_numpy()
    return bloco


def sazonalidade(df, treino, amplitude):
    """Perfil medio por posicao no ciclo, estimado SO na janela de treino.

    A volatilidade vem da amplitude (alta-minima sobre fechamento), que e dado
    master e estacionario. No nivel do preco a tendencia engole o ciclo: a
    variancia explicada pela hora da 0,000%.
    """
    t = df.index
    saida = pd.DataFrame(index=df.index)
    for nome, chave in (("hora", t.hour), ("diasemana", t.dayofweek)):
        pos = pd.Series(chave, index=df.index)
        saida[f"sazonal_vol_{nome}"] = pos.map(amplitude[treino].groupby(pos[treino]).mean())

    retorno = np.log(df["fechamento"]).diff()
    horas = pd.Series(t.hour, index=df.index)
    saida["sazonal_media_hora"] = horas.map(retorno[treino].groupby(horas[treino]).mean())
    return saida


def codigo_tf(nome):
    chave = nome.strip().lower()
    return TF.get(chave) or (chave.upper() if chave.upper() in JANELAS else None)


def simbolo_do_arquivo(caminho):
    partes = caminho.stem.upper().split("_")
    while len(partes) > 1 and partes[-1].lower() in TF:
        partes.pop()
    return "_".join(partes)


def atr_pct(df, n=JANELA_ATR):
    anterior = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"],
                    (df["high"] - anterior).abs(),
                    (df["low"] - anterior).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean() / df["close"]


def bb_pct(close, n=JANELA_BB, desvios=2.0):
    media = close.rolling(n).mean()
    desvio = close.rolling(n).std()
    largura = 2 * desvios * desvio
    return (close - (media - desvios * desvio)) / largura.replace(0, np.nan)


def limpar(df):
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df = df.dropna(subset=["time"]).drop_duplicates("time")
    df = df.sort_values("time").reset_index(drop=True)

    ruim = ((df[["open", "high", "low", "close"]] <= 0).any(axis=1)
            | (df["high"] < df[["open", "close", "low"]].max(axis=1))
            | (df["low"] > df[["open", "close", "high"]].min(axis=1)))
    return df[~ruim].reset_index(drop=True), int(ruim.sum())


def marcar_janelas(indice):
    """0 no treino inicial, 1..N em cada semana de avaliacao.

    O corte e empurrado ate a virada de semana para a janela 1 comecar inteira.
    O agrupamento e por semana de calendario, nao por contagem de barras, para
    nao escorregar onde a serie tem buracos.
    """
    semanas = indice.to_period("W")
    corte = int(len(indice) * FRACAO_TREINO)
    while corte < len(indice) - 1 and semanas[corte] == semanas[corte - 1]:
        corte += 1

    mapa = {s: i + 1 for i, s in enumerate(semanas[corte:].unique())}
    janela = pd.Series(0, index=indice, dtype="int32")
    janela.iloc[corte:] = np.array([mapa[s] for s in semanas[corte:]],
                                   dtype="int32")
    return janela, corte


def escalar(df, colunas, treino, metodo):
    """Ajusta nas linhas de treino, aplica em todas. Escalador unico por grupo."""
    v = df.loc[treino, colunas].to_numpy(dtype=float).ravel()
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return None, None

    if metodo == "minmax":
        a, b = float(v.min()), float(v.max())
        amplitude = b - a
        if amplitude == 0:
            return None, None
        return (df[colunas] - a) / amplitude, {"metodo": "minmax", "min": a, "max": b}

    mu, sd = float(v.mean()), float(v.std())
    if sd == 0:
        return None, None
    return (df[colunas] - mu) / sd, {"metodo": "zscore", "media": mu, "desvio": sd}


def montar(caminho, tf, com_sp500=True, com_sazonal=True):
    bruto = pd.read_csv(caminho, sep="\t", encoding="utf-8")
    faltando = {"time", "open", "high", "low", "close"} - set(bruto.columns)
    if faltando:
        raise ValueError(f"colunas ausentes: {', '.join(sorted(faltando))}")

    bruto, descartadas = limpar(bruto)
    curta, longa = JANELAS[tf]
    t = bruto["time"].dt
    angulo = 2 * np.pi * (t.hour + t.minute / 60) / 24

    df = pd.DataFrame({
        "data_trat": (t.dayofweek * 1440 + t.hour * 60 + t.minute) / (7 * 1440),
        "hora_sin": np.sin(angulo),
        "hora_cos": np.cos(angulo),
        "alta": bruto["high"],
        "minima": bruto["low"],
        "fechamento": bruto["close"],
        "mm_curta": bruto["close"].rolling(curta).mean(),
        "mm_longa": bruto["close"].rolling(longa).mean(),
        "volatilidade": atr_pct(bruto),
        "posicao_banda": bb_pct(bruto["close"]),
    }).set_index(bruto["time"].rename("time"))

    if com_sp500:
        bloco = carregar_sp500(caminho.parent, df.index)
        if bloco is None:
            print(f"    {SP500} ausente nesta pasta, grupo sp500 nao gerado")
        else:
            df = pd.concat([df, bloco], axis=1)

    # Em D1 a hora e sempre a mesma.
    df = df.drop(columns=[c for c in ("hora_sin", "hora_cos") if df[c].nunique() <= 1])

    janela, corte = marcar_janelas(df.index)
    df.insert(0, "janela", janela)
    treino = janela == 0

    if com_sazonal:
        amplitude = (df["alta"] - df["minima"]) / df["fechamento"]
        saz = sazonalidade(df, treino.to_numpy(), amplitude)
        # Em D1 a hora e constante e as colunas de hora nao medem nada.
        saz = saz.drop(columns=[c for c in saz.columns if saz[c].nunique() <= 1])
        df = pd.concat([df, saz], axis=1)

    # Cada grupo novo tem escalador proprio: nao ha restricao de ordem ligando
    # o S&P500 ou a sazonalidade ao candle do par.
    extras = [c for c in df.columns
              if c.startswith(("sp_", "sazonal_")) and c != "sp_disponivel"]
    grupos_escala = [("preco", COLS_PRECO), ("volatilidade", COLS_VOL)]
    grupos_escala += [(c, [c]) for c in extras]

    escaladores = {}
    for grupo, colunas in grupos_escala:
        for metodo in ("minmax", "zscore"):
            valores, par = escalar(df, colunas, treino, metodo)
            if par is None:
                continue
            escaladores[f"{grupo}_{metodo}"] = par
            for c in colunas:
                df[f"{c}_{metodo}"] = valores[c]

    # Agrupa: cruas, depois todas as MinMax, depois todas as z-score.
    escala = COLS_PRECO + COLS_VOL + extras
    base = [c for c in df.columns if not c.endswith(("_minmax", "_zscore"))]
    df = df[base
            + [f"{c}_minmax" for c in escala if f"{c}_minmax" in df.columns]
            + [f"{c}_zscore" for c in escala if f"{c}_zscore" in df.columns]]
    df = df.rename(columns=prefixar)

    grupos = {nome: [prefixar(c) for c in cols] for nome, cols in grupos_escala}
    info = {"descartadas": descartadas, "corte": corte,
            "janelas": int(janela.max()), "escaladores": escaladores,
            "grupos": grupos, "curta": curta, "longa": longa}
    return df, info


def estatisticas(df):
    d = df.select_dtypes("number").describe().T
    return {str(c): {"media": float(l["mean"]), "desvio": float(l["std"]),
                     "min": float(l["min"]), "q25": float(l["25%"]),
                     "mediana": float(l["50%"]), "q75": float(l["75%"]),
                     "max": float(l["max"])} for c, l in d.iterrows()}


def salvar(df, destino, simbolo, tf, origem, info):
    destino.mkdir(parents=True, exist_ok=True)
    base = f"{simbolo}_{tf}_{CONJUNTO}"
    df.to_csv(destino / f"{base}.csv", sep="\t", index=True,
              encoding="utf-8", float_format="%.10g")

    treino = df[df["janela"] == 0]
    meta = {"simbolo": simbolo, "timeframe": tf, "conjunto": CONJUNTO,
            "gerado_por": "02_dataset_base.py",
            "gerado_em": datetime.now().isoformat(timespec="seconds"),
            "origem": str(origem),
            "indice": "time",
            "janelas_indicador": {"curta": info["curta"], "longa": info["longa"],
                                  "atr": JANELA_ATR, "bb": JANELA_BB},
            "split": {"fracao_treino": FRACAO_TREINO,
                      "barras_treino": int(info["corte"]),
                      "fim_do_treino": str(treino.index.max()),
                      "janelas_avaliacao": info["janelas"],
                      "agrupamento": "semana de calendario"},
            "prefixos": {"M": "veio do master sem calculo",
                         "C": "calculado pelo script, unidade interpretavel",
                         "T": "normalizado (MinMax ou z-score)",
                         "sem prefixo": "controle: time, janela"},
            "normalizacao": {"ajustado_em": "janela 0",
                             "grupos": info["grupos"],
                             "escaladores": info["escaladores"]},
            "grupos_presentes": sorted({
                "sp500" if "_sp_" in c else ("sazonal" if "_sazonal_" in c else "base")
                for c in df.columns}),
            "colunas": list(df.columns),
            "linhas": len(df), "linhas_sem_nan": len(df.dropna()),
            "candles_descartados": info["descartadas"],
            "estatisticas": estatisticas(df)}
    with open(destino / f"{base}.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"  {base}.csv  {len(df)} linhas x {df.shape[1]} colunas | "
          f"treino {info['corte']} barras + {info['janelas']} janelas")


def mapear(raiz):
    if not raiz.exists():
        sys.exit(f"Raiz nao encontrada: {raiz}")

    achados = {}
    for pasta in sorted(d for d in raiz.iterdir() if d.is_dir()):
        tf = codigo_tf(pasta.name)
        if not tf:
            continue
        arquivos = [a for a in sorted(pasta.glob("*.csv"))
                    if simbolo_do_arquivo(a) not in EXCLUIR]
        if arquivos:
            achados[tf] = (pasta, arquivos)
    return achados


def escolher(achados, pedido):
    ordem = sorted(achados)

    if pedido:
        alvo = pedido.strip().lower()
        if alvo in ("todos", "todas"):
            return ordem
        tf = codigo_tf(alvo)
        if tf in achados:
            return [tf]
        sys.exit(f"Timeframe '{pedido}' nao encontrado. Disponiveis: {', '.join(ordem)}")

    print("\nTimeframes disponiveis:\n")
    for i, tf in enumerate(ordem, 1):
        pasta, arquivos = achados[tf]
        nomes = ", ".join(simbolo_do_arquivo(a) for a in arquivos)
        print(f"  [{i}]  {pasta.name:<8} ({tf})  {len(arquivos)} moeda(s): {nomes}")
    print(f"  [{len(ordem) + 1}]  todos\n")

    while True:
        r = input("Escolha: ").strip()
        if r.lower() in ("todos", "todas"):
            return ordem
        if r.isdigit():
            n = int(r)
            if n == len(ordem) + 1:
                return ordem
            if 1 <= n <= len(ordem):
                return [ordem[n - 1]]
        tf = codigo_tf(r)
        if tf in achados:
            return [tf]
        print("  Opcao invalida.")


def main():
    p = argparse.ArgumentParser(description="Conjunto base com MinMax e z-score lado a lado.")
    p.add_argument("--raiz", default=None)
    p.add_argument("--timeframe", default=None, help='"H4", "4h" ou "todos"')
    p.add_argument("--sem-sp500", dest="sem_sp500", action="store_true",
                   help="Nao gera o grupo sp500 (indicador de regime).")
    p.add_argument("--sem-sazonal", dest="sem_sazonal", action="store_true",
                   help="Nao gera o grupo sazonal (perfil por hora e dia da semana).")
    args = p.parse_args()

    raiz = Path(args.raiz) if args.raiz else getattr(cfg, "RAIZ_MOEDAS", None)
    if raiz is None:
        sys.exit("Informe --raiz ou defina RAIZ_MOEDAS em config.py.")

    achados = mapear(Path(raiz))
    if not achados:
        sys.exit(f"Nenhuma pasta de timeframe em {raiz}")

    ok = erro = 0
    for tf in escolher(achados, args.timeframe):
        pasta, arquivos = achados[tf]
        destino = pasta / SAIDA
        print(f"\n{pasta.name} ({tf}) -> {destino}")

        for arquivo in arquivos:
            simbolo = simbolo_do_arquivo(arquivo)
            try:
                df, info = montar(arquivo, tf, not args.sem_sp500, not args.sem_sazonal)
                salvar(df, destino, simbolo, tf, arquivo, info)
                ok += 1
            except Exception as e:
                print(f"  {simbolo}: FALHA - {e}")
                erro += 1

    print(f"\n{ok} arquivo(s) gerado(s), {erro} falha(s).")


if __name__ == "__main__":
    main()
