# -*- coding: utf-8 -*-
"""
Conjunto tecnico, direto dos CSV de Dados/Moedas. Indice datetime.

Cada coluna de escala sai em tres versoes - crua, MinMax e z-score. Os
escaladores sao ajustados so na janela 0 (treino inicial). Alvo sugerido
C_log_return; M_close entra so como ancora para reconstruir o preco.

Nome da coluna marcado por procedencia: M_ master, C_ calculado, T_ normalizado.

    python 03_dataset_tecnico.py                 pergunta o timeframe
    python 03_dataset_tecnico.py --timeframe H4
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

SAIDA = "_03_tecnico"
CONJUNTO = "tecnico"
EXCLUIR = {s.upper() for s in getattr(cfg, "EXCLUIR_SIMBOLOS", ["SP500"])}
FRACAO_TREINO = getattr(cfg, "FRACAO_TREINO", 0.70)

TF = {"1min": "M1", "5min": "M5", "15min": "M15", "30min": "M30",
      "1h": "H1", "4h": "H4", "1d": "D1"}

JANELAS = {"M1": (1440, 7200), "M5": (288, 1440), "M15": (96, 480),
           "M30": (48, 240), "H1": (24, 120), "H4": (6, 30), "D1": (5, 22)}

MINUTOS = {"M1": 1, "M5": 5, "M15": 15, "M30": 30, "H1": 60, "H4": 240, "D1": 1440}

JANELA_ATR = 14
JANELA_BB = 20

# O S&P500 nao e alvo, entra como indicador de regime. Alinhado pelo ultimo
# fechamento JA ENCERRADO antes da barra do par (ffill + shift de 1): usar a
# barra de mesmo carimbo seria olhar um candle que ainda nao fechou.
SP500 = "SP500"
SP_VALIDADE_DIAS = 3

# Prefixo por procedencia: M veio do master sem conta, C o script calculou e o
# valor segue em unidade interpretavel, T passou por MinMax ou z-score. As de
# controle ficam sem prefixo.
CONTROLE = ("janela", "symbol", "timeframe")
MASTER = ("close",)


def prefixar(nome):
    if nome in CONTROLE:
        return nome
    if nome.endswith(("_minmax", "_zscore")):
        return f"T_{nome}"
    return f"M_{nome}" if nome in MASTER else f"C_{nome}"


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


def bollinger(close, n=JANELA_BB, desvios=2.0):
    media = close.rolling(n).mean()
    desvio = close.rolling(n).std()
    largura = 2 * desvios * desvio
    pct = (close - (media - desvios * desvio)) / largura.replace(0, np.nan)
    return pct, largura / media


def carregar_sp500(pasta, tf, indice, curta, longa):
    """Colunas do S&P500 alinhadas ao indice do par.

    O S&P500 tem buraco de 558 dias e pregao mais curto que o cambio, entao o
    valor e marcado como indisponivel quando passa de SP_VALIDADE_DIAS. Medido
    no EURUSD H4: 85,4% das barras ficam com valor valido.
    """
    arquivo = pasta / f"{SP500}_{pasta.name}.csv"
    if not arquivo.exists():
        return None

    sp = pd.read_csv(arquivo, sep="\t", encoding="utf-8")
    sp["time"] = pd.to_datetime(sp["time"], errors="coerce")
    sp = sp.dropna(subset=["time"]).drop_duplicates("time").sort_values("time")
    sp = sp.set_index("time")

    uniao = indice.union(sp.index)
    fech = sp["close"].reindex(uniao).ffill()
    alta = sp["high"].reindex(uniao).ffill()
    baixa = sp["low"].reindex(uniao).ffill()
    carimbo = pd.Series(sp.index, index=sp.index).reindex(uniao).ffill()

    retorno = np.log(fech).diff()
    bloco = pd.DataFrame({
        "sp_log_return": retorno,
        "sp_amplitude": (alta - baixa) / fech,
        f"sp_vol_realizada_{longa}": retorno.rolling(longa).std(),
        f"sp_dist_sma_{longa}": (fech - fech.rolling(longa).mean()) / fech.rolling(longa).mean(),
    }, index=uniao)

    # shift(1): so a barra anterior do S&P500 esta fechada quando a do par abre.
    bloco = bloco.shift(1).reindex(indice)
    idade = (indice.to_series() - carimbo.reindex(indice))
    valido = idade <= pd.Timedelta(days=SP_VALIDADE_DIAS)

    bloco[~valido] = np.nan
    bloco["sp_disponivel"] = valido.astype("int8").to_numpy()
    return bloco


def sazonalidade(df, treino, amplitude):
    """Perfil medio por posicao no ciclo, estimado SO na janela de treino.

    Estimar na serie inteira traria o futuro para dentro da feature. Estimando
    na janela 0 e projetando pelo relogio, a projecao e legitima: a hora de uma
    barra futura e conhecida de antemao.

    A volatilidade vem da amplitude (alta-minima sobre fechamento), que e dado
    master e estacionario. Medir sazonalidade no nivel do preco nao funciona: a
    tendencia engole o ciclo e a variancia explicada pela hora da 0,000%.
    """
    t = df.index
    saida = pd.DataFrame(index=df.index)

    for nome, chave in (("hora", t.hour), ("diasemana", t.dayofweek)):
        pos = pd.Series(chave, index=df.index)
        perfil = amplitude[treino].groupby(pos[treino]).mean()
        saida[f"sazonal_vol_{nome}"] = pos.map(perfil)

    retorno = np.log(df["close"]).diff()
    perfil_media = retorno[treino].groupby(pd.Series(t.hour, index=df.index)[treino]).mean()
    saida["sazonal_media_hora"] = pd.Series(t.hour, index=df.index).map(perfil_media)
    return saida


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

    Mesmo criterio do 02, para que as duas versoes do dataset possam ser
    comparadas janela a janela.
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


def escalar(coluna, treino, metodo):
    """Ajusta nas linhas de treino, aplica em todas.

    Aqui cada coluna tem o proprio escalador. No 02 as cinco de preco dividem um
    so porque a ordem do candle precisa sobreviver; nestas nao ha restricao de
    ordem entre colunas, e um escalador por coluna deixa cada uma centrada.
    """
    v = coluna[treino].to_numpy(dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return None, None

    if metodo == "minmax":
        a, b = float(v.min()), float(v.max())
        if b == a:
            return None, None
        return (coluna - a) / (b - a), {"metodo": "minmax", "min": a, "max": b}

    mu, sd = float(v.mean()), float(v.std())
    if sd == 0:
        return None, None
    return (coluna - mu) / sd, {"metodo": "zscore", "media": mu, "desvio": sd}


def montar(caminho, tf, simbolo, com_sp500=True, com_sazonal=True):
    bruto = pd.read_csv(caminho, sep="\t", encoding="utf-8")
    faltando = {"time", "open", "high", "low", "close"} - set(bruto.columns)
    if faltando:
        raise ValueError(f"colunas ausentes: {', '.join(sorted(faltando))}")

    bruto, descartadas = limpar(bruto)
    curta, longa = JANELAS[tf]
    t = bruto["time"].dt
    close = bruto["close"]
    retorno = np.log(close).diff()

    sma_curta = close.rolling(curta).mean()
    sma_longa = close.rolling(longa).mean()
    bb_posicao, bb_largura = bollinger(close)

    passo = MINUTOS[tf] * 60
    barras = (bruto["time"].diff().dt.total_seconds() / passo).fillna(1).round()

    angulo_hora = 2 * np.pi * (t.hour + t.minute / 60) / 24
    angulo_dia = 2 * np.pi * t.dayofweek / 7

    df = pd.DataFrame({
        "symbol": simbolo,
        "timeframe": tf,
        "close": close,
        "log_return": retorno,
        "amplitude": (bruto["high"] - bruto["low"]) / close,
        "fracao_semana": (t.dayofweek * 1440 + t.hour * 60 + t.minute) / (7 * 1440),
        "hora_sin": np.sin(angulo_hora),
        "hora_cos": np.cos(angulo_hora),
        "diasemana_sin": np.sin(angulo_dia),
        "diasemana_cos": np.cos(angulo_dia),
        f"dist_sma_{curta}": (close - sma_curta) / sma_curta,
        f"dist_sma_{longa}": (close - sma_longa) / sma_longa,
        f"vol_realizada_{curta}": retorno.rolling(curta).std(),
        f"vol_realizada_{longa}": retorno.rolling(longa).std(),
        f"atr_pct_{JANELA_ATR}": atr_pct(bruto),
        f"bb_pct_{JANELA_BB}": bb_posicao,
        f"bb_largura_{JANELA_BB}": bb_largura,
        "pos_gap": (barras > 1).astype("int8"),
    }).set_index(bruto["time"].rename("time"))

    if com_sp500:
        bloco = carregar_sp500(caminho.parent, tf, df.index, curta, longa)
        if bloco is None:
            print(f"    {SP500} ausente nesta pasta, grupo sp500 nao gerado")
        else:
            df = pd.concat([df, bloco], axis=1)

    # Em D1 existe uma barra por dia e o ciclo intradiario nao e observavel.
    df = df.drop(columns=[c for c in ("hora_sin", "hora_cos") if df[c].nunique() <= 1])

    janela, corte = marcar_janelas(df.index)
    df.insert(0, "janela", janela)
    treino = janela == 0

    if com_sazonal:
        saz = sazonalidade(df, treino.to_numpy(), df["amplitude"])
        # Em D1 a hora e constante e as colunas de hora nao medem nada.
        saz = saz.drop(columns=[c for c in saz.columns if saz[c].nunique() <= 1])
        df = pd.concat([df, saz], axis=1)

    # fracao_semana, seno/cosseno, bb_pct e pos_gap ja nascem limitados e ficam
    # de fora da normalizacao.
    escala = ["close", "log_return", "amplitude",
              f"dist_sma_{curta}", f"dist_sma_{longa}",
              f"vol_realizada_{curta}", f"vol_realizada_{longa}",
              f"atr_pct_{JANELA_ATR}", f"bb_largura_{JANELA_BB}"]
    # C_sp_disponivel e binaria e as sazonais ja saem em unidade de amplitude,
    # mas tem escala propria, entao normalizam junto.
    escala += [c for c in df.columns
               if c.startswith(("sp_", "sazonal_")) and c != "sp_disponivel"]

    escaladores = {}
    for c in escala:
        for metodo in ("minmax", "zscore"):
            valores, par = escalar(df[c], treino, metodo)
            if par is None:
                continue
            escaladores[f"{c}_{metodo}"] = par
            df[f"{c}_{metodo}"] = valores

    base = [c for c in df.columns if not c.endswith(("_minmax", "_zscore"))]
    df = df[base
            + [f"{c}_minmax" for c in escala if f"{c}_minmax" in df.columns]
            + [f"{c}_zscore" for c in escala if f"{c}_zscore" in df.columns]]
    df = df.rename(columns=prefixar)

    info = {"descartadas": descartadas, "corte": corte,
            "janelas": int(janela.max()),
            "escaladores": {prefixar(k): v for k, v in escaladores.items()},
            "normalizadas": [prefixar(c) for c in escala],
            "curta": curta, "longa": longa}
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
            "gerado_por": "03_dataset_tecnico.py",
            "gerado_em": datetime.now().isoformat(timespec="seconds"),
            "origem": str(origem),
            "indice": "time",
            "alvo_sugerido": "C_log_return", "ancora_preco": "M_close",
            "prefixos": {"M": "veio do master sem calculo",
                         "C": "calculado pelo script, unidade interpretavel",
                         "T": "normalizado (MinMax ou z-score)",
                         "sem prefixo": "controle: time, janela, symbol, timeframe"},
            "janelas_indicador": {"curta": info["curta"], "longa": info["longa"],
                                  "atr": JANELA_ATR, "bb": JANELA_BB},
            "split": {"fracao_treino": FRACAO_TREINO,
                      "barras_treino": int(info["corte"]),
                      "fim_do_treino": str(treino.index.max()),
                      "janelas_avaliacao": info["janelas"],
                      "agrupamento": "semana de calendario"},
            "normalizacao": {"ajustado_em": "janela 0",
                             "escopo": "um escalador por coluna",
                             "colunas": info["normalizadas"],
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
    p = argparse.ArgumentParser(
        description="Conjunto tecnico com MinMax e z-score lado a lado.")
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
                df, info = montar(arquivo, tf, simbolo, not args.sem_sp500, not args.sem_sazonal)
                salvar(df, destino, simbolo, tf, arquivo, info)
                ok += 1
            except Exception as e:
                print(f"  {simbolo}: FALHA - {e}")
                erro += 1

    print(f"\n{ok} arquivo(s) gerado(s), {erro} falha(s).")


if __name__ == "__main__":
    main()
