# -*- coding: utf-8 -*-
"""
Coleta um timeframe base e constroi os maiores por reamostragem.

Uma coleta so alimenta todos os timeframes, e um buraco no historico aparece
uma vez em vez de sete. A agregacao e deterministica, entao vira anexo do TCC.

Validado contra os arquivos nativos: OHLC bate em 100% das barras de H1 e H4;
tick_volume bate com erro relativo medio de 0,00%; o spread NAO bate (media das
barras base nao e o spread que a corretora reporta na barra maior) e sai
marcado no JSON. D1 bate em 99,89% - o resto e a barra parcial de domingo.

A saida vai para Moedas_Agregado, separada de Moedas e de Moedas_Lote. Mesma
estrutura interna, entao basta apontar RAIZ_MOEDAS do Tratamento/config.py.

    python 2_TimeFrame_Agregado.py
    python 2_TimeFrame_Agregado.py --base 1min --alvos 5min,15min,30min,1h,4h,1d
    python 2_TimeFrame_Agregado.py --origem arquivo --base 30min --alvos 1h,4h,1d
"""

import os
import sys
import json
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import MetaTrader5 as mt5

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from credenciais import MT5_LOGIN as login, MT5_PASSWORD as passw, MT5_SERVER as server

RAIZ_DADOS = Path(r"C:\Users\Administrator\Desktop\UTF\TCC e IC\Processo\Dados")
RAIZ_SAIDA = RAIZ_DADOS / "Moedas_Agregado"
RAIZ_MOEDAS = RAIZ_DADOS / "Moedas"
RAIZ_LOTE = RAIZ_DADOS / "Moedas_Lote"

PARES = ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "SP500"]

TIMEFRAMES = {
    "1min":  mt5.TIMEFRAME_M1,
    "5min":  mt5.TIMEFRAME_M5,
    "15min": mt5.TIMEFRAME_M15,
    "30min": mt5.TIMEFRAME_M30,
    "1h":    mt5.TIMEFRAME_H1,
    "4h":    mt5.TIMEFRAME_H4,
    "1d":    mt5.TIMEFRAME_D1,
}

# Regra de reamostragem do pandas para cada timeframe de saida.
FREQ = {"5min": "5min", "15min": "15min", "30min": "30min",
        "1h": "1h", "4h": "4h", "1d": "1D"}

MINUTOS = {"1min": 1, "5min": 5, "15min": 15, "30min": 30,
           "1h": 60, "4h": 240, "1d": 1440}

BARRAS_DIA = {"1min": 1440, "5min": 288, "15min": 96, "30min": 48,
              "1h": 24, "4h": 6, "1d": 1}

# Medido no AUDUSD, a unica serie completa do projeto: 1.447 barras D1 em
# 5,574 anos.
DIAS_PREGAO_ANO = 260
LOTE = 50000
ANOS_PADRAO = 6.0
FOLGA = 1.15

AGREGACAO = {"open": "first", "high": "max", "low": "min", "close": "last",
             "tick_volume": "sum", "spread": "mean", "real_volume": "sum"}


def candles_necessarios(tf, anos):
    return int(BARRAS_DIA[tf] * DIAS_PREGAO_ANO * anos * FOLGA)


def conectar():
    if not mt5.initialize(login=login, password=passw, server=server):
        codigo, descricao = mt5.last_error()
        sys.exit(f"Falha ao inicializar o MetaTrader 5 [{codigo}]: {descricao}")
    terminal = mt5.terminal_info()
    maxbars = getattr(terminal, "maxbars", None) if terminal else None
    estado = "online" if terminal and terminal.connected else "OFFLINE"
    teto = f"{maxbars:,}" if isinstance(maxbars, int) else "?"
    print(f"MT5 conectado | {estado} | barras maximas no grafico: {teto}")
    return maxbars


def garantir_simbolo(par):
    info = mt5.symbol_info(par)
    if info is None:
        return False, "nao existe nesta corretora"
    if not info.visible and not mt5.symbol_select(par, True):
        return False, "nao foi possivel adicionar ao Market Watch"
    return True, "ok"


def buscar_em_lotes(par, tf, total):
    """Caminha de tras para frente a partir da barra mais recente.

    Devolve (df, motivo). O motivo importa: "erro_api" quase sempre significa
    que a posicao pedida passou do teto de barras do terminal, e o resultado e
    uma serie truncada que PARECE valida.
    """
    partes, posicao, motivo = [], 0, "teto_pedido"
    print(f"    pedindo {total:,} barras de {tf} em lotes de {LOTE:,}")

    while posicao < total:
        pedido = min(LOTE, total - posicao)
        rates = mt5.copy_rates_from_pos(par, TIMEFRAMES[tf], posicao, pedido)

        if rates is None:
            codigo, descricao = mt5.last_error()
            print(f"      {posicao:,} barras - a API falhou [{codigo}]: {descricao}")
            motivo = "erro_api"
            break
        if len(rates) == 0:
            motivo = "fim_historico"
            break

        partes.append(pd.DataFrame(rates))
        posicao += len(rates)
        print(f"      {posicao:,} barras", end="\r")

        if len(rates) < pedido:
            print(f"      {posicao:,} barras - fim do historico disponivel")
            motivo = "fim_historico"
            break

    if not partes:
        return None, motivo
    df = pd.concat(partes, ignore_index=True).drop_duplicates(subset=["time"])
    df["time"] = pd.to_datetime(df["time"], unit="s")
    return df.sort_values("time").set_index("time"), motivo


def alertar_teto(maxbars, base_tf, pedido):
    """O teto de barras do terminal corta qualquer metodo de coleta."""
    if not isinstance(maxbars, int) or maxbars <= 0 or maxbars >= pedido:
        return
    dias = maxbars / BARRAS_DIA[base_tf]
    print(f"\n  ATENCAO: o terminal esta limitado a {maxbars:,} barras por grafico.")
    print(f"  Em {base_tf} isso e ~{dias:.0f} dias de pregao, e voce pediu {pedido:,} barras.")
    print("  A coleta vai parar nesse teto, qualquer que seja o metodo.")
    print("  Corrija em: Ferramentas > Opcoes > Graficos > Max. barras no grafico")
    print("  (escolha Ilimitado, feche e reabra o terminal)\n")


def ler_arquivo(par, tf):
    """Reaproveita uma coleta anterior em vez de baixar de novo."""
    for raiz in (RAIZ_LOTE, RAIZ_MOEDAS):
        caminho = raiz / tf / f"{par}_{tf}.csv"
        if caminho.exists():
            df = pd.read_csv(caminho, sep="\t", parse_dates=["time"])
            print(f"    lido de {raiz.name}/{tf}: {len(df):,} barras")
            return df.sort_values("time").set_index("time"), str(caminho)
    return None, None


def agregar(base, alvo):
    """Reamostra ancorado na meia-noite do servidor, que e onde a corretora
    comeca a grade de barras. As barras vazias de fim de semana caem fora."""
    colunas = {c: r for c, r in AGREGACAO.items() if c in base.columns}
    saida = (base.resample(FREQ[alvo], origin="start_day", label="left", closed="left")
             .agg(colunas).dropna(subset=["open"]))
    inteiras = [c for c in ("tick_volume", "spread", "real_volume") if c in saida.columns]
    saida[inteiras] = saida[inteiras].round().astype("int64")
    return saida


def conferir(par, alvo, agregado):
    """Confronta com a barra nativa, quando ela existe em algum lugar."""
    for raiz in (RAIZ_MOEDAS, RAIZ_LOTE):
        caminho = raiz / alvo / f"{par}_{alvo}.csv"
        if not caminho.exists():
            continue
        nativo = pd.read_csv(caminho, sep="\t", parse_dates=["time"]).set_index("time")
        comum = agregado.index.intersection(nativo.index)
        if len(comum) == 0:
            continue

        relatorio = {"referencia": str(caminho), "barras_nativas": len(nativo),
                     "barras_agregadas": len(agregado), "instantes_em_comum": len(comum),
                     "so_no_agregado": int(len(agregado.index.difference(nativo.index))),
                     "so_no_nativo": int(len(nativo.index.difference(agregado.index)))}
        for c in ("open", "high", "low", "close"):
            if c not in nativo.columns:
                continue
            d = (agregado.loc[comum, c] - nativo.loc[comum, c]).abs()
            relatorio[c] = {"erro_max": float(d.max()),
                            "fracao_identica": float((d < 1e-9).mean())}
        for c in ("tick_volume", "spread"):
            if c not in nativo.columns:
                continue
            d = (agregado.loc[comum, c] - nativo.loc[comum, c]).abs()
            ref = nativo.loc[comum, c].replace(0, np.nan)
            relatorio[c] = {"erro_max": float(d.max()),
                            "erro_relativo_medio": float((d / ref).mean())}
        return relatorio
    return None


def salvar(df, par, alvo, base_tf, origem, conferencia):
    destino = RAIZ_SAIDA / alvo
    destino.mkdir(parents=True, exist_ok=True)
    nome = f"{par}_{alvo}"
    df.reset_index().to_csv(destino / f"{nome}.csv", sep="\t", index=False,
                            encoding="utf-8")

    buraco = df.index.to_series().diff().max()
    meta = {
        "simbolo": par, "timeframe": alvo,
        "coletado_por": "2_TimeFrame_Agregado.py",
        "metodo": f"reamostragem de {base_tf}",
        "coletado_em": datetime.now().isoformat(timespec="seconds"),
        "servidor": server, "origem_base": origem,
        "regra_agregacao": {c: r for c, r in AGREGACAO.items() if c in df.columns},
        "ancora": "start_day (meia-noite do servidor)",
        "barras": len(df),
        "periodo": {"inicio": str(df.index.min()), "fim": str(df.index.max())},
        "maior_buraco_dias": int(buraco.days),
        "aviso_spread": ("media das barras base; nao e o spread que a corretora "
                         "reporta na barra agregada - nao use como feature"),
        "conferencia_contra_nativo": conferencia,
    }
    with open(destino / f"{nome}.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def menu(titulo, opcoes, multiplo=False):
    """Aceita indice OU o proprio nome da opcao.

    So indice e armadilha: num menu onde "4h" e a quinta linha, digitar "5min"
    nao funciona e digitar "5" seleciona 4h em silencio.
    """
    validos = {valor for _, valor in opcoes}
    print(f"\n [{titulo}]")
    for i, (rotulo, _) in enumerate(opcoes, 1):
        print(f"       {i}) {rotulo}")
    exemplo = [v for _, v in opcoes][:3]
    if multiplo:
        print(f"\n     aceita indice ou nome, varios separados por virgula")
        print(f"     ex.: 1,2,3   ou   {','.join(exemplo)}")
    else:
        print(f"\n     aceita indice ou nome")

    while True:
        r = input("     > ").strip()
        partes = [x.strip() for x in r.split(",")] if multiplo else [r]
        escolhidos, erro = [], None
        for parte in partes:
            if parte in validos:
                escolhidos.append(parte)
            elif parte.isdigit() and 1 <= int(parte) <= len(opcoes):
                escolhidos.append(opcoes[int(parte) - 1][1])
            else:
                erro = parte
                break
        if erro is not None or not escolhidos:
            print(f"     nao reconheci {erro!r}. Use o indice ou o nome exato.")
            continue
        escolhidos = list(dict.fromkeys(escolhidos))
        print(f"     selecionado: {', '.join(escolhidos)}")
        return escolhidos if multiplo else escolhidos[0]


def parse_args():
    p = argparse.ArgumentParser(
        description="Coleta um timeframe base e agrega para os maiores.")
    p.add_argument("--base", default=None, choices=sorted(TIMEFRAMES),
                   help="Timeframe coletado (padrao 1min).")
    p.add_argument("--alvos", default=None,
                   help="Timeframes a construir, separados por virgula.")
    p.add_argument("--pares", default=None, help=f"Padrao: {','.join(PARES)}")
    p.add_argument("--origem", default=None, choices=("mt5", "arquivo"),
                   help="'mt5' coleta do terminal; 'arquivo' reaproveita uma coleta anterior.")
    p.add_argument("--anos", type=float, default=ANOS_PADRAO)
    p.add_argument("--forcar", action="store_true",
                   help="Grava mesmo quando a coleta parou truncada por erro da API.")
    p.add_argument("--saida", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    global RAIZ_SAIDA
    if args.saida:
        RAIZ_SAIDA = Path(args.saida)

    interativo = not (args.base and args.alvos and args.origem)
    if interativo:
        print("\n" + "=" * 60 + "\n  Coleta de base + agregacao\n" + "=" * 60)

    base_tf = args.base or menu("Timeframe base (o que sera coletado)", [
        (f"{tf:<6} ~{candles_necessarios(tf, args.anos):>9,} barras para {args.anos:g} anos", tf)
        for tf in TIMEFRAMES if tf != "1d"])

    maiores = [t for t in FREQ if MINUTOS[t] > MINUTOS[base_tf]]
    if not maiores:
        sys.exit(f"Nao ha timeframe maior que {base_tf} para construir.")

    if args.alvos:
        alvos = [t.strip() for t in args.alvos.split(",")]
        invalidos = [t for t in alvos if t not in maiores]
        if invalidos:
            sys.exit(f"Alvo invalido para base {base_tf}: {', '.join(invalidos)}. "
                     f"Validos: {', '.join(maiores)}")
    else:
        alvos = menu("Timeframes a construir", [(t, t) for t in maiores], multiplo=True)

    origem = args.origem or menu("Origem da base", [
        ("coletar do MT5 agora", "mt5"),
        ("reaproveitar coleta existente (Moedas_Lote, depois Moedas)", "arquivo")])

    pares = [p.strip().upper() for p in args.pares.split(",")] if args.pares else list(PARES)

    print(f"\nsaida .....: {RAIZ_SAIDA}")
    print(f"base ......: {base_tf} ({origem})")
    print(f"alvos .....: {', '.join(alvos)}")
    print(f"pares .....: {', '.join(pares)}\n")

    maxbars = None
    if origem == "mt5":
        maxbars = conectar()
        alertar_teto(maxbars, base_tf, candles_necessarios(base_tf, args.anos))

    salvos = falhas = 0
    resumo = []
    try:
        for par in pares:
            print(f"\n{par}")
            pedido = candles_necessarios(base_tf, args.anos)
            parada = "arquivo"
            if origem == "mt5":
                ok, motivo = garantir_simbolo(par)
                if not ok:
                    print(f"  ignorado - {motivo}")
                    falhas += len(alvos)
                    continue
                base, parada = buscar_em_lotes(par, base_tf, pedido)
                caminho_origem = f"mt5:{server}"
            else:
                base, caminho_origem = ler_arquivo(par, base_tf)

            if base is None or base.empty:
                print(f"  sem base em {base_tf}")
                falhas += len(alvos)
                continue

            cobertura = len(base) / pedido
            print(f"  base: {len(base):,} barras | {base.index.min().date()} -> "
                  f"{base.index.max().date()} | {cobertura * 100:.1f}% do pedido")

            # Serie truncada por erro da API gera arquivo que parece valido e nao
            # e. Melhor nao gravar do que deixar lixo na pasta de dados.
            if parada == "erro_api" and cobertura < 0.5 and not args.forcar:
                print(f"  NAO GRAVADO: a coleta parou em {cobertura * 100:.1f}% do pedido "
                      "por falha da API.")
                print("  Quase sempre e o teto de barras do terminal. Corrija e rode de "
                      "novo, ou use --forcar para gravar assim mesmo.")
                falhas += len(alvos)
                continue

            for alvo in alvos:
                try:
                    agregado = agregar(base, alvo)
                    conferencia = conferir(par, alvo, agregado)
                    salvar(agregado, par, alvo, base_tf, caminho_origem, conferencia)
                    salvos += 1

                    linha = f"    {alvo:<6} {len(agregado):>8,} barras"
                    if conferencia and "close" in conferencia:
                        comum = conferencia["instantes_em_comum"]
                        linha += (f" | nativo {conferencia['barras_nativas']:,}"
                                  f" | {comum:,} em comum"
                                  f" | close igual em {conferencia['close']['fracao_identica'] * 100:.2f}%"
                                  f" dos comuns")
                        resumo.append((par, alvo, conferencia))
                    print(linha)
                except Exception as e:
                    print(f"    {alvo}: falha - {type(e).__name__}: {e}")
                    falhas += 1
    finally:
        if origem == "mt5":
            mt5.shutdown()

    print(f"\n{'=' * 60}")
    print(f"{salvos} arquivo(s) gerado(s), {falhas} falha(s). Saida: {RAIZ_SAIDA}")

    if resumo:
        print(f"\n{'par':<9}{'tf':<7}{'nativo':>9}{'agregado':>10}{'comuns':>9}"
              f"{'OHLC igual':>12}{'spread erro':>13}")
        print("-" * 69)
        for par, tf, c in resumo:
            ohlc = min(c[x]["fracao_identica"] for x in ("open", "high", "low", "close")
                       if x in c)
            spread = c.get("spread", {}).get("erro_relativo_medio", float("nan"))
            print(f"{par:<9}{tf:<7}{c['barras_nativas']:>9,}{c['barras_agregadas']:>10,}"
                  f"{c['instantes_em_comum']:>9,}{ohlc * 100:>11.2f}%{spread * 100:>12.2f}%")
        print("\nO spread agregado nao reproduz o nativo. Esta marcado no JSON "
              "e nao deve virar feature.")


if __name__ == "__main__":
    main()
