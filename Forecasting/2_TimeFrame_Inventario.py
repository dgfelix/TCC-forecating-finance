# -*- coding: utf-8 -*-
"""
Inventario do historico que a corretora tem, por par e timeframe.

Responde a pergunta que hoje fica no ar: quando um par comeca so em 2024 ou tem
um buraco de 733 dias, isso e limite da corretora ou foi download incompleto?
Sem essa resposta nao da para escrever no TCC se o dado nao existe ou se nao
foi buscado direito.

Nao baixa a serie. Para cada par e timeframe pede UMA barra em posicoes cada vez
mais fundas - dobrando ate falhar, depois bissectando - e descobre em ~40
chamadas quantas barras existem. Depois le a barra mais antiga para saber a data
de inicio real, e compara com o que ja esta em Moedas.

Saida: Dados/Inventario/inventario_{servidor}_{AAAAMMDD}.csv + .json

    python 2_TimeFrame_Inventario.py
    python 2_TimeFrame_Inventario.py --timeframes 30min,1h,4h,1d
"""

import os
import sys
import json
import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd
import MetaTrader5 as mt5

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from credenciais import MT5_LOGIN as login, MT5_PASSWORD as passw, MT5_SERVER as server

RAIZ_DADOS = Path(r"C:\Users\Administrator\Desktop\UTF\TCC e IC\Processo\Dados")
RAIZ_SAIDA = RAIZ_DADOS / "Inventario"
RAIZ_MOEDAS = RAIZ_DADOS / "Moedas"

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

BARRAS_DIA = {"1min": 1440, "5min": 288, "15min": 96, "30min": 48,
              "1h": 24, "4h": 6, "1d": 1}

DIAS_PREGAO_ANO = 260
ANOS_TETO = 12.0

# Acima deste excedente sobre o que ja esta em Moedas, a diferenca nao e ruido
# de uma barra a mais no fim: e historico que o download por data nao trouxe.
MARGEM_VEREDITO = 0.02


def teto_busca(tf, anos=ANOS_TETO):
    return int(BARRAS_DIA[tf] * DIAS_PREGAO_ANO * anos)


def conectar():
    if not mt5.initialize(login=login, password=passw, server=server):
        codigo, descricao = mt5.last_error()
        sys.exit(f"Falha ao inicializar o MetaTrader 5 [{codigo}]: {descricao}")
    terminal = mt5.terminal_info()
    conta = mt5.account_info()
    maxbars = getattr(terminal, "maxbars", None) if terminal else None
    print(f"MT5 conectado | conta {conta.login if conta else '?'} @ {server}")
    print(f"  barras maximas no grafico: {maxbars if maxbars is not None else '?'}")
    if isinstance(maxbars, int) and maxbars < 1_000_000:
        print("  ATENCAO: esse teto limita TODO metodo de coleta. Para M1 e M5, "
              "aumente em Ferramentas > Opcoes > Graficos antes de coletar.")
    return maxbars


def garantir_simbolo(par):
    info = mt5.symbol_info(par)
    if info is None:
        return None, "nao existe nesta corretora"
    if not info.visible and not mt5.symbol_select(par, True):
        return info, "nao foi possivel adicionar ao Market Watch"
    return info, "ok"


def existe_barra(par, timeframe, posicao):
    """Uma barra na posicao pedida, contando de tras para frente a partir da atual."""
    rates = mt5.copy_rates_from_pos(par, timeframe, posicao, 1)
    return rates is not None and len(rates) > 0


def contar_barras(sonda, teto):
    """Dobra ate falhar, depois bissecta. Devolve (quantidade, chamadas).

    A quantidade e a primeira posicao INEXISTENTE, que e o total de barras,
    porque a posicao 0 e a barra mais recente.
    """
    chamadas = 1
    if not sonda(0):
        return 0, chamadas

    baixo, alto = 0, 1
    while alto < teto:
        chamadas += 1
        if not sonda(alto):
            break
        baixo = alto
        alto *= 2
    else:
        # A duplicacao passou do teto sem falhar: o historico pode caber abaixo
        # dele mesmo assim, entao ainda e preciso bissectar entre baixo e teto.
        chamadas += 1
        if sonda(teto - 1):
            return teto, chamadas
        alto = teto

    alto = min(alto, teto)
    while alto - baixo > 1:
        meio = (baixo + alto) // 2
        chamadas += 1
        if sonda(meio):
            baixo = meio
        else:
            alto = meio
    return baixo + 1, chamadas


def data_da_barra(par, timeframe, posicao):
    rates = mt5.copy_rates_from_pos(par, timeframe, posicao, 1)
    if rates is None or len(rates) == 0:
        return None
    return pd.to_datetime(rates[0]["time"], unit="s")


def ler_master(par, tf):
    caminho = RAIZ_MOEDAS / tf / f"{par}_{tf}.csv"
    if not caminho.exists():
        return None
    d = pd.read_csv(caminho, sep="\t", usecols=["time"], parse_dates=["time"])
    return {"barras": len(d), "inicio": d["time"].min(), "fim": d["time"].max(),
            "maior_buraco_dias": int(d["time"].diff().max().days)}


def diagnosticar(disponivel, master):
    if disponivel == 0:
        return "sem dado", "a corretora nao devolveu nenhuma barra"
    if master is None:
        return "sem referencia", "nao ha arquivo correspondente em Moedas"
    ganho = disponivel - master["barras"]
    if ganho > master["barras"] * MARGEM_VEREDITO:
        return "download incompleto", (
            f"a corretora tem {ganho:,} barras a mais do que foi coletado - "
            "recoletar por posicao recupera")
    if ganho < -master["barras"] * MARGEM_VEREDITO:
        return "master maior", (
            "o arquivo local tem mais barras que a corretora devolve agora - "
            "historico pode ter sido truncado no servidor")
    return "limite da corretora", (
        "o que esta em Moedas e praticamente tudo que a corretora tem")


def inventariar(pares, timeframes, anos_teto):
    linhas = []
    for par in pares:
        info, motivo = garantir_simbolo(par)
        print(f"\n{par}")
        if info is None:
            print(f"  {motivo}")
            for tf in timeframes:
                linhas.append({"symbol": par, "timeframe": tf, "visible": False,
                               "barras_disponiveis": 0, "veredito": "sem simbolo",
                               "observacao": motivo})
            continue

        for tf in timeframes:
            teto = teto_busca(tf, anos_teto)
            sonda = lambda n, p=par, t=TIMEFRAMES[tf]: existe_barra(p, t, n)
            quantidade, chamadas = contar_barras(sonda, teto)

            primeira = data_da_barra(par, TIMEFRAMES[tf], quantidade - 1) if quantidade else None
            ultima = data_da_barra(par, TIMEFRAMES[tf], 0) if quantidade else None
            master = ler_master(par, tf)
            veredito, observacao = diagnosticar(quantidade, master)

            anos = (quantidade / BARRAS_DIA[tf] / DIAS_PREGAO_ANO) if quantidade else 0.0
            linhas.append({
                "symbol": par, "timeframe": tf, "visible": bool(info.visible),
                "barras_disponiveis": quantidade,
                "anos_aprox": round(anos, 2),
                "primeira_barra": str(primeira) if primeira is not None else "",
                "ultima_barra": str(ultima) if ultima is not None else "",
                "barras_master": master["barras"] if master else "",
                "inicio_master": str(master["inicio"]) if master else "",
                "buraco_master_dias": master["maior_buraco_dias"] if master else "",
                "ganho_possivel": (quantidade - master["barras"]) if master else "",
                "chamadas_api": chamadas,
                "atingiu_teto": quantidade >= teto,
                "veredito": veredito, "observacao": observacao,
            })

            marca = "=" if veredito == "limite da corretora" else "+"
            extra = (f" | master {master['barras']:,} ({marca}{quantidade - master['barras']:,})"
                     if master else " | sem master")
            print(f"  {tf:<6} {quantidade:>10,} barras  ~{anos:>5.2f} anos  "
                  f"desde {str(primeira)[:10] if primeira is not None else '?':<10}"
                  f"{extra}  [{veredito}]")
    return linhas


def salvar(linhas, maxbars, anos_teto):
    RAIZ_SAIDA.mkdir(parents=True, exist_ok=True)
    nome = f"inventario_{server}_{datetime.now():%Y%m%d}"
    df = pd.DataFrame(linhas)
    df.to_csv(RAIZ_SAIDA / f"{nome}.csv", sep="\t", index=False, encoding="utf-8")

    contagem = df["veredito"].value_counts().to_dict()
    meta = {
        "gerado_por": "2_TimeFrame_Inventario.py",
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "servidor": server,
        "metodo": "busca binaria com copy_rates_from_pos(par, tf, N, 1)",
        "max_bars_in_chart": maxbars,
        "anos_teto": anos_teto,
        "margem_veredito": MARGEM_VEREDITO,
        "total_chamadas_api": int(df["chamadas_api"].sum()) if "chamadas_api" in df else 0,
        "vereditos": {str(k): int(v) for k, v in contagem.items()},
        "linhas": linhas,
    }
    with open(RAIZ_SAIDA / f"{nome}.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, default=str)
    return df, RAIZ_SAIDA / f"{nome}.csv"


def menu_timeframes():
    ordem = list(TIMEFRAMES)
    print("\n [Timeframes a inventariar]")
    for i, tf in enumerate(ordem, 1):
        print(f"       {i}) {tf}")
    print(f"       {len(ordem) + 1}) os quatro do projeto  (30min, 1h, 4h, 1d)")
    print(f"       {len(ordem) + 2}) todos")
    print("\n     aceita varios separados por virgula")
    while True:
        r = input("     > ").strip()
        if r == str(len(ordem) + 1):
            return ["30min", "1h", "4h", "1d"]
        if r == str(len(ordem) + 2):
            return ordem
        escolhidos = []
        for parte in r.split(","):
            parte = parte.strip()
            if parte.isdigit() and 1 <= int(parte) <= len(ordem):
                escolhidos.append(ordem[int(parte) - 1])
            elif parte in TIMEFRAMES:
                escolhidos.append(parte)
            else:
                escolhidos = []
                break
        if escolhidos:
            return list(dict.fromkeys(escolhidos))
        print("     opcao invalida.")


def parse_args():
    p = argparse.ArgumentParser(
        description="Inventario do historico disponivel na corretora.")
    p.add_argument("--timeframes", default=None, help="Separados por virgula.")
    p.add_argument("--pares", default=None, help=f"Padrao: {','.join(PARES)}")
    p.add_argument("--anos-teto", dest="anos_teto", type=float, default=ANOS_TETO,
                   help=f"Limite superior da busca, em anos (padrao {ANOS_TETO:g}).")
    p.add_argument("--saida", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    global RAIZ_SAIDA
    if args.saida:
        RAIZ_SAIDA = Path(args.saida)

    pares = [p.strip().upper() for p in args.pares.split(",")] if args.pares else list(PARES)
    if args.timeframes:
        timeframes = [t.strip() for t in args.timeframes.split(",")]
        invalidos = [t for t in timeframes if t not in TIMEFRAMES]
        if invalidos:
            sys.exit(f"Timeframe desconhecido: {', '.join(invalidos)}")
    else:
        print("\n" + "=" * 60 + "\n  Inventario do historico da corretora\n" + "=" * 60)
        timeframes = menu_timeframes()

    print(f"\nsaida .....: {RAIZ_SAIDA}")
    print(f"pares .....: {', '.join(pares)}")
    print(f"timeframes : {', '.join(timeframes)}")
    print(f"teto ......: {args.anos_teto:g} anos\n")

    maxbars = conectar()
    try:
        linhas = inventariar(pares, timeframes, args.anos_teto)
    finally:
        mt5.shutdown()

    df, caminho = salvar(linhas, maxbars, args.anos_teto)

    print(f"\n{'=' * 60}")
    print(f"Inventario salvo: {caminho}")
    print(f"{int(df['chamadas_api'].sum()):,} chamadas a API\n")
    for veredito, n in df["veredito"].value_counts().items():
        print(f"  {n:>3}  {veredito}")

    recuperavel = df[df["veredito"] == "download incompleto"]
    if not recuperavel.empty:
        ganho = pd.to_numeric(recuperavel["ganho_possivel"], errors="coerce").sum()
        print(f"\n{len(recuperavel)} combinacao(oes) com historico a recuperar, "
              f"{int(ganho):,} barras no total.")
        print("Rode 2_TimeFrame_Lote.py nesses timeframes para buscar por posicao.")


if __name__ == "__main__":
    main()
