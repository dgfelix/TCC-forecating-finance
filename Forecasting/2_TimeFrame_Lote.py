# -*- coding: utf-8 -*-
"""
Coleta por LOTE, via copy_rates_from_pos.

Diferenca para o 2_TimeFrame_Data.py: aquele pede por intervalo de datas
(copy_rates_range), que devolve so o que o terminal ja tem em disco e falha em
silencio quando falta historico. Este pede por POSICAO, de tras para frente a
partir da barra mais recente, o que obriga o terminal a baixar o que falta.

A saida vai para Moedas_Lote, separada de Moedas. Sao dois metodos de pedir o
mesmo historico, e misturar os arquivos tornaria impossivel saber qual veio de
qual. A estrutura interna e identica ({raiz}\\{timeframe}\\{PAR}_{tf}.csv), entao
para tratar estes dados basta apontar RAIZ_MOEDAS do Tratamento/config.py para ca.

    python 2_TimeFrame_Lote.py                        menu
    python 2_TimeFrame_Lote.py --timeframes 30min,1h,4h,1d
    python 2_TimeFrame_Lote.py --timeframes 1min --anos 6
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

RAIZ_LOTE = Path(r"C:\Users\Administrator\Desktop\UTF\TCC e IC\Processo\Dados\Moedas_Lote")
RAIZ_MOEDAS = Path(r"C:\Users\Administrator\Desktop\UTF\TCC e IC\Processo\Dados\Moedas")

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

# Barras por dia de pregao. Cambio opera 24h em 5 dias; o D1 fecha uma por dia.
BARRAS_DIA = {"1min": 1440, "5min": 288, "15min": 96, "30min": 48,
              "1h": 24, "4h": 6, "1d": 1}

DIAS_PREGAO_ANO = 260
LOTE = 50000
ANOS_PADRAO = 6.0
FOLGA = 1.15

# Com --maximo o pedido deixa de ser o limite: a coleta anda ate a corretora
# recusar. Nao custa tempo extra porque ela para sozinha bem antes disso.
TETO_MAXIMO = 20_000_000


def candles_necessarios(tf, anos):
    """Quantas barras cobrem o periodo pedido, com folga para feriados e gaps."""
    return int(BARRAS_DIA[tf] * DIAS_PREGAO_ANO * anos * FOLGA)


def conectar():
    if not mt5.initialize(login=login, password=passw, server=server):
        codigo, descricao = mt5.last_error()
        sys.exit(f"Falha ao inicializar o MetaTrader 5 [{codigo}]: {descricao}")
    terminal = mt5.terminal_info()
    conta = mt5.account_info()
    maxbars = getattr(terminal, "maxbars", None) if terminal else None
    estado = "online" if terminal and terminal.connected else "OFFLINE"
    teto = f"{maxbars:,}" if isinstance(maxbars, int) else "?"
    print(f"MT5 conectado | {estado} | conta {conta.login if conta else '?'} @ "
          f"{conta.server if conta else '?'}")
    print(f"  barras maximas no grafico: {teto}")
    return maxbars


def alertar_teto(maxbars, timeframes, anos):
    """O teto de barras do terminal corta qualquer metodo de coleta."""
    if not isinstance(maxbars, int) or maxbars <= 0:
        return
    afetados = [tf for tf in timeframes if candles_necessarios(tf, anos) > maxbars]
    if not afetados:
        return
    print(f"\n  ATENCAO: o terminal esta limitado a {maxbars:,} barras por grafico.")
    for tf in afetados:
        dias = maxbars / BARRAS_DIA[tf]
        print(f"    {tf:<6} pede {candles_necessarios(tf, anos):>9,} e para em "
              f"{maxbars:,} (~{dias:.0f} dias de pregao)")
    print("  Corrija em: Ferramentas > Opcoes > Graficos > Max. barras no grafico")
    print("  (escolha Ilimitado, feche e reabra o terminal)\n")


def garantir_simbolo(par):
    """Simbolo fora do Market Watch faz copy_rates_* devolver None sem erro."""
    info = mt5.symbol_info(par)
    if info is None:
        return False, "nao existe nesta corretora"
    if not info.visible and not mt5.symbol_select(par, True):
        return False, "nao foi possivel adicionar ao Market Watch"
    return True, "ok"


def buscar_em_lotes(par, timeframe, total, desde=None, ate=None):
    """Caminha de tras para frente a partir da barra mais recente.

    A posicao 0 e a barra atual; cada lote recua mais 50 mil.

    O motivo da parada importa mais que o erro em si. Quando a API falha DEPOIS
    de ja ter trazido barras, nao e defeito: e o servidor da corretora recusando
    posicoes mais fundas - o historico dela acabou ali. Com zero barras
    coletadas, aí sim e falha de verdade.
    """
    partes, posicao, motivo = [], 0, "teto_pedido"
    alvo = f"{total:,} barras" if desde is None else f"ate {desde.date()}"
    print(f"    pedindo {alvo} em lotes de {LOTE:,}")

    while posicao < total:
        pedido = min(LOTE, total - posicao)
        rates = mt5.copy_rates_from_pos(par, timeframe, posicao, pedido)

        if rates is None:
            codigo, descricao = mt5.last_error()
            if posicao > 0:
                motivo = "limite_corretora"
                print(f"      {posicao:,} barras - o servidor recusou a posicao "
                      f"{posicao:,} [{codigo}: {descricao}]")
                print(f"      e o limite de historico da corretora, nao um erro")
            else:
                motivo = "erro_api"
                print(f"      falha na primeira chamada [{codigo}]: {descricao}")
            break
        if len(rates) == 0:
            motivo = "fim_historico"
            break

        bloco = pd.DataFrame(rates)
        partes.append(bloco)
        posicao += len(rates)
        print(f"      {posicao:,} barras", end="\r")

        # O lote vem do mais recente para o mais antigo. Quando o bloco ja
        # ultrapassou o piso de data, nao ha motivo para pedir o proximo.
        if desde is not None:
            mais_antigo = pd.to_datetime(bloco["time"].min(), unit="s")
            if mais_antigo <= desde:
                motivo = "data_limite"
                print(f"      {posicao:,} barras - alcancou {desde.date()}, "
                      "parando antes do fim do historico")
                break

        if len(rates) < pedido:
            motivo = "fim_historico"
            print(f"      {posicao:,} barras - fim do historico disponivel")
            break
    else:
        print(f"      {posicao:,} barras - teto do PEDIDO atingido "
              f"(a corretora pode ter mais; use --maximo)")

    if not partes:
        return None, motivo
    df = pd.concat(partes, ignore_index=True).drop_duplicates(subset=["time"])
    df["time"] = pd.to_datetime(df["time"], unit="s")

    antes = len(df)
    if desde is not None:
        df = df[df["time"] >= desde]
    if ate is not None:
        df = df[df["time"] <= ate]
    if len(df) < antes:
        print(f"      {antes - len(df):,} barras fora da janela pedida, descartadas")

    return df.sort_values("time").reset_index(drop=True), motivo


def candles_ate(tf, desde):
    """Barras necessarias para alcancar a data, com a mesma folga de sempre."""
    dias = max(1, (pd.Timestamp.now() - desde).days)
    return int(BARRAS_DIA[tf] * (dias * 5 / 7) * FOLGA)


def medir_cobertura(df, pasta_tf):
    """Quanto do proprio intervalo a serie preenche.

    Contar barras nao basta: 86 mil barras de 30min podem ser 7 anos cheios ou
    13 anos com metade faltando, e as duas coisas parecem iguais no total.
    """
    t = df["time"]
    dias_corridos = (t.max() - t.min()).days
    uteis = dias_corridos * 5 / 7
    esperado = uteis * BARRAS_DIA[pasta_tf]

    passo = t.diff()
    buracos = passo[passo > pd.Timedelta(days=4)]
    return {
        "anos_calendario": round(dias_corridos / 365.25, 2),
        "anos_de_pregao": round(len(df) / BARRAS_DIA[pasta_tf] / DIAS_PREGAO_ANO, 2),
        "cobertura": round(len(df) / esperado, 4) if esperado > 0 else None,
        "buracos_acima_4d": int(len(buracos)),
        "dias_faltando": int(buracos.sum().days) if len(buracos) else 0,
        "maior_buraco_dias": int(passo.max().days),
    }


def comparar_com_master(par, pasta_tf, df):
    """Confronta com a coleta por data, que e o ponto do experimento."""
    master = RAIZ_MOEDAS / pasta_tf / f"{par}_{pasta_tf}.csv"
    if not master.exists():
        return None
    antigo = pd.read_csv(master, sep="\t", usecols=["time"], parse_dates=["time"])
    return {
        "barras_master": len(antigo),
        "barras_lote": len(df),
        "diferenca": len(df) - len(antigo),
        "inicio_master": str(antigo["time"].min()),
        "inicio_lote": str(df["time"].min()),
        "maior_buraco_master_dias": int(antigo["time"].diff().max().days),
        "maior_buraco_lote_dias": int(df["time"].diff().max().days),
    }


def salvar(df, par, pasta_tf, anos, pedido, comparacao, motivo, cobertura, janela):
    destino = RAIZ_LOTE / pasta_tf
    destino.mkdir(parents=True, exist_ok=True)
    base = f"{par}_{pasta_tf}"
    df.to_csv(destino / f"{base}.csv", sep="\t", index=False, encoding="utf-8")

    buraco = df["time"].diff().max()
    meta = {
        "simbolo": par, "timeframe": pasta_tf,
        "coletado_por": "2_TimeFrame_Lote.py",
        "metodo": "copy_rates_from_pos (por posicao)",
        "coletado_em": datetime.now().isoformat(timespec="seconds"),
        "servidor": server,
        "barras_pedidas": pedido, "barras_recebidas": len(df),
        "anos_alvo": anos, "motivo_parada": motivo,
        "janela_pedida": janela,
        "periodo": {"inicio": str(df["time"].min()), "fim": str(df["time"].max())},
        "maior_buraco_dias": int(buraco.days),
        "cobertura": cobertura,
        "comparacao_com_master": comparacao,
    }
    with open(destino / f"{base}.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def menu_timeframes():
    ordem = list(TIMEFRAMES)
    print("\n [Timeframes a coletar]")
    for i, tf in enumerate(ordem, 1):
        print(f"       {i}) {tf:<6} ~{candles_necessarios(tf, ANOS_PADRAO):>9,} barras para {ANOS_PADRAO:g} anos")
    print(f"       {len(ordem) + 1}) os quatro do projeto  (30min, 1h, 4h, 1d)")
    print(f"       {len(ordem) + 2}) todos")
    print("\n     aceita indice ou nome, varios separados por virgula")
    print("     ex.: 4,5,6,7   ou   30min,1h,4h,1d")

    while True:
        r = input("     > ").strip()
        if not r:
            continue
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
            escolhidos = list(dict.fromkeys(escolhidos))
            print(f"     selecionado: {', '.join(escolhidos)}")
            return escolhidos
        print("     nao reconheci. Use o indice ou o nome exato (ex.: 4h ou 30min).")


def ler_data(texto, rotulo):
    """So aceita AAAA-MM-DD.

    O pandas aceitaria 01/02/2021 e leria como 2 de janeiro, no formato
    americano. Exigir ISO elimina a ambiguidade em vez de adivinhar errado.
    """
    try:
        return pd.Timestamp(datetime.strptime(texto.strip(), "%Y-%m-%d"))
    except (ValueError, AttributeError):
        sys.exit(f"--{rotulo}: use o formato AAAA-MM-DD (recebi {texto!r}).")


def menu_desde():
    opcoes = [("2021-01-01   Razoavel", "2021-01-01"),
              ("2019-01-01   Meio Longo", "2019-01-01"),
              ("2016-01-01   Bem Longo, dados podem vim faltando em varias janelas", "2016-01-01"),
              ("tudo que a corretora tiver", ""),
              ("Outra data", "?")]
    print("\n [Ate onde buscar para tras]")
    for i, (rotulo, _) in enumerate(opcoes, 1):
        print(f"       {i}) {rotulo}")
    while True:
        r = input("     > ").strip()
        if r.isdigit() and 1 <= int(r) <= len(opcoes):
            valor = opcoes[int(r) - 1][1]
            if valor == "?":
                valor = input("     data (AAAA-MM-DD): ").strip()
            if not valor:
                print("     selecionado: sem limite")
                return None
            try:
                data = pd.Timestamp(datetime.strptime(valor.strip(), "%Y-%m-%d"))
            except ValueError:
                print("     use o formato AAAA-MM-DD.")
                continue
            print(f"     selecionado: nada anterior a {data.date()}")
            return data
        print("     opcao invalida.")


def parse_args():
    p = argparse.ArgumentParser(
        description="Coleta por posicao (lote), em pasta separada de Moedas.")
    p.add_argument("--timeframes", default=None,
                   help="Lista separada por virgula: 30min,1h,4h,1d. Omitido abre o menu.")
    p.add_argument("--pares", default=None,
                   help=f"Lista separada por virgula. Padrao: {','.join(PARES)}")
    p.add_argument("--anos", type=float, default=ANOS_PADRAO,
                   help=f"Periodo alvo em anos (padrao {ANOS_PADRAO:g}).")
    p.add_argument("--desde", default=None, metavar="AAAA-MM-DD",
                   help="Nao buscar nada anterior a esta data. A coleta por posicao "
                        "continua, mas para assim que alcanca o piso.")
    p.add_argument("--ate", default=None, metavar="AAAA-MM-DD",
                   help="Descarta barras posteriores a esta data. Util para casar "
                        "com o fim do periodo do 2_TimeFrame_Data.py.")
    p.add_argument("--maximo", action="store_true",
                   help="Pede tudo que a corretora tiver, ignorando --anos. "
                        "A coleta para sozinha quando o servidor recusa.")
    p.add_argument("--saida", default=None, help="Sobrescreve a raiz de saida.")
    return p.parse_args()


def main():
    args = parse_args()
    global RAIZ_LOTE
    if args.saida:
        RAIZ_LOTE = Path(args.saida)

    pares = [p.strip().upper() for p in args.pares.split(",")] if args.pares else list(PARES)

    if args.timeframes:
        escolhidos = [t.strip() for t in args.timeframes.split(",")]
        desconhecidos = [t for t in escolhidos if t not in TIMEFRAMES]
        if desconhecidos:
            sys.exit(f"Timeframe desconhecido: {', '.join(desconhecidos)}. "
                     f"Validos: {', '.join(TIMEFRAMES)}")
    else:
        print("\n" + "=" * 60 + "\n  Coleta por lote (copy_rates_from_pos)\n" + "=" * 60)
        escolhidos = menu_timeframes()
        if not args.desde and not args.maximo:
            args.desde = menu_desde()

    desde = args.desde if isinstance(args.desde, pd.Timestamp) else (
        ler_data(args.desde, "desde") if args.desde else None)
    ate = ler_data(args.ate, "ate") if args.ate else None
    if desde is not None and ate is not None and desde >= ate:
        sys.exit("--desde precisa ser anterior a --ate.")

    print(f"\nsaida .....: {RAIZ_LOTE}")
    print(f"pares .....: {', '.join(pares)}")
    print(f"timeframes : {', '.join(escolhidos)}")
    if desde is not None:
        alvo = f"nada anterior a {desde.date()}"
    elif args.maximo:
        alvo = "tudo que a corretora tiver"
    else:
        alvo = f"{args.anos:g} anos"
    print(f"alvo ......: {alvo}")
    if ate is not None:
        print(f"corte final: nada posterior a {ate.date()}")
    print()

    maxbars = conectar()
    alertar_teto(maxbars, escolhidos, args.anos)
    resumo, salvos, falhas = [], 0, 0

    try:
        for par in pares:
            ok, motivo = garantir_simbolo(par)
            print(f"\n{par}")
            if not ok:
                print(f"  ignorado - {motivo}")
                falhas += len(escolhidos)
                continue

            for pasta_tf in escolhidos:
                if args.maximo:
                    pedido = TETO_MAXIMO
                elif desde is not None:
                    pedido = candles_ate(pasta_tf, desde)
                else:
                    pedido = candles_necessarios(pasta_tf, args.anos)

                print(f"  {pasta_tf}")
                try:
                    df, motivo = buscar_em_lotes(par, TIMEFRAMES[pasta_tf], pedido,
                                                 desde=desde, ate=ate)
                    if df is None or df.empty:
                        print("    nenhum dado recebido")
                        falhas += 1
                        continue

                    cobertura = medir_cobertura(df, pasta_tf)
                    comparacao = comparar_com_master(par, pasta_tf, df)
                    meta = salvar(df, par, pasta_tf, args.anos, pedido, comparacao,
                                  motivo, cobertura,
                                  {"desde": str(desde.date()) if desde else None,
                                   "ate": str(ate.date()) if ate else None})
                    salvos += 1

                    print(f"    {len(df):,} barras | {meta['periodo']['inicio'][:10]} -> "
                          f"{meta['periodo']['fim'][:10]} | {cobertura['anos_calendario']:.1f} "
                          f"anos de calendario, {cobertura['anos_de_pregao']:.1f} de pregao")
                    print(f"    cobertura {cobertura['cobertura'] * 100:.1f}% do proprio "
                          f"intervalo | {cobertura['buracos_acima_4d']} buraco(s) > 4d, "
                          f"{cobertura['dias_faltando']} dias faltando "
                          f"(maior: {cobertura['maior_buraco_dias']}d)")
                    if motivo == "teto_pedido":
                        print("    parou no pedido, nao no fim do historico - "
                              "rode com --maximo para ver ate onde a corretora vai")
                    elif motivo == "data_limite":
                        print(f"    parou na data pedida; a corretora tem mais "
                              "historico antes disso")
                    if comparacao:
                        sinal = "+" if comparacao["diferenca"] > 0 else ""
                        print(f"    vs master: {comparacao['barras_master']:,} -> "
                              f"{len(df):,} ({sinal}{comparacao['diferenca']:,})"
                              f" | buraco {comparacao['maior_buraco_master_dias']}d -> "
                              f"{comparacao['maior_buraco_lote_dias']}d")
                        resumo.append((par, pasta_tf, comparacao, cobertura))
                except Exception as e:
                    print(f"    falha - {type(e).__name__}: {e}")
                    falhas += 1
    finally:
        mt5.shutdown()

    print(f"\n{'=' * 60}")
    print(f"{salvos} arquivo(s) salvo(s), {falhas} falha(s). Saida: {RAIZ_LOTE}")

    if resumo:
        print(f"\n{'par':<9}{'tf':<7}{'master':>9}{'lote':>9}{'ganho':>9}"
              f"{'cobertura':>11}{'buracos':>9}{'faltando':>10}")
        print("-" * 72)
        for par, tf, c, cob in resumo:
            sinal = "+" if c["diferenca"] > 0 else ""
            print(f"{par:<9}{tf:<7}{c['barras_master']:>9,}{c['barras_lote']:>9,}"
                  f"{sinal + format(c['diferenca'], ','):>9}"
                  f"{cob['cobertura'] * 100:>10.1f}%{cob['buracos_acima_4d']:>9}"
                  f"{str(cob['dias_faltando']) + 'd':>10}")
        ganhou = sum(1 for _, _, c, _ in resumo if c["diferenca"] > 0)
        print(f"\n{ganhou} de {len(resumo)} combinacoes trouxeram mais barras que a "
              "coleta por data.")
        furados = [(p, t, cob) for p, t, _, cob in resumo if cob["cobertura"] < 0.9]
        if furados:
            print(f"{len(furados)} com cobertura abaixo de 90% - a serie tem buracos "
                  "dentro do proprio intervalo, nao e so questao de ir mais para tras.")


if __name__ == "__main__":
    main()
