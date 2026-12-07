"""Junta os catalogo.csv de varias maquinas num arquivo so.

Cada maquina grava treinos/catalogo.csv com os IDs do proprio prefixo
(A0001, B0001...). Na volta, aponte este script para as pastas que voltaram
e ele empilha tudo, avisando se algum ID aparecer duas vezes.

    python juntar_catalogos.py pasta_A/treinos pasta_B/treinos -o catalogo_geral.csv
"""
import argparse
import csv
import sys
from pathlib import Path


def ler(arquivo):
    # o catalogo e separado por TAB nos quatro scripts
    with open(arquivo, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pastas", nargs="+", help="pastas treinos/ de cada maquina")
    p.add_argument("-o", "--saida", default="catalogo_geral.csv")
    args = p.parse_args()

    linhas, colunas, vistos = [], [], {}
    for pasta in args.pastas:
        arquivo = Path(pasta) / "catalogo.csv"
        if not arquivo.exists():
            print(f"  sem catalogo: {arquivo}")
            continue
        bloco = ler(arquivo)
        if not bloco:
            print(f"  catalogo vazio: {arquivo}")
            continue
        if not colunas:
            colunas = list(bloco[0].keys())
        elif list(bloco[0].keys()) != colunas:
            # catalogos de versoes diferentes do script: une as colunas
            for c in bloco[0]:
                if c not in colunas:
                    colunas.append(c)
        for linha in bloco:
            # Desde a versao 2 do catalogo, um treino conjunto do TFT escreve
            # varias linhas com o mesmo id, uma por moeda. A chave de duplicata
            # e o par (id, simbolo): so isso indica duas maquinas com a mesma letra.
            chave = (linha.get("id", ""), linha.get("simbolo", ""))
            if chave in vistos:
                print(f"  linha repetida: id {chave[0]} simbolo {chave[1]} "
                      f"em {arquivo} e em {vistos[chave]}")
            vistos[chave] = arquivo
            linhas.append(linha)
        print(f"  {len(bloco):4} treino(s) de {arquivo}")

    if not linhas:
        sys.exit("Nada para juntar.")

    linhas.sort(key=lambda r: (r.get("id", ""), r.get("simbolo", "")))
    with open(args.saida, "w", newline="", encoding="utf-8") as fh:
        escritor = csv.DictWriter(fh, fieldnames=colunas, extrasaction="ignore",
                                  delimiter="\t")
        escritor.writeheader()
        escritor.writerows(linhas)

    print(f"\n{len(linhas)} treino(s) em {args.saida}")


if __name__ == "__main__":
    main()
