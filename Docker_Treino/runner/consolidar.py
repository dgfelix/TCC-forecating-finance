"""Junta as linhas de catalogo que cada treino subiu num catalogo.csv unico.

Cada treino sobe o proprio `catalogo_linha.json`. Nenhum processo escreve no
mesmo CSV: append concorrente em arquivo compartilhado corrompe linha no meio e
so aparece meses depois.

    python consolidar.py            -> escreve catalogo.csv no armazenamento
    python consolidar.py -o fora.csv -> grava tambem uma copia local
"""
import argparse
import csv
import io
import json

import armazenamento


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-o", "--local", default=None)
    p.add_argument("--prefixo", default="treinos/")
    args = p.parse_args()

    arm = armazenamento.abrir()
    chaves = [c for c in arm.listar(args.prefixo) if c.endswith("catalogo_linha.json")]
    print(f"{len(chaves)} linha(s) de catalogo em {arm.nome}")

    linhas, colunas = [], []
    for chave in chaves:
        bruto = arm.ler_texto(chave)
        if not bruto:
            print(f"  vazio: {chave}")
            continue
        bloco = json.loads(bruto)
        if isinstance(bloco, dict):          # formato antigo: uma linha so
            bloco = [bloco]
        for linha in bloco:
            for c in linha:
                if c not in colunas:
                    colunas.append(c)
            linhas.append(linha)

    if not linhas:
        print("Nada para consolidar.")
        return

    linhas.sort(key=lambda r: (str(r.get("id", "")), str(r.get("simbolo", ""))))
    buffer = io.StringIO()
    escritor = csv.DictWriter(buffer, fieldnames=colunas, extrasaction="ignore")
    escritor.writeheader()
    escritor.writerows(linhas)
    texto = buffer.getvalue()

    arm.escrever_texto("catalogo.csv", texto)
    print(f"{len(linhas)} treino(s) -> catalogo.csv")

    if args.local:
        with open(args.local, "w", encoding="utf-8", newline="") as fh:
            fh.write(texto)
        print(f"copia local em {args.local}")


if __name__ == "__main__":
    main()
