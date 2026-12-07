"""Os dados entram por aqui.

O manifesto e um JSON com caminho, tamanho e sha256 de cada CSV tratado. O
container compara o manifesto remoto com o que ja tem no volume e baixa so o
que falta ou mudou. Na segunda subida, nao baixa nada.

Gerar (na maquina que tem os dados):
    python manifesto.py gerar "C:\\...\\Dados" --timeframes 1d 1h -o manifesto.json

Enviar os dados e o manifesto para o armazenamento:
    python manifesto.py enviar "C:\\...\\Dados" manifesto.json

Dentro do container isso e feito pelo entrypoint, via sincronizar().
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

CONJUNTOS = ("_02_base", "_03_tecnico")
PREFIXO_DADOS = "dados"


def resumo(caminho, bloco=1 << 20):
    h = hashlib.sha256()
    with open(caminho, "rb") as fh:
        for pedaco in iter(lambda: fh.read(bloco), b""):
            h.update(pedaco)
    return h.hexdigest()


def gerar(raiz, diretorios, timeframes):
    raiz = Path(raiz)
    itens = []
    for diretorio in diretorios:
        for tf in timeframes:
            for conjunto in CONJUNTOS:
                pasta = raiz / diretorio / tf / conjunto
                if not pasta.is_dir():
                    continue
                for arquivo in sorted(pasta.iterdir()):
                    if arquivo.suffix.lower() not in (".csv", ".json"):
                        continue
                    rel = arquivo.relative_to(raiz).as_posix()
                    itens.append({"caminho": rel,
                                  "bytes": arquivo.stat().st_size,
                                  "sha256": resumo(arquivo)})
                    print(f"  {rel}", file=sys.stderr)
    return {"versao": 1, "arquivos": itens,
            "total_bytes": sum(i["bytes"] for i in itens)}


def sincronizar(arm, destino, chave_manifesto=f"{PREFIXO_DADOS}/manifesto.json"):
    """Deixa `destino` igual ao manifesto remoto. Devolve quantos baixou."""
    destino = Path(destino)
    bruto = arm.ler_texto(chave_manifesto)
    if bruto is None:
        raise FileNotFoundError(
            f"manifesto nao encontrado em {chave_manifesto}. "
            "Rode: python manifesto.py enviar <Dados> <manifesto.json>")
    manifesto = json.loads(bruto)

    baixados, iguais = 0, 0
    for item in manifesto["arquivos"]:
        local = destino / item["caminho"]
        if local.is_file() and local.stat().st_size == item["bytes"] \
                and resumo(local) == item["sha256"]:
            iguais += 1
            continue
        chave = f"{PREFIXO_DADOS}/{item['caminho']}"
        print(f"  baixando {item['caminho']} ({item['bytes']/1e6:.1f} MB)")
        if not arm.baixar(chave, local):
            raise FileNotFoundError(f"ausente no armazenamento: {chave}")
        if resumo(local) != item["sha256"]:
            raise ValueError(f"sha256 nao confere depois do download: {chave}")
        baixados += 1

    print(f"  dados prontos: {baixados} baixado(s), {iguais} ja estava(m) aqui")
    return baixados


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="acao", required=True)

    g = sub.add_parser("gerar")
    g.add_argument("raiz")
    g.add_argument("--diretorios", nargs="+", default=["Moedas"])
    g.add_argument("--timeframes", nargs="+", default=["1d", "1h"])
    g.add_argument("-o", "--saida", default="manifesto.json")

    e = sub.add_parser("enviar")
    e.add_argument("raiz")
    e.add_argument("manifesto")

    args = p.parse_args()

    if args.acao == "gerar":
        m = gerar(args.raiz, args.diretorios, args.timeframes)
        Path(args.saida).write_text(json.dumps(m, indent=1), encoding="utf-8")
        print(f"{len(m['arquivos'])} arquivo(s), "
              f"{m['total_bytes']/1e6:.0f} MB -> {args.saida}")
        return

    import armazenamento
    arm = armazenamento.abrir()
    manifesto = json.loads(Path(args.manifesto).read_text(encoding="utf-8"))
    raiz = Path(args.raiz)
    for i, item in enumerate(manifesto["arquivos"], 1):
        chave = f"{PREFIXO_DADOS}/{item['caminho']}"
        print(f"  [{i}/{len(manifesto['arquivos'])}] {chave}")
        arm.subir(raiz / item["caminho"], chave)
    arm.escrever_texto(f"{PREFIXO_DADOS}/manifesto.json",
                       json.dumps(manifesto, indent=1))
    print("manifesto enviado.")


if __name__ == "__main__":
    main()
