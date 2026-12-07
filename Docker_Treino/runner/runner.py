"""Le a fila, treina o que falta, sobe o resultado.

Como ele evita refazer trabalho: cada entrada da fila vira um `tarefa` de 12
caracteres, o sha1 dos parametros normalizados. Antes de treinar, o runner
pergunta ao armazenamento se existe `treinos/<modelo>/<tarefa>/concluido.json`.
Se existe, pula. E isso que torna seguro deixar o container em laco e ter varias
maquinas puxando da mesma fila.

Como ele evita colidir ID: cada maquina tem o seu prefixo (MAQUINA=A). Os
scripts de treino ja usam isso. Na partida o runner recria, vazias, as pastas
que as outras rodadas da mesma maquina ja geraram, para que a numeracao continue
de onde parou mesmo num container novo.

Modos:
    python runner.py fila          roda o que esta pendente e sai
    python runner.py laco          fica relendo a fila (INTERVALO segundos)
    python runner.py listar        so mostra o que esta pendente
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import armazenamento
import manifesto

SCRIPTS = {
    "bilstm_torch": "1_bilstm_torch.py",
    "bilstm_keras": "2_bilstm_keras.py",
    "tft": "1_tft.py",
}

# Nem todo modelo aceita todo campo: arquitetura e lookback sao do BiLSTM,
# perda e encoder sao do TFT. Um campo fora do lugar derruba o argparse do
# script, entao e descartado aqui com aviso em vez de virar erro.
CAMPOS_POR_MODELO = {
    "bilstm_torch": {"diretorio", "timeframe", "conjunto", "moeda", "escala",
                     "arquitetura", "alvo", "features", "lookback", "epocas",
                     "paciencia", "lr"},
    "bilstm_keras": {"diretorio", "timeframe", "conjunto", "moeda", "escala",
                     "arquitetura", "alvo", "features", "lookback", "epocas",
                     "paciencia", "lr"},
    "tft": {"diretorio", "timeframe", "conjunto", "moeda", "escala", "perda",
            "modo", "quantis", "alvo", "features", "encoder", "epocas",
            "paciencia", "lr"},
}

# ordem fixa: o sha1 nao pode mudar porque o dicionario veio noutra ordem
CAMPOS = ("modelo", "diretorio", "timeframe", "conjunto", "moeda", "escala",
          "arquitetura", "perda", "modo", "quantis", "alvo", "features",
          "lookback", "encoder", "epocas", "paciencia", "lr")

RAIZ_SCRIPTS = Path(os.environ.get("RAIZ_SCRIPTS", "/app/scripts"))
RAIZ_DADOS = Path(os.environ.get("RAIZ_DADOS", "/dados"))
RAIZ_TREINOS = Path(os.environ.get("RAIZ_TREINOS", "/treinos"))
MAQUINA = os.environ.get("MAQUINA", "A").strip() or "A"
INTERVALO = int(os.environ.get("INTERVALO", "600"))
SALVAR_MODELO = os.environ.get("SALVAR_MODELO", "0") == "1"
SALVAR_PREVISOES = os.environ.get("SALVAR_PREVISOES", "1") == "1"
REPETIR_FALHAS = os.environ.get("REPETIR_FALHAS", "0") == "1"


def agora():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalizar(entrada):
    limpo = {}
    for campo in CAMPOS:
        valor = entrada.get(campo)
        if valor is None:
            continue
        if campo == "features":
            valor = ",".join(valor) if isinstance(valor, list) else str(valor)
        limpo[campo] = str(valor)
    return limpo


def identificar(entrada):
    canonico = json.dumps(normalizar(entrada), sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(canonico.encode("utf-8")).hexdigest()[:12]


def carregar_fila(arm, caminho_local):
    bruto = arm.ler_texto("fila.yaml")
    origem = "armazenamento"
    if bruto is None:
        alvo = Path(caminho_local)
        if not alvo.is_file():
            raise FileNotFoundError(
                "fila nao encontrada nem no armazenamento (fila.yaml) "
                f"nem em {alvo}")
        bruto = alvo.read_text(encoding="utf-8")
        origem = str(alvo)

    try:
        import yaml
        dados = yaml.safe_load(bruto)
    except ImportError:
        dados = json.loads(bruto)

    if isinstance(dados, dict):
        dados = dados.get("fila", [])
    if not isinstance(dados, list):
        raise ValueError("a fila precisa ser uma lista de rodadas")
    print(f"  fila lida de {origem}: {len(dados)} rodada(s)")
    return dados


def sincronizar_indice(arm):
    """Recria as pastas vazias desta maquina para a numeracao continuar."""
    RAIZ_TREINOS.mkdir(parents=True, exist_ok=True)
    bruto = arm.ler_texto(f"indice/{MAQUINA}.json")
    if not bruto:
        return 0
    nomes = json.loads(bruto).get("pastas", [])
    criadas = 0
    for nome in nomes:
        alvo = RAIZ_TREINOS / nome
        if not alvo.exists():
            alvo.mkdir(parents=True, exist_ok=True)
            criadas += 1
    if criadas:
        print(f"  indice: {criadas} pasta(s) recriada(s) para manter a sequencia")
    return criadas


def registrar_indice(arm):
    nomes = sorted(p.name for p in RAIZ_TREINOS.iterdir() if p.is_dir())
    arm.escrever_texto(f"indice/{MAQUINA}.json",
                       json.dumps({"maquina": MAQUINA, "atualizado": agora(),
                                   "pastas": nomes}, indent=1))


def montar_comando(entrada):
    modelo = entrada["modelo"]
    script = SCRIPTS.get(modelo)
    if not script:
        raise ValueError(f"modelo desconhecido: {modelo}")

    aceita = CAMPOS_POR_MODELO[modelo]
    ignorados = [c for c in entrada
                 if c not in aceita and c not in ("modelo", "ativo")]
    if ignorados:
        print(f"  aviso: {modelo} nao usa {sorted(ignorados)}; ignorando")

    cmd = [sys.executable, str(RAIZ_SCRIPTS / script),
           "--raiz", str(RAIZ_DADOS),
           "--saida", str(RAIZ_TREINOS),
           "--maquina", MAQUINA,
           "--forcar"]

    for campo in ("diretorio", "timeframe", "conjunto", "moeda", "escala",
                  "arquitetura", "perda", "modo", "alvo"):
        if campo in aceita and entrada.get(campo) is not None:
            cmd += [f"--{campo}", str(entrada[campo])]

    quantis = entrada.get("quantis")
    if "quantis" in aceita and quantis:
        cmd += ["--quantis", ",".join(str(q) for q in quantis)
                if isinstance(quantis, (list, tuple)) else str(quantis)]

    feats = entrada.get("features")
    if feats:
        cmd += ["--features", ",".join(feats) if isinstance(feats, list) else str(feats)]

    for campo in ("lookback", "encoder", "epocas", "paciencia", "lr"):
        if campo in aceita and entrada.get(campo) is not None:
            cmd += [f"--{campo}", str(entrada[campo])]

    cmd.append("--salvar-previsoes" if SALVAR_PREVISOES else "--no-salvar-previsoes")
    cmd.append("--salvar-modelo" if SALVAR_MODELO else "--no-salvar-modelo")
    return cmd


def pastas_atuais():
    if not RAIZ_TREINOS.is_dir():
        return set()
    return {p.name for p in RAIZ_TREINOS.iterdir() if p.is_dir()}


def linhas_do_catalogo(id_treino):
    """Todas as linhas daquele treino.

    Desde a versao 2 do catalogo um treino conjunto do TFT escreve uma linha
    por moeda mais uma agregada. Parar na primeira perderia as outras.
    """
    arquivo = RAIZ_TREINOS / "catalogo.csv"
    if not arquivo.is_file():
        return []
    import csv
    with open(arquivo, newline="", encoding="utf-8") as fh:
        # o catalogo e separado por TAB nos quatro scripts
        return [l for l in csv.DictReader(fh, delimiter="\t")
                if l.get("id") == id_treino]


def subir_pasta(arm, pasta, prefixo):
    enviados = 0
    for arquivo in sorted(pasta.rglob("*")):
        if not arquivo.is_file():
            continue
        rel = arquivo.relative_to(pasta).as_posix()
        arm.subir(arquivo, f"{prefixo}/{rel}")
        enviados += 1
    return enviados


def executar(arm, entrada, tarefa):
    modelo = entrada["modelo"]
    prefixo = f"treinos/{modelo}/{tarefa}"
    cmd = montar_comando(entrada)

    print(f"\n{'=' * 70}")
    print(f"  {modelo}  tarefa {tarefa}  maquina {MAQUINA}")
    print(f"  {entrada.get('moeda')} {entrada.get('timeframe')} "
          f"conjunto {entrada.get('conjunto')} alvo {entrada.get('alvo')}")
    print(f"{'=' * 70}")

    antes = pastas_atuais()
    comeco = time.time()
    resultado = subprocess.run(cmd, stdin=subprocess.DEVNULL)
    segundos = round(time.time() - comeco, 1)

    novas = sorted(pastas_atuais() - antes)
    if resultado.returncode != 0 or not novas:
        falha = {"tarefa": tarefa, "modelo": modelo, "maquina": MAQUINA,
                 "quando": agora(), "segundos": segundos,
                 "codigo": resultado.returncode,
                 "entrada": normalizar(entrada),
                 "motivo": "script terminou com erro" if resultado.returncode
                           else "nenhuma pasta de treino foi criada"}
        arm.escrever_texto(f"{prefixo}/falhou.json", json.dumps(falha, indent=1))
        print(f"  FALHOU em {segundos}s (codigo {resultado.returncode})")
        return False

    pasta = RAIZ_TREINOS / novas[-1]
    id_treino = novas[-1].split("_")[0]
    enviados = subir_pasta(arm, pasta, prefixo)

    linhas = linhas_do_catalogo(id_treino) or [{"id": id_treino}]
    for linha in linhas:
        linha["tarefa"] = tarefa
        linha["maquina_runner"] = MAQUINA
        linha["pasta_remota"] = prefixo
    arm.escrever_texto(f"{prefixo}/catalogo_linha.json", json.dumps(linhas, indent=1))

    arm.escrever_texto(f"{prefixo}/concluido.json", json.dumps(
        {"tarefa": tarefa, "modelo": modelo, "maquina": MAQUINA,
         "id": id_treino, "pasta": novas[-1], "quando": agora(),
         "segundos": segundos, "arquivos": enviados,
         "entrada": normalizar(entrada)}, indent=1))

    registrar_indice(arm)
    print(f"  pronto em {segundos}s -> {prefixo} ({enviados} arquivo(s))")
    return True


def pendentes(arm, fila):
    saida = []
    for entrada in fila:
        if not entrada or not isinstance(entrada, dict):
            continue
        if entrada.get("ativo") is False:
            continue
        tarefa = identificar(entrada)
        prefixo = f"treinos/{entrada['modelo']}/{tarefa}"
        if arm.existe(f"{prefixo}/concluido.json"):
            continue
        # sem isto, um erro permanente seria repetido a cada volta do laco
        if not REPETIR_FALHAS and arm.existe(f"{prefixo}/falhou.json"):
            print(f"    {tarefa} falhou antes; ignorando "
                  f"(apague {prefixo}/falhou.json ou use REPETIR_FALHAS=1)")
            continue
        saida.append((entrada, tarefa))
    return saida


def uma_passada(arm, caminho_fila, so_listar=False):
    fila = carregar_fila(arm, caminho_fila)
    fazer = pendentes(arm, fila)
    print(f"  {len(fazer)} pendente(s) de {len(fila)}")

    if so_listar:
        for entrada, tarefa in fazer:
            print(f"    {tarefa}  {entrada.get('modelo'):13} "
                  f"{entrada.get('moeda')} {entrada.get('timeframe')} "
                  f"cj{entrada.get('conjunto')} alvo={entrada.get('alvo')}")
        return 0

    feitos = 0
    for entrada, tarefa in fazer:
        # outra maquina pode ter pego essa tarefa enquanto esta rodava a anterior
        if arm.existe(f"treinos/{entrada['modelo']}/{tarefa}/concluido.json"):
            print(f"  {tarefa} ja foi feita por outra maquina; pulando")
            continue
        try:
            if executar(arm, entrada, tarefa):
                feitos += 1
        except Exception as erro:
            print(f"  ERRO na tarefa {tarefa}: {erro}")
    return feitos


def main():
    p = argparse.ArgumentParser()
    p.add_argument("acao", choices=("fila", "laco", "listar"))
    p.add_argument("--fila", default=os.environ.get("ARQUIVO_FILA", "/app/fila.yaml"))
    p.add_argument("--sem-sincronizar", action="store_true",
                   help="nao conferir os dados contra o manifesto")
    args = p.parse_args()

    arm = armazenamento.abrir()
    print(f"armazenamento: {arm.nome}   maquina: {MAQUINA}")

    if not args.sem_sincronizar:
        print("conferindo os dados...")
        manifesto.sincronizar(arm, RAIZ_DADOS)

    sincronizar_indice(arm)

    if args.acao == "listar":
        uma_passada(arm, args.fila, so_listar=True)
        return

    if args.acao == "fila":
        feitos = uma_passada(arm, args.fila)
        print(f"\n{feitos} rodada(s) concluida(s).")
        return

    print(f"laco ligado: releitura a cada {INTERVALO}s. Ctrl+C para parar.")
    while True:
        try:
            feitos = uma_passada(arm, args.fila)
            if feitos == 0:
                print(f"  nada a fazer; dormindo {INTERVALO}s")
        except Exception as erro:
            print(f"  erro na passada: {erro}")
        time.sleep(INTERVALO)


if __name__ == "__main__":
    main()
