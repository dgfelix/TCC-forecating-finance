"""Baixa e instala tudo que os tres scripts de treino precisam.

A maquina ja tem Python. Este script cuida do resto: cria o ambiente isolado,
escolhe a roda certa do torch, instala, e confere no fim se realmente importa.

    python instalar_dependencias.py                 instala tudo
    python instalar_dependencias.py --minimo        so BiLSTM/PyTorch
    python instalar_dependencias.py --cpu           forca a roda de CPU
    python instalar_dependencias.py --gpu           forca CUDA 11.8
    python instalar_dependencias.py --simular       mostra os comandos, nao roda
    python instalar_dependencias.py --conferir      so diz o que ja esta instalado

Sem internet na maquina de destino, em duas etapas:

    (numa maquina com internet)
    python instalar_dependencias.py --baixar --gpu
    (copia a pasta wheels\\ junto com o pacote)

    (na maquina de destino)
    python instalar_dependencias.py --offline

Por que CUDA 11.8 e nao uma mais nova: a GTX 1050 e Pascal, capacidade 6.1. As
rodas cu12x foram cortando as arquiteturas antigas, e numa placa Pascal elas
instalam 2,5 GB para depois falhar com "no kernel image is available for
execution on the device". A cu118 ainda compila para 6.1.
"""
import argparse
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

# sem isto, o que o pip imprime aparece antes dos titulos deste script
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

AQUI = Path(__file__).resolve().parent
WHEELS = AQUI / "wheels"
VENV = AQUI / ".venv"

PY_MIN = (3, 9)
PY_MAX = (3, 12)          # torch 2.5.1 nao publica roda para 3.13

TORCH = "torch==2.5.1"
INDICE_GPU = "https://download.pytorch.org/whl/cu118"
INDICE_CPU = "https://download.pytorch.org/whl/cpu"

BASE = ["numpy==2.1.3", "pandas==2.2.3"]
EXTRAS_TFT = ["lightning==2.4.0", "pytorch-forecasting==1.1.1"]
EXTRAS_KERAS = ["tensorflow-cpu==2.18.0"]

# espaco necessario, em GB: download mais descompactacao
ESPACO = {"gpu": 7.0, "cpu": 1.5, "extras": 2.0}


# --------------------------------------------------------------- utilidades


def titulo(texto):
    print()
    print("-" * 66)
    print(f"  {texto}")
    print("-" * 66)


def python_do_venv():
    if os.name == "nt":
        return VENV / "Scripts" / "python.exe"
    return VENV / "bin" / "python"


def rodar(cmd, simular, obrigatorio=True):
    mostrar = " ".join(str(c) for c in cmd)
    if simular:
        print(f"  [simulado] {mostrar}")
        return 0
    print(f"  $ {mostrar}")
    codigo = subprocess.call([str(c) for c in cmd])
    if codigo != 0 and obrigatorio:
        print(f"\n  FALHOU (codigo {codigo}): {mostrar}")
        raise SystemExit(codigo)
    return codigo


def espaco_livre_gb(caminho):
    try:
        return shutil.disk_usage(str(caminho)).free / (1024 ** 3)
    except OSError:
        return None


def tem_nvidia():
    """nvidia-smi responde? E o teste mais honesto: driver instalado e placa viva."""
    caminho = shutil.which("nvidia-smi")
    if not caminho:
        return False, "nvidia-smi nao encontrado no PATH"
    try:
        saida = subprocess.run([caminho, "--query-gpu=name,driver_version",
                                "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError) as erro:
        return False, f"nvidia-smi falhou: {erro}"
    if saida.returncode != 0:
        return False, (saida.stderr or saida.stdout).strip()[:120]
    linha = saida.stdout.strip().splitlines()[0] if saida.stdout.strip() else "?"
    return True, linha


def conferir_python():
    versao = sys.version_info[:3]
    print(f"  python  : {platform.python_version()}  ({sys.executable})")
    print(f"  sistema : {platform.system()} {platform.release()} {platform.machine()}")
    if versao[:2] < PY_MIN:
        raise SystemExit(
            f"\n  Python {'.'.join(map(str, versao))} e antigo demais. "
            f"Precisa de {PY_MIN[0]}.{PY_MIN[1]} ou mais novo.")
    if versao[:2] > PY_MAX:
        raise SystemExit(
            f"\n  Python {'.'.join(map(str, versao))} e novo demais para o "
            f"torch 2.5.1, que so publica roda ate o {PY_MAX[0]}.{PY_MAX[1]}.\n"
            f"  Instale o Python 3.11 e rode este script com ele:\n"
            f'      py -3.11 instalar_dependencias.py')


# ------------------------------------------------------------------ etapas


def preparar_venv(simular, sem_venv):
    if sem_venv:
        print("  usando o Python atual, sem ambiente isolado")
        return [sys.executable]
    alvo = python_do_venv()
    if alvo.exists():
        print(f"  ambiente ja existe: {VENV}")
    else:
        titulo("Criando o ambiente isolado")
        if rodar([sys.executable, "-m", "venv", str(VENV)], simular,
                 obrigatorio=False) != 0:
            raise SystemExit(
                "\n  Nao consegui criar o ambiente isolado.\n"
                "  Causas comuns: disco cheio, pasta sem permissao de escrita,\n"
                "  ou Python instalado sem o modulo venv.\n"
                "  Para instalar no Python atual mesmo, use --sem-venv.")
        if simular:
            return [sys.executable]
    return [str(alvo)]


def instalar(py, pacotes, simular, indice=None, offline=False, obrigatorio=True):
    cmd = py + ["-m", "pip", "install", "--no-cache-dir"]
    if offline:
        cmd += ["--no-index", "--find-links", str(WHEELS)]
    elif indice:
        cmd += ["--index-url", indice]
    cmd += pacotes
    return rodar(cmd, simular, obrigatorio=obrigatorio)


def baixar(py, pacotes, simular, indice=None):
    if not simular:
        WHEELS.mkdir(exist_ok=True)
    cmd = py + ["-m", "pip", "download", "--dest", str(WHEELS)]
    if indice:
        cmd += ["--index-url", indice]
    cmd += pacotes
    return rodar(cmd, simular)


def conferir_instalacao(py, simular):
    titulo("Conferencia")
    if simular:
        print("  [simulado]")
        return
    codigo = r'''
import importlib, platform, sys
print(f"  python        {platform.python_version()}")
print(f"  executavel    {sys.executable}")
for nome, rotulo in (("numpy","numpy"), ("pandas","pandas"), ("torch","torch"),
                     ("lightning","lightning"),
                     ("pytorch_forecasting","pytorch-forecasting"),
                     ("tensorflow","tensorflow")):
    try:
        mod = importlib.import_module(nome)
        print(f"  {rotulo:20} {getattr(mod,'__version__','?')}")
    except Exception:
        print(f"  {rotulo:20} nao instalado")
try:
    import torch
    print(f"  cuda disponivel      {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  placa                {torch.cuda.get_device_name(0)}")
        cap = torch.cuda.get_device_capability(0)
        print(f"  capacidade           {cap[0]}.{cap[1]}")
        x = torch.randn(256, 256, device="cuda") @ torch.randn(256, 256, device="cuda")
        print(f"  multiplicacao na gpu ok ({float(x.sum()):.1f})")
except Exception as erro:
    print(f"  torch nao pode ser usado: {erro}")
'''
    subprocess.call(py + ["-c", codigo])


def gravar_relatorio(py, simular):
    if simular:
        return
    destino = AQUI / "ambiente.txt"
    codigo = ("import platform,sys,subprocess;"
              "print(platform.platform());print(platform.python_version());"
              "print(sys.executable)")
    try:
        info = subprocess.run(py + ["-c", codigo], capture_output=True, text=True)
        congelado = subprocess.run(py + ["-m", "pip", "freeze"],
                                   capture_output=True, text=True)
        destino.write_text(
            "# gerado por instalar_dependencias.py\n"
            + info.stdout + "\n" + congelado.stdout, encoding="utf-8")
        print(f"\n  relatorio em {destino.name}")
    except OSError:
        pass


# -------------------------------------------------------------------- main


def main():
    p = argparse.ArgumentParser(description="Instala as dependencias de treino.")
    grupo = p.add_mutually_exclusive_group()
    grupo.add_argument("--gpu", action="store_true", help="forca a roda CUDA 11.8")
    grupo.add_argument("--cpu", action="store_true", help="forca a roda de CPU")
    p.add_argument("--minimo", action="store_true",
                   help="so numpy, pandas e torch (BiLSTM/PyTorch)")
    p.add_argument("--sem-keras", action="store_true",
                   help="instala o TFT mas nao o TensorFlow")
    p.add_argument("--sem-venv", action="store_true",
                   help="instala no Python atual em vez de criar .venv")
    p.add_argument("--baixar", action="store_true",
                   help="so baixa as rodas para wheels/, nao instala")
    p.add_argument("--offline", action="store_true",
                   help="instala a partir de wheels/, sem internet")
    p.add_argument("--simular", action="store_true",
                   help="mostra os comandos sem executar")
    p.add_argument("--conferir", action="store_true",
                   help="so confere o que ja esta instalado")
    args = p.parse_args()

    print("=" * 66)
    print("  Dependencias do pacote de treino")
    print("=" * 66)
    conferir_python()

    if args.conferir:
        alvo = python_do_venv()
        py = [str(alvo)] if alvo.exists() else [sys.executable]
        conferir_instalacao(py, False)
        return

    # --- placa ------------------------------------------------------------
    tem, detalhe = tem_nvidia()
    print(f"  nvidia  : {detalhe}")
    if args.gpu:
        usar_gpu = True
    elif args.cpu:
        usar_gpu = False
    else:
        usar_gpu = tem
    indice = INDICE_GPU if usar_gpu else INDICE_CPU
    print(f"  torch   : {'CUDA 11.8' if usar_gpu else 'somente CPU'}  ({indice})")
    if usar_gpu and not tem and not args.simular:
        print("  aviso: pedi CUDA mas nao achei placa. O torch instala e cai para CPU.")

    # --- espaco -----------------------------------------------------------
    precisa = ESPACO["gpu"] if usar_gpu else ESPACO["cpu"]
    if not args.minimo:
        precisa += ESPACO["extras"]
    livre = espaco_livre_gb(AQUI)
    if livre is not None:
        print(f"  disco   : {livre:.1f} GB livres, precisa de ~{precisa:.1f} GB")
        if livre < precisa and not args.simular:
            print()
            print(f"  Espaco insuficiente. Libere pelo menos "
                  f"{precisa - livre:.1f} GB e rode de novo.")
            print("  Alternativas: --minimo (so BiLSTM), ou --cpu (roda 10x menor).")
            raise SystemExit(1)

    pacotes_extras = [] if args.minimo else (
        EXTRAS_TFT if args.sem_keras else EXTRAS_TFT + EXTRAS_KERAS)

    # --- so baixar --------------------------------------------------------
    if args.baixar:
        titulo(f"Baixando para {WHEELS}")
        py = [sys.executable]
        baixar(py, BASE, args.simular)
        baixar(py, [TORCH], args.simular, indice)
        if pacotes_extras:
            baixar(py, pacotes_extras, args.simular)
        if not args.simular:
            arquivos = sorted(WHEELS.glob("*"))
            total = sum(f.stat().st_size for f in arquivos) / 1e6
            print(f"\n  {len(arquivos)} arquivo(s), {total:.0f} MB em {WHEELS}")
            print("  Copie a pasta wheels/ junto com o pacote e use --offline la.")
        return

    # --- instalar ---------------------------------------------------------
    if args.offline and not (WHEELS.is_dir() and any(WHEELS.glob("*"))):
        raise SystemExit(
            f"\n  --offline precisa da pasta {WHEELS} com as rodas dentro.\n"
            "  Numa maquina com internet, rode antes:\n"
            "      python instalar_dependencias.py --baixar\n"
            "  e copie a pasta wheels/ para ca.")

    py = preparar_venv(args.simular, args.sem_venv)

    titulo("Atualizando o pip")
    instalar(py, ["--upgrade", "pip"], args.simular, obrigatorio=False)

    if args.offline:
        titulo("Instalando a partir de wheels/ (sem internet)")
        instalar(py, BASE + [TORCH] + pacotes_extras, args.simular, offline=True)
    else:
        titulo("numpy e pandas")
        instalar(py, BASE, args.simular)

        titulo(f"torch ({'CUDA 11.8' if usar_gpu else 'CPU'})")
        instalar(py, [TORCH], args.simular, indice)

        if pacotes_extras:
            titulo("TFT" + ("" if args.sem_keras else " e TensorFlow"))
            # nao obrigatorio: o BiLSTM/PyTorch continua utilizavel sem isso
            instalar(py, pacotes_extras, args.simular, obrigatorio=False)

    conferir_instalacao(py, args.simular)
    gravar_relatorio(py, args.simular)

    if not args.simular:
        print()
        print("  Pronto. Se ainda nao definiu a letra desta maquina, rode INSTALAR.bat")
        print("  ou crie um maquina.txt com uma letra dentro (A, B, C...).")


if __name__ == "__main__":
    main()
