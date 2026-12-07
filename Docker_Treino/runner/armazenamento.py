"""Onde os dados entram e os resultados saem.

Tres back-ends atras da mesma interface. Trocar de um para outro e mudar uma
variavel de ambiente; nenhuma outra parte do runner sabe qual esta em uso.

    ARMAZENAMENTO=local    pasta montada no container (teste e bind mount)
    ARMAZENAMENTO=r2       Cloudflare R2, protocolo S3
    ARMAZENAMENTO=gdrive   Google Drive

Chave e sempre um caminho com barra, estilo "treinos/bilstm_torch/ab12/resumo.txt".
O back-end do Drive nao tem pastas de verdade: ele troca "/" por "__" e guarda
tudo plano numa pasta so. Isso e proposital, porque listar por prefixo no Drive
com pastas aninhadas e lento e paginado.
"""
import io
import os
import shutil
from pathlib import Path


class ErroArmazenamento(RuntimeError):
    pass


# ----------------------------------------------------------------- local


class Local:
    nome = "local"

    def __init__(self, raiz):
        self.raiz = Path(raiz)
        self.raiz.mkdir(parents=True, exist_ok=True)

    def _caminho(self, chave):
        destino = (self.raiz / chave).resolve()
        if not str(destino).startswith(str(self.raiz.resolve())):
            raise ErroArmazenamento(f"chave sai da raiz: {chave}")
        return destino

    def listar(self, prefixo=""):
        alvo = self.raiz / prefixo
        base = alvo if alvo.is_dir() else self.raiz
        return sorted(str(p.relative_to(self.raiz)).replace(os.sep, "/")
                      for p in base.rglob("*")
                      if p.is_file() and str(p.relative_to(self.raiz)).replace(os.sep, "/").startswith(prefixo))

    def existe(self, chave):
        return self._caminho(chave).is_file()

    def baixar(self, chave, destino):
        origem = self._caminho(chave)
        if not origem.is_file():
            return False
        Path(destino).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(origem, destino)
        return True

    def subir(self, origem, chave):
        destino = self._caminho(chave)
        destino.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(origem, destino)

    def ler_texto(self, chave):
        alvo = self._caminho(chave)
        return alvo.read_text(encoding="utf-8") if alvo.is_file() else None

    def escrever_texto(self, chave, texto):
        destino = self._caminho(chave)
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_text(texto, encoding="utf-8")


# -------------------------------------------------------------------- r2


class R2:
    nome = "r2"

    def __init__(self, conta, chave_id, segredo, balde, endpoint=None):
        import boto3
        from botocore.config import Config

        self.balde = balde
        url = endpoint or f"https://{conta}.r2.cloudflarestorage.com"
        self.s3 = boto3.client(
            "s3",
            endpoint_url=url,
            aws_access_key_id=chave_id,
            aws_secret_access_key=segredo,
            region_name="auto",
            config=Config(retries={"max_attempts": 5, "mode": "standard"}),
        )

    def listar(self, prefixo=""):
        chaves, token = [], None
        while True:
            extra = {"ContinuationToken": token} if token else {}
            r = self.s3.list_objects_v2(Bucket=self.balde, Prefix=prefixo, **extra)
            chaves.extend(o["Key"] for o in r.get("Contents", []))
            if not r.get("IsTruncated"):
                return sorted(chaves)
            token = r.get("NextContinuationToken")

    def existe(self, chave):
        from botocore.exceptions import ClientError
        try:
            self.s3.head_object(Bucket=self.balde, Key=chave)
            return True
        except ClientError:
            return False

    def baixar(self, chave, destino):
        from botocore.exceptions import ClientError
        Path(destino).parent.mkdir(parents=True, exist_ok=True)
        try:
            self.s3.download_file(self.balde, chave, str(destino))
            return True
        except ClientError:
            return False

    def subir(self, origem, chave):
        self.s3.upload_file(str(origem), self.balde, chave)

    def ler_texto(self, chave):
        from botocore.exceptions import ClientError
        try:
            r = self.s3.get_object(Bucket=self.balde, Key=chave)
            return r["Body"].read().decode("utf-8")
        except ClientError:
            return None

    def escrever_texto(self, chave, texto):
        self.s3.put_object(Bucket=self.balde, Key=chave,
                           Body=texto.encode("utf-8"),
                           ContentType="text/plain; charset=utf-8")


# ---------------------------------------------------------------- gdrive


def _achatar(chave):
    return chave.replace("/", "__")


def _desachatar(nome):
    return nome.replace("__", "/")


class Drive:
    nome = "gdrive"

    def __init__(self, pasta_id, token=None, cliente=None, conta_servico=None):
        from google.oauth2.credentials import Credentials
        from googleapiclient.discovery import build

        escopo = ["https://www.googleapis.com/auth/drive"]
        if conta_servico:
            from google.oauth2 import service_account
            cred = service_account.Credentials.from_service_account_file(
                conta_servico, scopes=escopo)
        else:
            if not token or not Path(token).is_file():
                raise ErroArmazenamento(
                    f"token do Drive nao encontrado: {token}\n"
                    "Rode runner/autorizar_drive.py uma vez para gerar.")
            cred = Credentials.from_authorized_user_file(token, escopo)
            if cred.expired and cred.refresh_token:
                from google.auth.transport.requests import Request
                cred.refresh(Request())
                Path(token).write_text(cred.to_json(), encoding="utf-8")

        self.api = build("drive", "v3", credentials=cred, cache_discovery=False)
        self.pasta = pasta_id
        self._indice = None

    def _mapa(self, recarregar=False):
        """nome achatado -> id do arquivo. Uma listagem so, reusada."""
        if self._indice is not None and not recarregar:
            return self._indice
        mapa, token = {}, None
        while True:
            r = self.api.files().list(
                q=f"'{self.pasta}' in parents and trashed=false",
                fields="nextPageToken, files(id, name)",
                pageSize=1000, pageToken=token,
                supportsAllDrives=True, includeItemsFromAllDrives=True,
            ).execute()
            for f in r.get("files", []):
                mapa[f["name"]] = f["id"]
            token = r.get("nextPageToken")
            if not token:
                break
        self._indice = mapa
        return mapa

    def listar(self, prefixo=""):
        return sorted(_desachatar(n) for n in self._mapa(recarregar=True)
                      if _desachatar(n).startswith(prefixo))

    def existe(self, chave):
        return _achatar(chave) in self._mapa()

    def baixar(self, chave, destino):
        from googleapiclient.http import MediaIoBaseDownload
        ident = self._mapa().get(_achatar(chave))
        if not ident:
            return False
        Path(destino).parent.mkdir(parents=True, exist_ok=True)
        pedido = self.api.files().get_media(fileId=ident, supportsAllDrives=True)
        with open(destino, "wb") as fh:
            baixador = MediaIoBaseDownload(fh, pedido)
            pronto = False
            while not pronto:
                _, pronto = baixador.next_chunk()
        return True

    def subir(self, origem, chave):
        from googleapiclient.http import MediaFileUpload
        nome = _achatar(chave)
        midia = MediaFileUpload(str(origem), resumable=True)
        ident = self._mapa().get(nome)
        if ident:
            # sobrescreve em vez de criar "arquivo (1)"
            self.api.files().update(fileId=ident, media_body=midia,
                                    supportsAllDrives=True).execute()
        else:
            novo = self.api.files().create(
                body={"name": nome, "parents": [self.pasta]},
                media_body=midia, fields="id", supportsAllDrives=True).execute()
            self._mapa()[nome] = novo["id"]

    def ler_texto(self, chave):
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            caminho = tmp.name
        try:
            if not self.baixar(chave, caminho):
                return None
            return Path(caminho).read_text(encoding="utf-8")
        finally:
            Path(caminho).unlink(missing_ok=True)

    def escrever_texto(self, chave, texto):
        import tempfile
        with tempfile.NamedTemporaryFile("w", delete=False, suffix=".txt",
                                         encoding="utf-8") as tmp:
            tmp.write(texto)
            caminho = tmp.name
        try:
            self.subir(caminho, chave)
        finally:
            Path(caminho).unlink(missing_ok=True)


# ------------------------------------------------------------------ fabrica


def abrir(tipo=None):
    tipo = (tipo or os.environ.get("ARMAZENAMENTO", "local")).strip().lower()

    if tipo == "local":
        return Local(os.environ.get("LOCAL_RAIZ", "/armazenamento"))

    if tipo == "r2":
        faltando = [v for v in ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID",
                                "R2_SECRET_ACCESS_KEY", "R2_BUCKET")
                    if not os.environ.get(v)]
        if faltando:
            raise ErroArmazenamento("faltam variaveis no .env: " + ", ".join(faltando))
        return R2(os.environ["R2_ACCOUNT_ID"], os.environ["R2_ACCESS_KEY_ID"],
                  os.environ["R2_SECRET_ACCESS_KEY"], os.environ["R2_BUCKET"],
                  os.environ.get("R2_ENDPOINT"))

    if tipo in ("gdrive", "drive", "google"):
        pasta = os.environ.get("GDRIVE_PASTA_ID")
        if not pasta:
            raise ErroArmazenamento("falta GDRIVE_PASTA_ID no .env")
        return Drive(pasta,
                     token=os.environ.get("GDRIVE_TOKEN", "/credenciais/token.json"),
                     conta_servico=os.environ.get("GDRIVE_CONTA_SERVICO") or None)

    raise ErroArmazenamento(f"ARMAZENAMENTO desconhecido: {tipo}")
