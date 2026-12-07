"""Gera o token.json do Google Drive. Roda UMA vez, na sua maquina.

Por que nao conta de servico: uma conta de servico nao tem cota de
armazenamento propria. Ela consegue escrever numa pasta compartilhada de um
Drive corporativo (Shared Drive), mas num Google Drive pessoal o upload falha
com storageQuotaExceeded. Para conta pessoal, o caminho que funciona e este:
autorizar com o seu proprio usuario e guardar o token.

Passo a passo:

 1. console.cloud.google.com -> novo projeto
 2. "APIs e servicos" -> ativar a Google Drive API
 3. "Credenciais" -> criar credencial -> ID do cliente OAuth -> Aplicativo para
    computador -> baixar o JSON como client_secret.json
 4. pip install google-auth-oauthlib google-api-python-client
 5. python autorizar_drive.py client_secret.json
 6. abre o navegador, voce autoriza, e aparece token.json ao lado
 7. no Drive, crie a pasta que vai receber tudo e copie o ID dela da URL
    (drive.google.com/drive/folders/ESTE_PEDACO)
 8. ponha o ID em GDRIVE_PASTA_ID no .env e monte token.json em /credenciais
"""
import sys
from pathlib import Path

from google_auth_oauthlib.flow import InstalledAppFlow

ESCOPO = ["https://www.googleapis.com/auth/drive"]


def main():
    if len(sys.argv) < 2:
        sys.exit("uso: python autorizar_drive.py client_secret.json [token.json]")
    cliente = sys.argv[1]
    saida = Path(sys.argv[2] if len(sys.argv) > 2 else "token.json")

    fluxo = InstalledAppFlow.from_client_secrets_file(cliente, ESCOPO)
    cred = fluxo.run_local_server(port=0)
    saida.write_text(cred.to_json(), encoding="utf-8")
    print(f"token gravado em {saida.resolve()}")
    print("monte esse arquivo no container em /credenciais/token.json")


if __name__ == "__main__":
    main()
