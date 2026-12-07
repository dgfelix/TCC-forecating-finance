@echo off
setlocal
set "AQUI=%~dp0"
title Pacote de treino - montagem

if "%~2"=="" (
  echo Uso:  MONTAR.bat "caminho\da\pasta\Dados"  "destino\Pacote_Treino"
  echo.
  echo Exemplo:
  echo   MONTAR.bat "C:\Users\Administrator\Desktop\UTF\TCC e IC\Processo\Dados" "E:\Pacote_Treino"
  echo.
  echo O destino pode ser um pendrive. Nada e gravado no disco atual
  echo alem do que ja esta nesta pasta.
  pause
  exit /b 1
)

set "ORIGEM=%~1"
set "DESTINO=%~2"

if not exist "%ORIGEM%\Moedas" (
  echo Nao achei "%ORIGEM%\Moedas".
  pause
  exit /b 1
)

echo Copiando os scripts e a documentacao...
robocopy "%AQUI%." "%DESTINO%" /E /XD ".venv" "treinos" "__pycache__" "dados" "_to_delete" /NFL /NDL /NJH /NJS /NP >nul

echo Copiando os dados tratados (D1 e H1)...
for %%T in (1d 1h) do (
  for %%C in (_02_base _03_tecnico) do (
    echo   %%T\%%C
    robocopy "%ORIGEM%\Moedas\%%T\%%C" "%DESTINO%\dados\Moedas\%%T\%%C" /E /NFL /NDL /NJH /NJS /NP >nul
  )
)

if not exist "%DESTINO%\treinos" mkdir "%DESTINO%\treinos"
if exist "%DESTINO%\maquina.txt" del "%DESTINO%\maquina.txt"

echo.
echo Pronto. Pacote montado em: %DESTINO%
echo Na outra maquina: INSTALAR.bat, depois RODAR.bat
pause
exit /b 0
