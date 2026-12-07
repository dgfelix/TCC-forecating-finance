@echo off
setlocal
set "AQUI=%~dp0"
title Pacote de treino - execucao

set "PY=%AQUI%.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Ambiente nao instalado. Rode INSTALAR.bat primeiro.
  pause
  exit /b 1
)

set "MAQ="
if exist "%AQUI%maquina.txt" set /p MAQ=<"%AQUI%maquina.txt"
if "%MAQ%"=="" (
  echo Falta a letra desta maquina. Rode INSTALAR.bat.
  pause
  exit /b 1
)

if not exist "%AQUI%dados\Moedas" (
  echo Nao achei os dados em: %AQUI%dados\Moedas
  echo Monte o pacote com MONTAR.bat antes de copiar para esta maquina.
  pause
  exit /b 1
)

set "FILA=%~1"
if "%FILA%"=="" set "FILA=%AQUI%rodadas\fila.txt"
if not exist "%FILA%" (
  echo Fila nao encontrada: %FILA%
  pause
  exit /b 1
)

echo ===============================================================
echo   maquina : %MAQ%
echo   fila    : %FILA%
echo   saida   : %AQUI%treinos
echo ===============================================================
echo.

for /f "usebackq eol=# tokens=1,* delims= " %%A in ("%FILA%") do call :rodar "%%A" "%%B"

echo.
echo Fila terminada. Os resultados estao em treinos\
pause
exit /b 0

:rodar
set "SCRIPT="
if /i "%~1"=="bilstm_torch" set "SCRIPT=1_bilstm_torch.py"
if /i "%~1"=="bilstm_keras" set "SCRIPT=2_bilstm_keras.py"
if /i "%~1"=="tft"          set "SCRIPT=1_tft.py"
if not defined SCRIPT (
  echo [pulado] modelo desconhecido: %~1
  exit /b 0
)
echo.
echo ---------------------------------------------------------------
echo  %~1 %~2
echo ---------------------------------------------------------------
"%PY%" "%AQUI%scripts\%SCRIPT%" --raiz "%AQUI%dados" --maquina %MAQ% --saida "%AQUI%treinos" --forcar --salvar-previsoes --no-salvar-modelo %~2
if errorlevel 1 echo [ERRO] essa rodada falhou; seguindo para a proxima.
exit /b 0
