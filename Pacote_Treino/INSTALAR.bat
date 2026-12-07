@echo off
setlocal
set "AQUI=%~dp0"
title Pacote de treino - instalacao

echo ===============================================================
echo   Instalacao do ambiente de treino
echo ===============================================================
echo.

rem Acha um Python. Pode receber o caminho como 1o argumento:
rem     INSTALAR.bat "C:\caminho\python.exe"
set "PYBASE="
if not "%~1"=="" (
  if exist "%~1" (
    set "PYBASE=%~1"
    shift
  )
)
if not "%PYBASE%"=="" goto temPython

py -3.11 --version >nul 2>&1
if %errorlevel%==0 ( set "PYBASE=py -3.11" & goto temPython )
py -3.12 --version >nul 2>&1
if %errorlevel%==0 ( set "PYBASE=py -3.12" & goto temPython )
py -3.10 --version >nul 2>&1
if %errorlevel%==0 ( set "PYBASE=py -3.10" & goto temPython )
python --version >nul 2>&1
if %errorlevel%==0 ( set "PYBASE=python" & goto temPython )

echo Nao encontrei Python nesta maquina.
echo Instale o Python 3.11 ou rode:  INSTALAR.bat "C:\caminho\python.exe"
pause
exit /b 1

:temPython
echo Python base: %PYBASE%
echo.

rem Todo o trabalho esta no script Python. Os argumentos extras passam direto:
rem     INSTALAR.bat --minimo
rem     INSTALAR.bat --cpu
rem     INSTALAR.bat --offline
rem     INSTALAR.bat --simular
%PYBASE% "%AQUI%instalar_dependencias.py" %1 %2 %3 %4 %5
if errorlevel 1 (
  echo.
  echo A instalacao nao terminou. Leia a mensagem acima.
  pause
  exit /b 1
)

echo.
echo ---------------------------------------------------------------
echo   Letra desta maquina (A, B, C...). Entra como prefixo do ID de
echo   cada treino, para que duas maquinas nao gerem o mesmo numero.
echo ---------------------------------------------------------------
set "MAQ="
if exist "%AQUI%maquina.txt" (
  set /p MAQATUAL=<"%AQUI%maquina.txt"
  echo   ja definida: %MAQATUAL%   ^(Enter mantem^)
)
set /p MAQ=  Letra: 
if "%MAQ%"=="" if not "%MAQATUAL%"=="" set "MAQ=%MAQATUAL%"
if "%MAQ%"=="" set "MAQ=A"
> "%AQUI%maquina.txt" echo %MAQ%

echo.
echo Pronto. Maquina %MAQ%. Agora rode RODAR.bat
pause
exit /b 0
