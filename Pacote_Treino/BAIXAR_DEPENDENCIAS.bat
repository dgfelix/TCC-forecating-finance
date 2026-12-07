@echo off
setlocal
set "AQUI=%~dp0"
title Pacote de treino - baixar dependencias

echo ===============================================================
echo   Baixa as dependencias para a pasta wheels\
echo.
echo   Use isto numa maquina COM internet. Depois copie o pacote
echo   inteiro (com a pasta wheels\) para as maquinas sem internet
echo   e rode la:  INSTALAR.bat --offline
echo ===============================================================
echo.

set "PYBASE="
py -3.11 --version >nul 2>&1
if %errorlevel%==0 ( set "PYBASE=py -3.11" & goto temPython )
py -3.12 --version >nul 2>&1
if %errorlevel%==0 ( set "PYBASE=py -3.12" & goto temPython )
python --version >nul 2>&1
if %errorlevel%==0 ( set "PYBASE=python" & goto temPython )
echo Nao encontrei Python nesta maquina.
pause
exit /b 1

:temPython
echo As maquinas de destino tem placa NVIDIA?
echo   1) sim  - baixa o torch com CUDA 11.8 (2,7 GB)
echo   2) nao  - baixa o torch de CPU (200 MB)
set "GPU="
set /p GPU=  Escolha [1/2]: 
if "%GPU%"=="1" (set "ALVO=--gpu") else (set "ALVO=--cpu")

%PYBASE% "%AQUI%instalar_dependencias.py" --baixar %ALVO%
echo.
pause
exit /b 0
