@echo off
setlocal
cd /d "%~dp0"
title Hunyuan3D 1-Click Launcher
set TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
set PYTORCH_ALLOC_CONF=expandable_segments:True
if exist "venv\Scripts\activate.bat" call "venv\Scripts\activate.bat"

python patch_hunyuan.py
if errorlevel 1 (
    echo Patch step failed.
    if "%~1"=="" pause
    exit /b 1
)

if not "%~1"=="" (
    if "%~1"=="1" set "ARGS=--disable_tex" & goto run
    if "%~1"=="2" set "ARGS=--disable_tex --low_vram_mode" & goto run
    if "%~1"=="3" set "ARGS=--low_vram_mode" & goto run
    if "%~1"=="4" set "ARGS=" & goto run
    echo Invalid argument "%~1". Use 1, 2, 3, or 4.
    exit /b 1
)

echo.
echo ===== Select your GPU VRAM =====
echo  [1] 12 GB or less: shape only
echo  [2] 12 GB or less: shape only + low-VRAM mode
echo  [3] 16 GB: shape + texture, low-VRAM mode
echo  [4] 24 GB or more: shape + texture, full
echo  [Q] Quit
choice /c 1234Q /n /m "Choice: "

if errorlevel 5 exit /b 0
if errorlevel 4 set "ARGS=" & goto run
if errorlevel 3 set "ARGS=--low_vram_mode" & goto run
if errorlevel 2 set "ARGS=--disable_tex --low_vram_mode" & goto run
if errorlevel 1 set "ARGS=--disable_tex" & goto run

:run
echo Starting: python gradio_app.py %ARGS%
echo Open http://localhost:8080 when "Uvicorn running" appears.
python gradio_app.py %ARGS%
echo Exit code: %errorlevel%
if "%~1"=="" pause