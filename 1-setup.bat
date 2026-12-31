@echo off
rem Installs everything inside this folder. Double-click it once.
setlocal
cd /d "%~dp0"
title Fernhill setup
echo.
echo Installing into: "%cd%"
if /i "%~d0"=="C:" goto on_c
if not exist "app\mcp_server.py" goto not_extracted

rem Temporary files go here too, not to drive C.
if not exist ".tmp" mkdir ".tmp"
set "TEMP=%~dp0.tmp"
set "TMP=%~dp0.tmp"
set "PIP_NO_CACHE_DIR=1"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "PY=.venv\Scripts\python.exe"

echo.
echo Step 1 of 4: preparing Python
if not exist "%PY%" goto make_env
"%PY%" -m pip --version >nul 2>&1
if not errorlevel 1 goto packages
rem An earlier try stopped halfway, so start this step again.
rmdir /s /q ".venv"

:make_env
python -c "import sys; sys.exit(sys.version_info < (3, 12))"
if errorlevel 1 goto no_python
python -m venv .venv
if errorlevel 1 goto failed

:packages
echo.
echo Step 2 of 4: installing packages. This can take several minutes.
"%PY%" -m pip install -r requirements-dev.txt
if errorlevel 1 goto failed

echo.
echo Step 3 of 4: downloading the search models, about 225 MB
"%PY%" -m scripts.download_models
if errorlevel 1 goto failed

echo.
echo Step 4 of 4: reading the shop documents
"%PY%" -m app.ingest
if errorlevel 1 goto failed

if not exist ".env" copy ".env.example" ".env" >nul
rmdir /s /q ".tmp" 2>nul
echo.
echo ============================================
echo  SETUP FINISHED. Now double-click 2-start
echo ============================================
goto end

:on_c
echo.
echo This folder is on drive C. Move it to drive D, then run this again.
goto end

:not_extracted
echo.
echo Some project files are missing. Right-click the zip, choose Extract All,
echo then run 1-setup from the extracted folder.
goto end

:no_python
echo.
echo Python 3.12 or later was not found. Install it from python.org and tick
echo "Add python.exe to PATH". Then run this again.
goto end

:failed
echo.
echo ============================================
echo  SETUP STOPPED. Take a screenshot of this window.
echo  It is safe to run 1-setup again.
echo ============================================

:end
echo.
pause
