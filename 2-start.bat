@echo off
rem Starts the app. Double-click it each time you want to use the app.
setlocal
cd /d "%~dp0"
title Fernhill app - close this window to stop
if not exist "data\index\vectors.npy" goto no_setup
echo.
echo Starting. Wait for "Application startup complete", then open:
echo.
echo     http://localhost:8000
echo.
echo Keep this window open. Close it to stop the app.
echo.
".venv\Scripts\python.exe" -m uvicorn app.main:app --port 8000
echo.
echo The app stopped. If you did not stop it, take a screenshot of this window.
pause
exit /b

:no_setup
echo.
echo Setup is not finished. Double-click 1-setup first.
echo.
pause
