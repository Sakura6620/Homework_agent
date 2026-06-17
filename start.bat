@echo off
setlocal EnableDelayedExpansion

echo ============================================
echo   AI Homework Grading System - Launcher
echo ============================================
echo.

REM Step 1: cd to script directory
cd /d "%~dp0"
echo [1/7] Working dir: %CD%

REM Step 2: kill previous PID from .app.pid (verified python.exe only)
echo [2/7] Checking .app.pid for previous instance ...
if exist ".app.pid" (
    set /p OLD_PID=<.app.pid
    if defined OLD_PID (
        tasklist /FI "PID eq !OLD_PID!" /FO CSV 2>nul | findstr /I "python" >nul
        if not errorlevel 1 (
            echo       Found previous python PID=!OLD_PID!, killing ...
            taskkill /F /PID !OLD_PID! /T >nul 2>&1
        ) else (
            echo       PID=!OLD_PID! not python or gone, skipping.
        )
    )
    del .app.pid >nul 2>&1
) else (
    echo       No .app.pid found.
)

REM Step 3: scan port 7860 in a loop to kill any survivor
echo [3/7] Scanning port 7860 for survivors ...
set "TRIES=0"
:CLEANUP_LOOP
set "PID_ON_PORT="
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":7860" ^| findstr "LISTENING"') do (
    set "PID_ON_PORT=%%a"
)
if defined PID_ON_PORT (
    set /a TRIES+=1
    if !TRIES! GTR 5 (
        echo       ERROR: Could not free port 7860 after 5 attempts.
        echo       PID !PID_ON_PORT! is still holding it.
        echo       Please open Task Manager and end PID !PID_ON_PORT! manually,
        echo       or reboot your machine. Then re-run start.bat.
        pause
        exit /b 1
    )
    echo       Attempt !TRIES!: killing PID !PID_ON_PORT! on port 7860 ...
    taskkill /F /PID !PID_ON_PORT! /T >nul 2>&1
    timeout /t 2 /nobreak >nul
    goto CLEANUP_LOOP
)
echo       Port 7860 is free.

REM Step 4: paranoid double-check
echo [4/7] Double-checking port 7860 ...
netstat -ano | findstr ":7860" | findstr "LISTENING" >nul
if not errorlevel 1 (
    echo       ERROR: Port 7860 reappeared after cleanup. Aborting.
    pause
    exit /b 1
)
echo       Confirmed free.

REM Step 5: env vars
echo [5/7] Setting env vars ...
set "SSL_CERT_FILE="
set "PYTHONIOENCODING=utf-8"
set "GRADIO_ANALYTICS_ENABLED=false"

REM Step 6: activate conda env
echo [6/7] Activating conda env ai_agent_work ...
if not exist "F:\miniconda\Scripts\activate.bat" (
    echo       ERROR: F:\miniconda\Scripts\activate.bat not found.
    echo       Please run manually:
    echo         conda activate ai_agent_work
    echo         cd /d %~dp0
    echo         python app.py
    pause
    exit /b 1
)
call F:\miniconda\Scripts\activate.bat ai_agent_work
if errorlevel 1 (
    echo       ERROR: conda activate failed.
    pause
    exit /b 1
)
echo       Active env: %CONDA_DEFAULT_ENV%

REM Step 7: launch app.py
echo [7/7] Launching app.py ...
start "" cmd /c "timeout /t 5 /nobreak >nul && start http://localhost:7860"
echo.
echo --------- python app.py output ---------
python -W ignore app.py
echo ----------------------------------------

REM cleanup pid file on exit (in case app.py crashed before atexit ran)
if exist ".app.pid" del .app.pid >nul 2>&1

echo.
echo App exited. Press any key to close.
pause >nul
