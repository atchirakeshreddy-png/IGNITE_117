@echo off
title FIXORA - AI Civic Complaint Platform
cd /d "%~dp0"
echo Starting FIXORA (Vizianagaram, AP)...
where python >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Python 3 is not installed or not in PATH.
    pause
    exit /b 1
)
python run_fixora.py
pause
