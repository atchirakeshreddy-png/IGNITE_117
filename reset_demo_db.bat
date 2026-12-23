@echo off
title FIXORA - Reset Demo Database
cd /d "%~dp0"
echo.
echo WARNING: This resets the FIXORA SQLite database back to the 520 synthetic demo records.
python -m backend.seed --reset
pause
