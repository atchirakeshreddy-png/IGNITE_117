@echo off
title FIXORA - Run Automated Tests
cd /d "%~dp0"
python -m unittest discover -s tests -v
pause
