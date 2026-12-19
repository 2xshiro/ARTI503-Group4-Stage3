@echo off
cd /d "%~dp0"
title ARTI 503 Project Stage 3 - parallel pipeline test
echo ARTI 503 Project Stage 3 parallel pipeline test (Group 4)
echo.
set /p NAME=Type your full name and press Enter:
set PYTHONIOENCODING=utf-8
set PY=
where py >nul 2>&1 && set PY=py -3
if "%PY%"=="" (where python >nul 2>&1 && set PY=python)
if "%PY%"=="" (echo Python was not found. Install Python 3 from python.org and try again. & pause & exit /b)
echo Checking packages...
%PY% -c "import pandas, sklearn, threadpoolctl, psutil" >nul 2>&1 || %PY% -m pip install --user -r requirements.txt
echo.
echo Running the test (about 20 to 60 minutes, it stops by itself after 90 minutes at most).
echo Keep the PC plugged in and do not use it until it finishes.
echo.
%PY% run_stage3.py --member "%NAME%"
echo.
echo Done. Send the three files in the "results" folder to Faris.
pause
