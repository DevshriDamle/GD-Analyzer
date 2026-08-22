@echo off
REM GD Analyzer launcher (Windows).
REM Creates the virtualenv on first run, installs dependencies, then starts the
REM app. Safe to run every time -- the slow steps are skipped once done.

setlocal
cd /d "%~dp0"

set "VENV=.venv"
set "PY=%VENV%\Scripts\python.exe"
set "STAMP=%VENV%\.deps-installed"

REM ---- Python ---------------------------------------------------------------
where python >nul 2>&1
if errorlevel 1 (
    echo [X] Python is not on your PATH.
    echo     Install Python 3.10-3.12 from https://www.python.org/downloads/
    echo     and tick "Add python.exe to PATH" during setup.
    goto :fail
)

REM ---- ffmpeg ---------------------------------------------------------------
where ffmpeg >nul 2>&1
if errorlevel 1 (
    echo [X] ffmpeg is not on your PATH. Every upload is decoded with it.
    echo     Install it with:  winget install Gyan.FFmpeg
    echo     then open a NEW terminal so the PATH change takes effect.
    goto :fail
)

REM ---- virtualenv -----------------------------------------------------------
if not exist "%PY%" (
    echo [1/3] Creating virtual environment in %VENV% ...
    python -m venv "%VENV%" || goto :fail
) else (
    echo [1/3] Virtual environment present.
)

REM ---- dependencies ---------------------------------------------------------
REM The stamp file avoids a slow pip resolve on every launch. Delete .venv or
REM the stamp to force a reinstall after changing requirements.txt.
if not exist "%STAMP%" (
    echo [2/3] Installing dependencies. First run downloads ~500 MB, please wait.
    "%PY%" -m pip install --upgrade pip --quiet
    "%PY%" -m pip install -r requirements.txt || goto :fail
    echo installed> "%STAMP%"
) else (
    echo [2/3] Dependencies already installed.
)

REM ---- env file -------------------------------------------------------------
if not exist ".env" (
    copy /y ".env.example" ".env" >nul
    echo.
    echo     Created .env from the template. You can paste your keys into it,
    echo     or just type them into the app sidebar -- either works.
    echo.
)

echo [3/3] Starting GD Analyzer at http://localhost:8501
echo       Press Ctrl+C in this window to stop.
echo.
"%PY%" -m streamlit run app.py
goto :eof

:fail
echo.
echo Setup failed -- see the message above.
exit /b 1
