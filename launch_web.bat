@echo off
setlocal
cd /d "%~dp0"
set "CUDA_VISIBLE_DEVICES="
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONUTF8=1"

if defined PAPER_AI_PYTHON (
    set "PY_CMD=%PAPER_AI_PYTHON%"
) else if exist ".venv\Scripts\python.exe" (
    set "PY_CMD=.venv\Scripts\python.exe"
) else (
    set "PY_CMD=python"
)

if "%~1"=="" goto dashboard
"%PY_CMD%" -B -m paper_ai_detector %*
exit /b %ERRORLEVEL%

:dashboard
echo Starting HoloCadence-1D Paper AI Detector v2.2.0 Web UI at http://127.0.0.1:8765/
"%PY_CMD%" -B -m paper_ai_detector serve --host 127.0.0.1 --port 8765
exit /b %ERRORLEVEL%
