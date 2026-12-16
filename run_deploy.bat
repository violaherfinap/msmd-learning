@echo off
REM Jalankan prototipe MSMD di lokal tanpa Docker.
REM Prasyarat: requirements-deploy.txt terpasang di .venv-deploy atau .venv-baseline.

cd /d "%~dp0"
if not exist "training_outputs\checkpoints_full\T1-C1_seed42-full\best.pt" (
  echo [ERROR] Checkpoint belum ada di training_outputs\checkpoints_full
  exit /b 1
)

set "PY=.venv-deploy\Scripts\python.exe"
if not exist "%PY%" set "PY=.venv-baseline\Scripts\python.exe"
if not exist "%PY%" (
  echo [ERROR] Virtualenv belum ada. Jalankan langkah requirements di deploy\README.md.
  exit /b 1
)

start "" http://localhost:8000
"%PY%" -m uvicorn deploy.app.main:app --host 127.0.0.1 --port 8000
