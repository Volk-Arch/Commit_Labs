@echo off
rem goldlab lab launcher for Windows. First run: creates .venv and installs numpy+scipy (needs internet once).
chcp 65001 >nul
cd /d "%~dp0"
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY (where python >nul 2>nul && set "PY=python")
if not defined PY (
  echo [goldlab] Python 3 not found. Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH", then run this file again.
  pause & exit /b 1
)
%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)"
if errorlevel 1 (
  echo [goldlab] Python 3.9 or newer is needed.
  pause & exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo [goldlab] first run: creating .venv and installing numpy, scipy ...
  %PY% -m venv .venv
  if errorlevel 1 ( echo [goldlab] could not create .venv & pause & exit /b 1 )
  ".venv\Scripts\python.exe" -m pip install -q --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -q -r requirements.txt
  if errorlevel 1 ( echo [goldlab] pip install failed - check internet connection & pause & exit /b 1 )
)
".venv\Scripts\python.exe" -m goldlab --check
if errorlevel 1 ( pause & exit /b 1 )
echo [goldlab] starting... the browser opens by itself (stop: close this window or Ctrl+C)
".venv\Scripts\python.exe" -m goldlab %*
pause
