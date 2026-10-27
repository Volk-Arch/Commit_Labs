#!/bin/sh
# Лаборатория goldlab (macOS / Linux). Первый запуск: создаёт .venv и ставит numpy, scipy (нужен интернет один раз).
cd "$(dirname "$0")" || exit 1
PY=python3; command -v $PY >/dev/null 2>&1 || PY=python
if ! command -v $PY >/dev/null 2>&1; then echo "[goldlab] не найден Python 3 — установите с https://www.python.org/downloads/"; exit 1; fi
$PY -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)' || { echo "[goldlab] нужен Python 3.9 или новее"; exit 1; }
if [ ! -x .venv/bin/python ]; then
  echo "[goldlab] первый запуск: создаю .venv и ставлю numpy, scipy ..."
  $PY -m venv .venv || { echo "[goldlab] не получилось создать .venv (Debian/Ubuntu: sudo apt install python3-venv)"; exit 1; }
  .venv/bin/python -m pip install -q --upgrade pip
  .venv/bin/python -m pip install -q -r requirements.txt || { echo "[goldlab] pip не поставил пакеты — проверьте интернет"; exit 1; }
fi
.venv/bin/python -m goldlab --check || exit 1
echo "[goldlab] запускаю: браузер откроется сам (остановить — Ctrl+C)"
exec .venv/bin/python -m goldlab "$@"
