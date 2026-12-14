#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
if [ ! -x .venv/bin/python ]; then
  if ! command -v python3 >/dev/null 2>&1; then echo 'Python 3.10 or newer is required.' >&2; exit 1; fi
  python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)' || { echo 'Python 3.10 or newer is required.' >&2; exit 1; }
  python3 -m venv .venv
fi
.venv/bin/python -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)' || { echo 'Existing .venv needs Python 3.10 or newer; recreate it.' >&2; exit 1; }
.venv/bin/python -m pip --version >/dev/null 2>&1 || .venv/bin/python -m ensurepip --upgrade
.venv/bin/python -m pip install --upgrade -e '.[notebook,test]'
.venv/bin/python scripts/setup_data.py
printf '%s\n' 'Setup complete. Open the notebooks with .venv/bin/jupyter lab'
