#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -d .venv ]; then
  ./setup.sh
fi

. .venv/bin/activate
exec python src/hand_mouse.py "$@"
