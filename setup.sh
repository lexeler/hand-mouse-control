#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

python3 -m venv .venv
. .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

mkdir -p models
if [ ! -f models/hand_landmarker.task ]; then
  python - <<'PY'
from pathlib import Path
from urllib.request import urlretrieve

url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
target = Path("models/hand_landmarker.task")
print(f"Скачиваю модель руки: {target}")
urlretrieve(url, target)
PY
fi

echo "Готово. Запуск: ./run.sh"
