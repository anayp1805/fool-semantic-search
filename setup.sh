#!/usr/bin/env bash
# Creates .venv, installs packages, downloads SciFact + NevIR.
set -e
cd "$(dirname "$0")"
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
python scripts/setup_data.py
python -m pytest -q tests

# Optional: Pyserini needs Java 21+. If it is missing we use bm25s (same k1/b).
JV=$(java -version 2>&1 | head -1 | sed -E 's/.*"([0-9]+).*/\1/' || true)
if [ "${JV:-0}" -ge 21 ] 2>/dev/null; then
  pip install pyserini || echo "Pyserini install failed -> using bm25s"
else
  echo "Java 21+ not found -> BM25 will use bm25s (same k1=0.9, b=0.4)"
fi
pip freeze > requirements.lock
echo "SETUP OK"
