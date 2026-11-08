#!/usr/bin/env bash
# One command: setup + clean baselines. Logs are saved in logs/.
cd "$(dirname "$0")"
mkdir -p logs
bash setup.sh 2>&1 | tee logs/setup.log
if ! grep -q "SETUP OK" logs/setup.log; then echo "Setup failed. See logs/setup.log"; exit 1; fi
source .venv/bin/activate
python scripts/run_baseline.py 2>&1 | tee logs/baseline.log
echo "ALL DONE"
