#!/usr/bin/env bash
# Usage: bash push.sh https://github.com/<user>/<repo>.git
set -e
cd "$(dirname "$0")"
URL="${1:?Give the GitHub repo URL}"
[ -d .git ] || git init
git add -A
git commit -m "Add project setup, retrieval systems, evaluation and clean baselines" || echo "Nothing new to commit"
git branch -M main
git remote remove origin 2>/dev/null || true
git remote add origin "$URL"
git push -u origin main
echo "PUSH OK"
