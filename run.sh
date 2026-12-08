#!/usr/bin/env bash
# Runs the full pipeline end to end and writes outputs/${STUDENT_ID}_final.csv.
# Add each stage below as it is implemented.
set -euo pipefail
cd "$(dirname "$0")"

export STUDENT_ID="${STUDENT_ID:-studentID}"
export DATA_DIR="${DATA_DIR:-data}"
export OUTPUT_DIR="${OUTPUT_DIR:-outputs}"

# Stage 1: BM25 retrieval (CPU, ~1-2 min). Writes top-100 candidates + outputs/${STUDENT_ID}_bm25.csv
python src/bm25.py
# python src/dense.py
# python src/train_ranker.py
# python src/predict.py

echo "Pipeline finished."
