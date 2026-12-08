#!/usr/bin/env bash
# Runs the full pipeline end to end and writes outputs/${STUDENT_ID}_final.csv.
# Add each stage below as it is implemented.
set -euo pipefail
cd "$(dirname "$0")"

export STUDENT_ID="${STUDENT_ID:-2024320348}"
export DATA_DIR="${DATA_DIR:-data}"
export OUTPUT_DIR="${OUTPUT_DIR:-outputs}"

# Stage 1: BM25 retrieval (CPU, ~1-2 min). Writes top-100 candidates + outputs/${STUDENT_ID}_bm25.csv
python src/bm25.py
# Stage 2: dense retrieval with e5-base-v2 (GPU, ~10-15 min on an NVIDIA L4)
python src/dense.py
# Stage 3: hybrid BM25 + dense via weighted reciprocal rank fusion (CPU, ~1 min)
python src/hybrid.py --dense dense_e5-base-v2_mean
# Stage 4: fine-tune e5 on train_gold[0:16000] with hard negatives (GPU, ~10 min on an L4)
python src/finetune_dense.py
# Stage 5: dense retrieval with the fine-tuned model (GPU, ~4 min)
python src/dense.py --model outputs/models/e5-base-v2-ft
# Stage 6: LambdaMART reranker trained on train_gold[16000:20000] (CPU, ~5 min)
python src/ltr.py

echo "Pipeline finished."
