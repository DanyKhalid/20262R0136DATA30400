# DATA304 Final Project: Which Product Are These Reviews About?

Each test instance gives five reviews of one product. The pipeline ranks the 10 most likely products from a 50,000-item catalog for each instance, and is scored by Recall@10 on Kaggle.

## Repository layout

```
data/            # put the provided dataset here (not tracked by git)
src/             # pipeline code
  utils.py       # seeding, data loading, Recall@10, submission writer
  bm25.py        # stage 1: sparse-matrix BM25 retrieval (top-100 candidates)
  tune_bm25.py   # grid search for BM25 settings
docs/
  experiments.md # log of every experiment and score
llm_logs/        # every GPT-4o mini prompt and output (required for verification)
outputs/         # generated predictions and intermediate files (not tracked)
run.sh           # runs the whole pipeline
requirements.txt
```

## Setup

1. Python 3.10 or newer. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Copy the provided files into `data/`:
   `catalog.json`, `train_gold.json`, `test_queries.json`, `category_taxonomy.txt`.
   To use a different folder, set `DATA_DIR`.

## Reproducing the final submission

```bash
STUDENT_ID=<your_student_id> bash run.sh
```

This writes `outputs/<student_id>_final.csv`, which matches the best Kaggle submission.
All random seeds are fixed to 42 (`src/utils.py::set_seed`).

### Pipeline steps

| Step | Script | Hardware | Time | Output |
|---|---|---|---|---|
| 1. BM25 retrieval | `src/bm25.py` | CPU | ~1-2 min | `outputs/bm25_{train,test}_top100.npz`, `outputs/<id>_bm25.csv` |

Each step can also be run on its own, e.g. `python src/bm25.py --eval-only` prints Recall@10 on the training set without writing a submission.

<!-- TODO: add the dense retrieval and learning-to-rank steps. -->

## Large files

<!-- TODO: if trained models or intermediate files are too large for GitHub, add the Google Drive link here and say where to put the files. -->

## LLM usage

<!-- TODO: say whether GPT-4o mini was used, how many calls were made (1,000 at most), and where the logs are in llm_logs/. Review text is never sent to an external LLM. -->
