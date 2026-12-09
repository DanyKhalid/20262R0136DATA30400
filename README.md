# DATA304 Final Project: Which Product Are These Reviews About?

Each test instance gives five reviews of one product. The pipeline ranks the 10 most likely products from a 50,000-item catalog for each instance, and is scored by Recall@10 on Kaggle.

## Repository layout

```
data/            # provided dataset here (not tracked by git)
src/             # pipeline code
  utils.py       # seeding, data loading, Recall@10, submission writer
  bm25.py        # sparse-matrix BM25 retrieval
  tune_bm25.py   # grid search for BM25 settings
  dense.py       # dense retrieval with a pretrained bi-encoder (e5-base-v2)
  hybrid.py      # BM25 + dense fusion 
  finetune_dense.py  # contrastive fine-tuning of e5 
  ltr.py         # LightGBM LambdaMART reranker over the candidate union
docs/
  experiments.md # log of every experiment and score
llm_logs/        # every GPT-4o mini prompt and output 
outputs/         # generated predictions and intermediate files 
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
bash run.sh            # student ID defaults to 2024320348; override with STUDENT_ID=...
```

This writes `outputs/2024320348_final.csv`, which matches the best Kaggle submission.
All random seeds are fixed to 42 (`src/utils.py::set_seed`).

### Pipeline steps

| Step | Script | Hardware | Time | Output |
|---|---|---|---|---|
| 1. BM25 retrieval | `src/bm25.py` | CPU | ~1-2 min | `outputs/bm25_{train,test}_top100.npz`, `outputs/<id>_bm25.csv` |
| 2. Dense retrieval | `src/dense.py` | GPU (NVIDIA L4, 24 GB) | ~10-15 min | `outputs/emb/*.npy`, `outputs/dense_e5-base-v2_mean_{train,test}_top100.npz` |
| 3. Hybrid fusion | `src/hybrid.py` | CPU | ~1 min | `outputs/hybrid_*_{train,test}_top100.npz`, `outputs/<id>_hybrid_*.csv` |
| 4. Fine-tune e5 | `src/finetune_dense.py` | GPU | ~10 min | `outputs/models/e5-base-v2-ft/` |
| 5. Fine-tuned dense retrieval | `src/dense.py --model outputs/models/e5-base-v2-ft` | GPU | ~4 min | `outputs/dense_e5-base-v2-ft_mean_*` |
| 6. LambdaMART reranker (base models) | `src/ltr.py --name ltr_base` | CPU | ~5 min | `outputs/<id>_ltr_base.csv` |
| 7. Fine-tune e5-large | `src/finetune_dense.py --model intfloat/e5-large-v2 ...` | GPU | ~60 min | `outputs/models/e5-large-v2-ft/` |
| 8. Fine-tuned e5-large retrieval | `src/dense.py --model outputs/models/e5-large-v2-ft` | GPU | ~10 min | `outputs/dense_e5-large-v2-ft_mean_*` |
| 9. LambdaMART reranker (all models, **final**) | `src/ltr.py --dense e5-base-v2 e5-base-v2-ft e5-large-v2-ft --final` | CPU | ~8 min | `outputs/<id>_final.csv` |

**Training data split** (fixed, so no stage is evaluated on data it was trained on):
`train_gold[0:16000]` fine-tunes e5; `train_gold[16000:19000]` trains the reranker; `train_gold[19000:20000]` validates it. The reranker is then refit on `[16000:20000]` before predicting the test set.

Pretrained models: `intfloat/e5-base-v2` and `intfloat/e5-large-v2` (same training recipe and data). Its documented training data (CCPairs: Reddit, StackExchange, Wikipedia, S2ORC, Common Crawl, news; fine-tuning: MS-MARCO, NQ, NLI) contains no Amazon product data, as the honor code requires.

Each step can also be run on its own, e.g. `python src/bm25.py --eval-only` prints Recall@10 on the training set without writing a submission.



## Large files



## LLM usage


