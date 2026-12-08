# Experiment log

Local Recall@10 is measured on `train_gold.json` (the gold item is known). The Kaggle column is the public leaderboard score of the matching submission.

## Results so far

| # | Method | Settings | Train R@10 | Train R@100 | Kaggle R@10 |
|---|---|---|---|---|---|
| 1 | BM25, default parameters | k1=1.2, b=0.75, title x3, store x1, log query TF | 0.4160 (first 3k) | 0.7710 | – |
| 2 | BM25, tuned | k1=5.0, b=1.0, title x4, store x2, log query TF | **0.5368** (all 20k) | 0.8534 | **0.55574** |

## Pretrained model check (honor code: no Amazon product data)

Checked 2026-12-09 against the Hugging Face model cards and papers.

| Model | Training data (documented) | Verdict |
|---|---|---|
| intfloat/e5-base-v2 | CCPairs: Reddit, StackExchange, Wikipedia, S2ORC, Common Crawl, news, SimpleWiki, GooAQ, WikiHow, Yahoo Answers. Fine-tuning: NLI, MS-MARCO, NQ (E5 paper, Sec. 3, 4.2, Table 9) | No Amazon data. **Used.** |
| facebook/contriever-msmarco | Wikipedia + CCNet, fine-tuned on MS MARCO | No Amazon data. Possible alternative. |
| BAAI/bge-base-en-v1.5 | English sources not listed in the card or paper | Unclear. **Not used.** |
| sentence-transformers/all-mpnet-base-v2 | Large mixture (Reddit, S2ORC, PAQ, ...). Base model pretraining undocumented | Not used, to be safe. |

Amazon datasets appear in E5's paper only as MTEB *evaluation* tasks, not as training data.

## BM25 details (2026-12-09)

- **Product text:** title, store, features and description joined into one document. The title and store are repeated (x4 and x2) to give them more weight, a simple stand-in for BM25F.
- **Query:** the five review texts of an instance joined into one query. Query term counts are log-scaled (`log1p`), so a word repeated across many reviews doesn't dominate.
- **Tokenization:** lowercase alphanumeric tokens, English stop words removed, no stemming.
- **Implementation:** sparse-matrix BM25 with scipy. Scoring all queries takes about 30 s on a laptop CPU, compared with hours for `rank-bm25`.
- **Tuning:** grid search on the first 3,000 training queries (`src/tune_bm25.py`, full results in `outputs/bm25_tuning.csv`).
  - Query TF: log is best (0.416), ahead of raw (0.399) and binary (0.371).
  - Up-weighting the title helps: x1 gives 0.399, x3 gives 0.416.
  - The biggest gain came from a large k1 with full length normalization (b = 1.0), rising from 0.416 to 0.52. Long, keyword-rich product descriptions benefit from term frequency that saturates slowly, while short, sparse documents are penalized less once b is high.
- **Overfitting check:** R@10 is 0.5247 on the tuning slice (queries 0-2999) and 0.5389 on the held-out queries (3000-19999), so the tuned settings generalize.
- **Kaggle (public leaderboard):** 0.55574, close to the train estimate (0.537), so local Recall@10 on train is a reliable proxy for the leaderboard.
- **Candidate quality:** the gold item is in the BM25 top 100 for 85% of queries, which sets the ceiling for re-ranking BM25 candidates later.
