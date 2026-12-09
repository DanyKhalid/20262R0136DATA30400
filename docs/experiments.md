# Experiment log

Local Recall@10 is measured on `train_gold.json` (the gold item is known). The Kaggle column is the public leaderboard score of the matching submission.

## Results so far

| # | Method | Settings | Train R@10 | Train R@100 | Kaggle R@10 |
|---|---|---|---|---|---|
| 1 | BM25, default parameters | k1=1.2, b=0.75, title x3, store x1, log query TF | 0.4160 (first 3k) | 0.7710 | – |
| 2 | BM25, tuned | k1=5.0, b=1.0, title x4, store x2, log query TF | **0.5368** (all 20k) | 0.8534 | **0.55574** |
| 3 | Dense, e5-base-v2 (zero-shot) | mean of 5 per-review embeddings, doc 256 tok, review 128 tok | 0.4348 | 0.7986 | 0.45885 |
| 4 | Hybrid BM25 + dense (weighted RRF) | k=60, BM25 weight 0.7 (tuned on train) | **0.5705** | 0.8616 | **0.59160** |
| 5 | Dense, e5-base-v2 **fine-tuned** | InfoNCE + hard negatives, trained on train[0:16000], 2 epochs | 0.6042 (held-out train[16000:]) | 0.9190 | 0.62886 |
| 5b | Dense, e5-large-v2 **fine-tuned** | same recipe, lr 1e-5, grad checkpointing | 0.6677 (held-out train[16000:]) | 0.9397 | – |
| 6 | LambdaMART reranker (base models) | candidates: top-50 union of runs 1, 3, 5; 21 features | 0.6580 (val train[19000:]) | – | 0.70198 |
| 7 | **LambdaMART + fine-tuned e5-large** (final) | BM25 + zero-shot e5-base + fine-tuned e5-base + fine-tuned e5-large; 26 features | **0.7050** (val train[19000:]) | – | **0.74347** |

Same 1,000 validation instances (train[19000:20000]), Recall@10: BM25 0.5070 · zero-shot dense 0.4290 · fine-tuned dense 0.5920 · **LTR 0.6580**.

## Dense and hybrid details (2026-12-09, AWS ml.g6.2xlarge, NVIDIA L4)

- **Zero-shot dense alone is weaker than BM25** (0.435 vs 0.537). The reviews talk about experience ("works great", "my kids love it"), while the product text is a spec sheet. Exact tokens like brand names, model numbers and sizes are what BM25 matches, and a general-purpose encoder blurs them.
- **The two complement each other:** fusion beats both (0.5705, +3.4 points over BM25), so dense finds some products BM25 misses.
- **Fusion weight sweep** (BM25 weight, then R@10 / R@100):
  0.0: 0.4348 / 0.7986 · 0.3: 0.5270 / 0.8293 · 0.5: 0.5623 / **0.8739** · 0.6: 0.5674 / 0.8720 · **0.7: 0.5705** / 0.8616 · 0.8: 0.5665 / 0.8534 · 1.0: 0.5368 / 0.8534
- **Candidates for re-ranking:** w = 0.5 gives the best top-100 coverage (87.4%), so it's the better candidate generator for a re-ranker, while w = 0.7 gives the best top-10.
- **Timing on the L4:** encoding the 50k products took 82 s, and the 100k train reviews and 99k test reviews took about 60 s each.

## Pretrained model check (honor code: no Amazon product data)

Checked 2026-12-09 against the Hugging Face model cards and papers.

| Model | Training data (documented) | Verdict |
|---|---|---|
| intfloat/e5-base-v2, e5-large-v2 | CCPairs: Reddit, StackExchange, Wikipedia, S2ORC, Common Crawl, news, SimpleWiki, GooAQ, WikiHow, Yahoo Answers. Fine-tuning: NLI, MS-MARCO, NQ (E5 paper, Sec. 3, 4.2, Table 9) | No Amazon data. **Used.** |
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

## Fine-tuning + learning-to-rank design (2026-12-09)

- **Stage A, bi-encoder fine-tuning** (`src/finetune_dense.py`): e5-base-v2 trained on `train_gold[0:16000]`.
  - Each instance's 5 reviews are encoded separately and mean-pooled, the same way as at inference.
  - Loss: InfoNCE / softmax cross-entropy, a listwise learning-to-rank objective. Each instance's own product must beat the other products in the batch plus one hard negative sampled from the BM25 and zero-shot dense top 30. Products identical to the instance's own are masked out.
  - Settings: temperature 0.05, learning rate 2e-5 with linear warmup and decay, batch of 32 instances, 2 epochs, bf16.
- **Stage B, LambdaMART reranker** (`src/ltr.py`): LightGBM `lambdarank`.
  - Candidates: the union of the top 50 from BM25, zero-shot dense and fine-tuned dense.
  - 21 features: BM25 score, its relative score and rank; for both dense models, cosine, relative cosine, rank, and max/min per-review similarity; number of runs containing the candidate; RRF score; title-token coverage in the reviews; store name found in the reviews; product length; has description / has features.
  - Trained on `train_gold[16000:19000]`, early-stopped on `[19000:20000]` (NDCG@10), then refit on `[16000:20000]`.

## Fine-tuning + LTR results (2026-12-09, AWS L4)

- **Fine-tuning:** 2 epochs × 500 steps took 871 s. Training loss fell to 0.416.
- **Fine-tuned dense on held-out train[16000:]:** R@10 0.6042, R@100 0.9190. That's +17 points of R@10 over zero-shot e5 (about 0.435), and it now beats BM25 alone. Fine-tuning teaches the encoder how review language ("fits my condo bathroom") maps onto product spec language.
  - Scores on train[0:16000] are inflated by training (R@10 is 0.6698 over all 20k), so only the held-out numbers are reported.
- **LambdaMART:** validation R@10 0.6580 on train[19000:], +6.6 points over fine-tuned dense alone and +15 over BM25. Early stopping chose 74 trees.
- **Kaggle:** fine-tuned dense 0.62886, LTR (final) 0.70198, +11 points over the BM25+dense hybrid (0.59160). The ~2-4 point gap above local validation is consistent with earlier runs.
- **Top features by gain:** ft_rel (fine-tuned cosine relative to the best candidate), rrf, bm25_rank, bm25_rel, ft_rank, bm25, store_in_reviews, ft_min_review, zs_min_review, title_cover.
  - Dense and lexical signals are complementary, and the brand name appearing in the reviews is a useful exact-match cue.

## e5-large fine-tuning (2026-12-09)

- **Same recipe as e5-base**, with three changes: learning rate 1e-5 (lower for the larger model), gradient checkpointing to fit memory, and the model saved after every epoch.
- **Honor code:** e5-large-v2 comes from the same E5 paper with the same training data (CCPairs plus MS-MARCO, NQ and NLI), so it has no Amazon data.
- **LTR:** the reranker now takes any set of dense models (`--dense`). The final variant uses BM25 plus zero-shot e5-base, fine-tuned e5-base and fine-tuned e5-large, each contributing its own candidates and 5 features.
- **Run notes:** fine-tuning took about 30 min per epoch on the L4 (2 epochs, with gradient checkpointing). Retrieval and the reranker were run from a Jupyter terminal with `nohup`, after the notebook page froze.
- **Kaggle:** 0.74347, +4.1 points over the base-only reranker (0.70198). This is now the final submission (`run.sh` stage 9 writes it as `<id>_final.csv`).
- **Fine-tuned e5-large, held-out train[16000:]:** R@10 0.6677, R@100 0.9397 (fine-tuned e5-base: 0.6042 / 0.9190).
- **LTR validation (train[19000:], n=1,000):** BM25 0.5070 · zero-shot e5-base 0.4290 · ft e5-base 0.5920 · ft e5-large 0.6730 · **LTR 0.7050** (31 trees). Candidates ~121 per instance, gold coverage 0.9580.
- **Top features (gain):** e5_large_ft rel 98,680 · rrf 41,360 · bm25_rel 11,470 · e5_large_ft rank 10,372 · bm25_rank 6,812 · e5_base_ft rel 2,820 · e5_base cos 1,830 · store_in_reviews 1,786.
- **Observation:** early stopping at 31 trees suggests the reranker is limited by its 3,000 training instances; the fine-tuned e5-large score dominates.
