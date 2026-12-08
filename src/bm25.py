"""BM25 baseline: match the 5 concatenated reviews of each instance against product metadata.

BM25 is implemented with sparse matrices (scipy) instead of rank-bm25: each query is a
sparse term-count vector, and scoring a batch of queries is one sparse matrix product,
which is orders of magnitude faster than looping in Python.

Usage:
    python src/bm25.py                 # evaluate on train, write test submission
    python src/bm25.py --eval-only     # only report Recall@10 on train
    python src/bm25.py --k1 5 --b 1.0 --title-weight 4

Outputs (in OUTPUT_DIR):
    bm25_{split}_top{N}.npz   top-N candidate indices and scores (reused by later stages)
    {STUDENT_ID}_bm25.csv     Kaggle submission
"""
import argparse
import os
import re
import time

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

from utils import OUTPUT_DIR, TOP_K, load_json, recall_at_k, set_seed, write_submission

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.'][a-z0-9]+)*")


def tokenize(text: str):
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in ENGLISH_STOP_WORDS]


def product_text(item, title_weight: int, store_weight: int) -> str:
    """Repeat title/store to up-weight them (a simple BM25F approximation)."""
    title = item.get("title") or ""
    store = item.get("store") or ""
    parts = [title] * title_weight + [store] * store_weight
    parts += [item.get("features") or "", item.get("description") or ""]
    return " ".join(parts)


def query_text(instance) -> str:
    return " ".join(r["text"] for r in instance["reviews"])


class SparseBM25:
    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.vectorizer = CountVectorizer(tokenizer=tokenize, lowercase=False,
                                          token_pattern=None, dtype=np.float32)

    def fit(self, docs):
        tf = self.vectorizer.fit_transform(docs).tocsr()  # (n_docs, V)
        n_docs = tf.shape[0]
        doc_len = np.asarray(tf.sum(axis=1)).ravel()
        avgdl = doc_len.mean()
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        self.idf = np.log1p((n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        # BM25 term weight for every (doc, term) entry
        norm = self.k1 * (1 - self.b + self.b * doc_len / avgdl)
        rows = np.repeat(np.arange(n_docs), np.diff(tf.indptr))
        data = tf.data * (self.k1 + 1) / (tf.data + norm[rows])
        data *= self.idf[tf.indices]
        self.doc_matrix = sp.csr_matrix((data, tf.indices, tf.indptr), shape=tf.shape).T.tocsr()
        return self

    def query_matrix(self, queries, query_tf: str):
        q = self.vectorizer.transform(queries).tocsr()
        if query_tf == "binary":
            q.data[:] = 1.0
        elif query_tf == "log":
            q.data = np.log1p(q.data)
        return q

    def search(self, queries, top_n: int, query_tf: str = "log", batch: int = 1000):
        q = self.query_matrix(queries, query_tf)
        idx = np.zeros((q.shape[0], top_n), dtype=np.int32)
        val = np.zeros((q.shape[0], top_n), dtype=np.float32)
        for s in range(0, q.shape[0], batch):
            scores = (q[s:s + batch] @ self.doc_matrix).toarray()
            part = np.argpartition(-scores, top_n, axis=1)[:, :top_n]
            part_scores = np.take_along_axis(scores, part, axis=1)
            order = np.argsort(-part_scores, axis=1)
            idx[s:s + batch] = np.take_along_axis(part, order, axis=1)
            val[s:s + batch] = np.take_along_axis(part_scores, order, axis=1)
        return idx, val


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--k1", type=float, default=5.0)
    p.add_argument("--b", type=float, default=1.0)
    p.add_argument("--title-weight", type=int, default=4)
    p.add_argument("--store-weight", type=int, default=2)
    p.add_argument("--query-tf", choices=["raw", "log", "binary"], default="log")
    p.add_argument("--top-n", type=int, default=100, help="candidates saved for later stages")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--eval-size", type=int, default=0, help="evaluate on first N train queries (0 = all)")
    args = p.parse_args()
    set_seed()
    t0 = time.time()

    catalog = load_json("catalog.json")
    item_ids = np.array([c["item_id"] for c in catalog])
    id_to_idx = {iid: i for i, iid in enumerate(item_ids)}
    bm25 = SparseBM25(args.k1, args.b).fit(
        [product_text(c, args.title_weight, args.store_weight) for c in catalog])
    print(f"Indexed {len(catalog):,} products, vocab {len(bm25.idf):,} ({time.time() - t0:.0f}s)")

    train = load_json("train_gold.json")
    if args.eval_size:
        train = train[:args.eval_size]
    idx, val = bm25.search([query_text(x) for x in train], args.top_n, args.query_tf)
    gold = np.array([id_to_idx[x["item_id"]] for x in train])
    r10 = recall_at_k(gold, idx, 10)
    r_n = recall_at_k(gold, idx, args.top_n)
    print(f"[train n={len(train):,}] Recall@10 = {r10:.4f} | Recall@{args.top_n} = {r_n:.4f} "
          f"| k1={args.k1} b={args.b} title_w={args.title_weight} store_w={args.store_weight} "
          f"query_tf={args.query_tf} ({time.time() - t0:.0f}s)")
    if args.eval_only:
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT_DIR / f"bm25_train_top{args.top_n}.npz", idx=idx, scores=val,
                        query_ids=np.array([x["query_id"] for x in train]))

    test = load_json("test_queries.json")
    idx, val = bm25.search([query_text(x) for x in test], args.top_n, args.query_tf)
    qids = [x["query_id"] for x in test]
    np.savez_compressed(OUTPUT_DIR / f"bm25_test_top{args.top_n}.npz", idx=idx, scores=val,
                        query_ids=np.array(qids))
    student_id = os.environ.get("STUDENT_ID", "2024320348")
    write_submission(qids, item_ids[idx[:, :TOP_K]].tolist(),
                     OUTPUT_DIR / f"{student_id}_bm25.csv", catalog_ids=item_ids)
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
