"""Learning-to-rank reranker (LightGBM LambdaMART) over the union of retrieval candidates.

Candidates per instance: union of the top-K products from BM25 and every dense model given
with --dense (default: zero-shot e5-base-v2 and fine-tuned e5-base-v2-ft). Each
(instance, product) pair gets features from lexical matching, every dense model
(instance-level and per-review similarity), and product metadata. LambdaMART learns to
order them (label 1 = gold product).

Data split (shared with finetune_dense.py, so no feature comes from a model trained on the
same instances):
  train_gold[16000:19000]  LTR training
  train_gold[19000:20000]  LTR validation (early stopping, reported Recall@10)
Then the model is refit on [16000:20000] with the chosen number of trees and applied to test.

Usage:
    python src/ltr.py                                   # base models only
    python src/ltr.py --dense e5-base-v2 e5-base-v2-ft e5-large-v2-ft --name ltr_large --final
"""
import argparse
import os
import time
import warnings

import numpy as np

from bm25 import SparseBM25, product_text as bm25_product_text, query_text, tokenize
from utils import OUTPUT_DIR, SEED, TOP_K, load_json, recall_at_k, set_seed, write_submission

LTR_START, LTR_VAL = 16000, 19000

DENSE_FEATS = ["cos", "rel", "rank", "max_review", "min_review"]


def feature_names(dense_tags):
    names = ["bm25", "bm25_rel", "bm25_rank"]
    for t in dense_tags:
        safe = "".join(ch if ch.isalnum() else "_" for ch in t)  # LightGBM rejects JSON chars
        names += [f"{safe}__{f}" for f in DENSE_FEATS]
    return names + ["n_runs", "rrf", "title_cover", "title_hits", "store_in_reviews",
                    "doc_len", "has_desc", "has_feat"]


def dense_run(tag):
    return f"dense_{tag}_mean"


def load_run(name, split):
    d = np.load(OUTPUT_DIR / f"{name}_{split}_top100.npz")
    return d["idx"]


def rank_lookup(run_row, missing=101):
    return {int(c): r for r, c in enumerate(run_row, start=1)}, missing


class FeatureBuilder:
    def __init__(self, catalog, args):
        self.catalog = catalog
        self.args = args
        self.bm25 = SparseBM25(5.0, 1.0).fit([bm25_product_text(c, 4, 2) for c in catalog])
        self.doc_rows = self.bm25.doc_matrix.T.tocsr()  # (n_docs, V) BM25 term weights
        self.title_tokens = [set(tokenize(c.get("title") or "")) for c in catalog]
        self.store = [(c.get("store") or "").lower().strip() for c in catalog]
        self.doc_len = np.array([len((c.get("features") or "") + (c.get("description") or ""))
                                 for c in catalog], dtype=np.float32)
        self.has_desc = np.array([bool(c.get("description")) for c in catalog], dtype=np.float32)
        self.has_feat = np.array([bool(c.get("features")) for c in catalog], dtype=np.float32)
        emb = OUTPUT_DIR / "emb"
        self.docs = {t: np.load(emb / f"{t}_catalog_d256.npy").astype(np.float32)
                     for t in args.dense}

    def build(self, instances, split, rows):
        """rows: indices into the split's instance list. Returns X, group sizes, candidate lists."""
        a = self.args
        run_names = ["bm25"] + [dense_run(t) for t in a.dense]
        runs = [load_run(n, split) for n in run_names]
        emb = OUTPUT_DIR / "emb"
        revs = [np.load(emb / f"{t}_{split}_mean_q128_reviews.npy", mmap_mode="r") for t in a.dense]
        q_bm25 = self.bm25.query_matrix([query_text(instances[i]) for i in rows], "log")

        X, groups, cands_all = [], [], []
        t0 = time.time()
        for k, i in enumerate(rows):
            lists = [run[i] for run in runs]
            cands = list(dict.fromkeys(int(c) for run in lists for c in run[:a.depth]))
            c_arr = np.array(cands)
            ranks = []
            for run in lists:
                look, miss = rank_lookup(run)
                ranks.append(np.array([look.get(c, miss) for c in cands], dtype=np.float32))
            bm = (self.doc_rows[c_arr] @ q_bm25[k].T).toarray().ravel()

            dense_cols = []
            for j, (t, rev) in enumerate(zip(a.dense, revs)):
                r = np.asarray(rev[i * 5:(i + 1) * 5], dtype=np.float32)
                q = r.mean(0)
                q /= np.linalg.norm(q)
                d = self.docs[t][c_arr]
                cos, per_rev = d @ q, d @ r.T  # (n_cands,), (n_cands, 5)
                dense_cols += [cos, cos - cos.max(), ranks[j + 1], per_rev.max(1), per_rev.min(1)]

            review_text = " ".join(r["text"] for r in instances[i]["reviews"]).lower()
            review_tokens = set(tokenize(review_text))
            hits = np.array([len(self.title_tokens[c] & review_tokens) for c in cands], dtype=np.float32)
            t_len = np.array([max(1, len(self.title_tokens[c])) for c in cands], dtype=np.float32)
            store_in = np.array([float(len(self.store[c]) > 1 and self.store[c] in review_text)
                                 for c in cands], dtype=np.float32)
            n_runs = sum((r <= a.depth).astype(np.float32) for r in ranks)
            rrf = sum(1.0 / (60 + r) for r in ranks)

            X.append(np.column_stack([
                bm, bm / max(bm.max(), 1e-6), ranks[0], *dense_cols,
                n_runs, rrf,
                hits / t_len, hits, store_in,
                np.log1p(self.doc_len[c_arr]), self.has_desc[c_arr], self.has_feat[c_arr],
            ]).astype(np.float32))
            groups.append(len(cands))
            cands_all.append(c_arr)
            if (k + 1) % 2000 == 0:
                print(f"  features {k + 1:,}/{len(rows):,} ({time.time() - t0:.0f}s)", flush=True)
        return np.vstack(X), np.array(groups), cands_all


def labels_for(cands_all, gold):
    return np.concatenate([(c == g).astype(np.float32) for c, g in zip(cands_all, gold)])


def rank_with(model, X, groups, cands_all):
    scores = model.predict(X)
    out, s = [], 0
    for n, c in zip(groups, cands_all):
        order = np.argsort(-scores[s:s + n], kind="stable")
        top = c[order][:TOP_K]
        out.append(top)
        s += n
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dense", nargs="+", default=["e5-base-v2", "e5-base-v2-ft"],
                   help="dense model tags (runs dense_<tag>_mean, embeddings emb/<tag>_*)")
    p.add_argument("--name", default="ltr", help="submission file suffix")
    p.add_argument("--final", action="store_true", help="also write <studentID>_final.csv")
    p.add_argument("--depth", type=int, default=50, help="top-K taken from each run")
    p.add_argument("--n-estimators", type=int, default=2000)
    p.add_argument("--learning-rate", type=float, default=0.05)
    p.add_argument("--num-leaves", type=int, default=63)
    p.add_argument("--limit", type=int, default=0, help="debug: fewer instances per split")
    args = p.parse_args()
    set_seed()
    warnings.filterwarnings("ignore", message=".*valid feature names.*")
    warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")
    import lightgbm as lgb

    catalog = load_json("catalog.json")
    item_ids = np.array([c["item_id"] for c in catalog])
    id_to_idx = {iid: i for i, iid in enumerate(item_ids)}
    train = load_json("train_gold.json")
    test = load_json("test_queries.json")
    fb = FeatureBuilder(catalog, args)
    FEATURES = feature_names(args.dense)

    lim = args.limit or None
    tr_rows = list(range(LTR_START, LTR_VAL))[:lim]
    va_rows = list(range(LTR_VAL, len(train)))[:lim]
    gold = np.array([id_to_idx[x["item_id"]] for x in train])

    print("Building LTR train features")
    X_tr, g_tr, c_tr = fb.build(train, "train", tr_rows)
    y_tr = labels_for(c_tr, gold[tr_rows])
    print("Building LTR validation features")
    X_va, g_va, c_va = fb.build(train, "train", va_rows)
    y_va = labels_for(c_va, gold[va_rows])
    cover = np.mean([g in c for c, g in zip(c_va, gold[va_rows])])
    print(f"Candidates/query ~{g_tr.mean():.0f}; validation coverage (gold in candidates) = {cover:.4f}")

    params = dict(objective="lambdarank", n_estimators=args.n_estimators,
                  learning_rate=args.learning_rate, num_leaves=args.num_leaves,
                  min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                  lambdarank_truncation_level=20, random_state=SEED, deterministic=True,
                  force_col_wise=True, n_jobs=os.cpu_count(), verbose=-1)
    model = lgb.LGBMRanker(**params)
    model.fit(X_tr, y_tr, group=g_tr, eval_set=[(X_va, y_va)], eval_group=[g_va],
              eval_at=[10], feature_name=FEATURES,
              callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(100)])
    best_iter = model.best_iteration_ or args.n_estimators

    va_top = rank_with(model, X_va, g_va, c_va)
    va_gold = gold[va_rows]
    print(f"\n[validation train[{LTR_VAL}:] n={len(va_rows):,}] Recall@10:")
    for name in ["bm25"] + [dense_run(t) for t in args.dense]:
        idx = load_run(name, "train")[va_rows]
        print(f"  {name:<28} {recall_at_k(va_gold, idx, 10):.4f}")
    print(f"  {'LTR (LambdaMART)':<28} {recall_at_k(va_gold, va_top, 10):.4f}  (best_iter={best_iter})")
    np.savez_compressed(OUTPUT_DIR / f"{args.name}_val_top10.npz", rows=np.array(va_rows),
                        top=np.array(va_top), gold=va_gold)
    imp = sorted(zip(FEATURES, model.booster_.feature_importance("gain")), key=lambda t: -t[1])
    print("Feature importance (gain): " + ", ".join(f"{n}={v:.0f}" for n, v in imp[:10]))

    print("\nRefitting on train[16000:20000] and predicting test")
    params["n_estimators"] = best_iter
    final = lgb.LGBMRanker(**params)
    final.fit(np.vstack([X_tr, X_va]), np.concatenate([y_tr, y_va]),
              group=np.concatenate([g_tr, g_va]), feature_name=FEATURES)
    te_rows = list(range(len(test)))[:lim]
    X_te, g_te, c_te = fb.build(test, "test", te_rows)
    te_top = rank_with(final, X_te, g_te, c_te)
    if args.limit:
        print("Limit set: skipping submission file")
        return
    student_id = os.environ.get("STUDENT_ID", "2024320348")
    qids, ranked = [x["query_id"] for x in test], [item_ids[t].tolist() for t in te_top]
    write_submission(qids, ranked, OUTPUT_DIR / f"{student_id}_{args.name}.csv", catalog_ids=item_ids)
    if args.final:  # the chosen final system: Kaggle requires <studentID>_final.csv
        write_submission(qids, ranked, OUTPUT_DIR / f"{student_id}_final.csv", catalog_ids=item_ids)


if __name__ == "__main__":
    main()
