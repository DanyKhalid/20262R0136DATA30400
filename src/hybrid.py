"""Hybrid retrieval: fuse BM25 and dense top-N lists with weighted Reciprocal Rank Fusion.

score(item) = w / (k + rank_bm25(item)) + (1 - w) / (k + rank_dense(item))
An item missing from one list gets no contribution from that list.
The weight w is tuned on train_gold.json, then applied to the test set. CPU only, runs in seconds.

Usage:
    python src/hybrid.py --dense dense_e5-base-v2_mean
"""
import argparse
import os

import numpy as np

from utils import OUTPUT_DIR, TOP_K, load_json, recall_at_k, write_submission


def load_run(name, split, top_n):
    d = np.load(OUTPUT_DIR / f"{name}_{split}_top{top_n}.npz")
    return d["idx"], d["query_ids"]


def rrf(runs, weights, k, out_n):
    """runs: list of (n_queries, top_n) index arrays. Returns fused (n_queries, out_n) indices."""
    n = runs[0].shape[0]
    fused = np.zeros((n, out_n), dtype=np.int32)
    for qi in range(n):
        scores = {}
        for run, w in zip(runs, weights):
            for rank, item in enumerate(run[qi], start=1):
                scores[item] = scores.get(item, 0.0) + w / (k + rank)
        best = sorted(scores, key=scores.get, reverse=True)[:out_n]
        fused[qi, :len(best)] = best
    return fused


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bm25", default="bm25")
    p.add_argument("--dense", required=True, help="dense run name, e.g. dense_e5-base-v2_mean")
    p.add_argument("--top-n", type=int, default=100)
    p.add_argument("--k", type=float, default=60)
    p.add_argument("--weights", type=float, nargs="+",
                   default=[0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0], help="BM25 weights to try")
    args = p.parse_args()

    catalog = load_json("catalog.json")
    item_ids = np.array([c["item_id"] for c in catalog])
    id_to_idx = {iid: i for i, iid in enumerate(item_ids)}
    train = load_json("train_gold.json")
    gold = np.array([id_to_idx[x["item_id"]] for x in train])

    b_tr, q_b = load_run(args.bm25, "train", args.top_n)
    d_tr, q_d = load_run(args.dense, "train", args.top_n)
    assert (q_b == q_d).all() and len(q_b) == len(train), "train runs are not aligned"

    best_w, best_r = None, -1.0
    for w in args.weights:
        fused = rrf([b_tr, d_tr], [w, 1 - w], args.k, args.top_n)
        r10, r100 = recall_at_k(gold, fused, 10), recall_at_k(gold, fused, args.top_n)
        print(f"w_bm25={w:.1f}: Recall@10 = {r10:.4f} | Recall@{args.top_n} = {r100:.4f}")
        if r10 > best_r:
            best_w, best_r = w, r10
    print(f"Best BM25 weight {best_w} (train Recall@10 = {best_r:.4f})")

    b_te, qids = load_run(args.bm25, "test", args.top_n)
    d_te, q_d = load_run(args.dense, "test", args.top_n)
    assert (qids == q_d).all(), "test runs are not aligned"
    fused_tr = rrf([b_tr, d_tr], [best_w, 1 - best_w], args.k, args.top_n)
    fused_te = rrf([b_te, d_te], [best_w, 1 - best_w], args.k, args.top_n)
    name = f"hybrid_{args.dense}"
    np.savez_compressed(OUTPUT_DIR / f"{name}_train_top{args.top_n}.npz", idx=fused_tr,
                        query_ids=np.array([x["query_id"] for x in train]))
    np.savez_compressed(OUTPUT_DIR / f"{name}_test_top{args.top_n}.npz", idx=fused_te, query_ids=qids)
    student_id = os.environ.get("STUDENT_ID", "2024320348")
    write_submission(qids.tolist(), item_ids[fused_te[:, :TOP_K]].tolist(),
                     OUTPUT_DIR / f"{student_id}_{name}.csv", catalog_ids=item_ids)


if __name__ == "__main__":
    main()
