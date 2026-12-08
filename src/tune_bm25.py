"""Grid search over BM25 settings on a slice of train_gold.json (Recall@10).

Results are appended to outputs/bm25_tuning.csv for the report.
Usage: python src/tune_bm25.py --eval-size 3000
"""
import argparse
import csv
import itertools
import time

import numpy as np

from bm25 import SparseBM25, product_text, query_text
from utils import OUTPUT_DIR, load_json, recall_at_k, set_seed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval-size", type=int, default=3000)
    p.add_argument("--k1", type=float, nargs="+", default=[0.9, 1.2, 1.6, 2.0])
    p.add_argument("--b", type=float, nargs="+", default=[0.5, 0.75, 0.9])
    p.add_argument("--title-weight", type=int, nargs="+", default=[1, 3, 5])
    p.add_argument("--store-weight", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--query-tf", nargs="+", default=["raw", "log", "binary"])
    args = p.parse_args()
    set_seed()

    catalog = load_json("catalog.json")
    id_to_idx = {c["item_id"]: i for i, c in enumerate(catalog)}
    train = load_json("train_gold.json")[:args.eval_size]
    queries = [query_text(x) for x in train]
    gold = np.array([id_to_idx[x["item_id"]] for x in train])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUT_DIR / "bm25_tuning.csv"
    new = not out.exists()
    with out.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["k1", "b", "title_w", "store_w", "query_tf", "n", "recall@10", "recall@100"])
        for tw, sw in itertools.product(args.title_weight, args.store_weight):
            docs = [product_text(c, tw, sw) for c in catalog]
            for k1, b in itertools.product(args.k1, args.b):
                bm25 = SparseBM25(k1, b).fit(docs)
                for qtf in args.query_tf:
                    t0 = time.time()
                    idx, _ = bm25.search(queries, 100, qtf)
                    r10, r100 = recall_at_k(gold, idx, 10), recall_at_k(gold, idx, 100)
                    w.writerow([k1, b, tw, sw, qtf, len(train), f"{r10:.4f}", f"{r100:.4f}"])
                    f.flush()
                    print(f"k1={k1} b={b} title_w={tw} store_w={sw} qtf={qtf}: "
                          f"R@10={r10:.4f} R@100={r100:.4f} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
