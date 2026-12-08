"""Shared helpers: seeding, data loading, evaluation, and submission writing."""
import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data"))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", ROOT / "outputs"))
TOP_K = 10
SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Fix every random seed, as the project guidelines require."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_json(name: str):
    with (DATA_DIR / name).open("r", encoding="utf-8") as f:
        return json.load(f)


def load_all():
    """Return (catalog, train_gold, test_queries, taxonomy)."""
    catalog = load_json("catalog.json")
    train = load_json("train_gold.json")
    test = load_json("test_queries.json")
    with (DATA_DIR / "category_taxonomy.txt").open("r", encoding="utf-8") as f:
        taxonomy = [line.strip() for line in f if line.strip()]
    return catalog, train, test, taxonomy


def recall_at_k(gold_ids, ranked_lists, k: int = TOP_K) -> float:
    """Fraction of queries whose gold item appears in the top-k list."""
    hits = sum(g in r[:k] for g, r in zip(gold_ids, ranked_lists))
    return hits / len(gold_ids)


def write_submission(query_ids, ranked_lists, path, catalog_ids=None) -> None:
    """Write the Kaggle CSV (query_id, item_id_1..item_id_10) and validate it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    catalog_set = set(catalog_ids) if catalog_ids is not None else None
    fieldnames = ["query_id"] + [f"item_id_{r}" for r in range(1, TOP_K + 1)]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for qid, items in zip(query_ids, ranked_lists):
            items = list(items)[:TOP_K]
            assert len(items) == TOP_K and len(set(items)) == TOP_K, qid
            if catalog_set is not None:
                assert all(i in catalog_set for i in items), qid
            row = {"query_id": qid}
            row.update({f"item_id_{r}": i for r, i in enumerate(items, 1)})
            writer.writerow(row)
    print(f"Saved {len(query_ids):,} predictions to {path}")
