"""Dense retrieval with a pretrained bi-encoder (default: intfloat/e5-base-v2).

The model was checked for the honor code: E5's documented training data (CCPairs: Reddit,
StackExchange, Wikipedia, S2ORC, Common Crawl, news; fine-tuning on MS-MARCO, NQ, NLI)
contains no Amazon product data.

Products are encoded as "passage: title | store | features | description".
Each instance's five reviews are encoded in one of two ways (--query-mode):
  mean   - each review is encoded separately as "query: <review>", then the five
           normalized embeddings are averaged (default)
  concat - the five reviews are joined into one "query: ..." text (truncated at max length)

Embeddings are cached in OUTPUT_DIR/emb/, so a rerun after a notebook shutdown skips
whatever was already encoded.

Usage (GPU strongly recommended):
    python src/dense.py
    python src/dense.py --model intfloat/e5-large-v2 --query-mode concat
"""
import argparse
import os
import time

import numpy as np
import torch

from utils import OUTPUT_DIR, TOP_K, load_json, recall_at_k, set_seed, write_submission


def model_tag(name: str) -> str:
    return name.split("/")[-1]


def product_text(item) -> str:
    fields = [item.get("title"), item.get("store"), item.get("features"), item.get("description")]
    return "passage: " + " | ".join(f for f in fields if f)


def encode_cached(model, texts, path, batch_size, max_len):
    if path.exists():
        print(f"  loaded cached {path.name}")
        return np.load(path)
    model.max_seq_length = max_len
    t0 = time.time()
    emb = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                       convert_to_numpy=True, show_progress_bar=True).astype(np.float16)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, emb)
    print(f"  encoded {len(texts):,} texts -> {path.name} ({time.time() - t0:.0f}s)")
    return emb


def encode_queries(model, instances, mode, tag, split, args):
    path = OUTPUT_DIR / "emb" / f"{tag}_{split}_{mode}_q{args.query_len}.npy"
    if mode == "concat":
        texts = ["query: " + " ".join(r["text"] for r in x["reviews"]) for x in instances]
        return encode_cached(model, texts, path, args.batch_size, args.query_len)
    if path.exists():
        print(f"  loaded cached {path.name}")
        return np.load(path)
    texts = ["query: " + r["text"] for x in instances for r in x["reviews"]]
    per_review = encode_cached(model, texts, path.with_name(path.stem + "_reviews.npy"),
                               args.batch_size, args.query_len).astype(np.float32)
    q = per_review.reshape(len(instances), 5, -1).mean(axis=1)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    np.save(path, q.astype(np.float16))
    return q.astype(np.float16)


def search(q, d, top_n, device, batch=2048):
    d_t = torch.from_numpy(d).to(device)
    if device == "cpu":
        d_t = d_t.float()
    idx = np.zeros((len(q), top_n), dtype=np.int32)
    val = np.zeros((len(q), top_n), dtype=np.float32)
    for s in range(0, len(q), batch):
        q_t = torch.from_numpy(q[s:s + batch]).to(device).to(d_t.dtype)
        scores = q_t @ d_t.T
        v, i = torch.topk(scores.float(), top_n, dim=1)
        idx[s:s + batch], val[s:s + batch] = i.cpu().numpy(), v.cpu().numpy()
    return idx, val


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="intfloat/e5-base-v2")
    p.add_argument("--query-mode", choices=["mean", "concat"], default="mean")
    p.add_argument("--doc-len", type=int, default=256, help="max tokens per product")
    p.add_argument("--query-len", type=int, default=128,
                   help="max tokens per review (mean) or per joined query (concat)")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--top-n", type=int, default=100)
    p.add_argument("--limit", type=int, default=0, help="debug: use only the first N of each file")
    p.add_argument("--eval-only", action="store_true")
    args = p.parse_args()
    set_seed()

    from sentence_transformers import SentenceTransformer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(args.model, device=device)
    if device == "cuda":
        model.half()
    tag = model_tag(args.model) + (f"_lim{args.limit}" if args.limit else "")
    print(f"Model {args.model} on {device}")

    catalog = load_json("catalog.json")
    train = load_json("train_gold.json")
    test = load_json("test_queries.json")
    if args.limit:
        gold_ids = {x["item_id"] for x in train[:args.limit]}
        catalog = [c for c in catalog if c["item_id"] in gold_ids] + \
                  [c for c in catalog if c["item_id"] not in gold_ids][:args.limit * 4]
        train, test = train[:args.limit], test[:args.limit]
    item_ids = np.array([c["item_id"] for c in catalog])
    id_to_idx = {iid: i for i, iid in enumerate(item_ids)}

    print("Encoding products")
    d = encode_cached(model, [product_text(c) for c in catalog],
                      OUTPUT_DIR / "emb" / f"{tag}_catalog_d{args.doc_len}.npy",
                      args.batch_size, args.doc_len)

    print("Encoding train queries")
    q = encode_queries(model, train, args.query_mode, tag, "train", args)
    idx, val = search(q, d, args.top_n, device)
    gold = np.array([id_to_idx[x["item_id"]] for x in train])
    print(f"[train n={len(train):,}] Recall@10 = {recall_at_k(gold, idx, 10):.4f} | "
          f"Recall@{args.top_n} = {recall_at_k(gold, idx, args.top_n):.4f} | "
          f"model={args.model} query_mode={args.query_mode} doc_len={args.doc_len} "
          f"query_len={args.query_len}")
    held = slice(16000, None)  # never used for fine-tuning (see finetune_dense.py)
    if len(train) > 16000:
        print(f"[held-out train[16000:] n={len(gold[held]):,}] Recall@10 = "
              f"{recall_at_k(gold[held], idx[held], 10):.4f} | Recall@{args.top_n} = "
              f"{recall_at_k(gold[held], idx[held], args.top_n):.4f}")
    if args.eval_only:
        return
    name = f"dense_{tag}_{args.query_mode}"
    np.savez_compressed(OUTPUT_DIR / f"{name}_train_top{args.top_n}.npz", idx=idx, scores=val,
                        query_ids=np.array([x["query_id"] for x in train]))

    print("Encoding test queries")
    q = encode_queries(model, test, args.query_mode, tag, "test", args)
    idx, val = search(q, d, args.top_n, device)
    qids = [x["query_id"] for x in test]
    np.savez_compressed(OUTPUT_DIR / f"{name}_test_top{args.top_n}.npz", idx=idx, scores=val,
                        query_ids=np.array(qids))
    if not args.limit:
        student_id = os.environ.get("STUDENT_ID", "2024320348")
        write_submission(qids, item_ids[idx[:, :TOP_K]].tolist(),
                         OUTPUT_DIR / f"{student_id}_{name}.csv", catalog_ids=item_ids)


if __name__ == "__main__":
    main()
