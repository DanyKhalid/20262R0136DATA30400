"""Fine-tune the e5 bi-encoder on train_gold.json with a listwise contrastive (InfoNCE) loss.

For each training instance, the 5 reviews are encoded separately and mean-pooled into one
instance embedding, exactly as at inference time (dense.py --query-mode mean). The instance
must score its gold product above:
  - the gold products of the other instances in the batch (in-batch negatives), and
  - one hard negative per instance, sampled from the top BM25 / zero-shot dense candidates
    (products that look similar but are wrong).
The softmax cross-entropy over these candidates is a listwise learning-to-rank objective.

Data split (fixed, shared with ltr.py):
  train_gold[0:16000]      fine-tune the bi-encoder
  train_gold[16000:20000]  never seen here; used to evaluate and to train the LTR reranker

Usage (GPU):
    python src/finetune_dense.py
    python src/finetune_dense.py --model intfloat/e5-large-v2 --out-name e5-large-v2-ft         --lr 1e-5 --grad-checkpoint
Output: OUTPUT_DIR/models/<out-name> (SentenceTransformer format, loadable by dense.py),
saved after every epoch.
"""
import argparse
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from utils import OUTPUT_DIR, load_json, set_seed, SEED

FT_END = 16000  # instances [0, FT_END) are used for fine-tuning


def product_text(item) -> str:
    fields = [item.get("title"), item.get("store"), item.get("features"), item.get("description")]
    return "passage: " + " | ".join(f for f in fields if f)


def hard_negative_pool(gold, runs, depth):
    """For every instance, the candidate indices (excluding gold) from the top `depth` of each run."""
    pools = []
    for i, g in enumerate(gold):
        cands = []
        for run in runs:
            cands.extend(int(c) for c in run[i, :depth] if c != g)
        pools.append(np.array(sorted(set(cands)), dtype=np.int64))
    return pools


def embed(model, texts, max_len):
    model.max_seq_length = max_len
    feats = {k: (v.to(model.device) if torch.is_tensor(v) else v)
             for k, v in model.tokenize(texts).items()}
    return F.normalize(model(feats)["sentence_embedding"], dim=-1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="intfloat/e5-base-v2")
    p.add_argument("--out-name", default="e5-base-v2-ft")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=32, help="instances per step")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--temperature", type=float, default=0.05)
    p.add_argument("--doc-len", type=int, default=256)
    p.add_argument("--query-len", type=int, default=128)
    p.add_argument("--neg-depth", type=int, default=30, help="sample hard negatives from top-N")
    p.add_argument("--neg-runs", nargs="+", default=["bm25", "dense_e5-base-v2_mean"])
    p.add_argument("--grad-checkpoint", action="store_true",
                   help="trade compute for memory (recommended for large models)")
    p.add_argument("--limit", type=int, default=0, help="debug: use only the first N instances")
    args = p.parse_args()
    set_seed()
    rng = np.random.default_rng(SEED)

    from sentence_transformers import SentenceTransformer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(args.model, device=device)
    model.max_seq_length = max(args.doc_len, args.query_len)
    if args.grad_checkpoint:
        model[0].auto_model.gradient_checkpointing_enable()

    catalog = load_json("catalog.json")
    docs = [product_text(c) for c in catalog]
    id_to_idx = {c["item_id"]: i for i, c in enumerate(catalog)}
    train = load_json("train_gold.json")[:FT_END]
    if args.limit:
        train = train[:args.limit]
    gold = np.array([id_to_idx[x["item_id"]] for x in train])
    reviews = [["query: " + r["text"] for r in x["reviews"]] for x in train]

    runs = []
    for name in args.neg_runs:
        d = np.load(OUTPUT_DIR / f"{name}_train_top100.npz")
        runs.append(d["idx"][:len(train)])
    pools = hard_negative_pool(gold, runs, args.neg_depth)
    print(f"Fine-tuning {args.model} on {len(train):,} instances, device={device}, "
          f"hard negatives from top-{args.neg_depth} of {args.neg_runs}")

    steps_per_epoch = math.ceil(len(train) / args.batch_size)
    total = steps_per_epoch * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warmup = max(1, int(0.1 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * max(0.0, (total - s) / max(1, total - warmup)))
    use_amp = device == "cuda"

    out = OUTPUT_DIR / "models" / (args.out_name + (f"_lim{args.limit}" if args.limit else ""))
    model.train()
    step, t0 = 0, time.time()
    for epoch in range(args.epochs):
        order = rng.permutation(len(train))
        running = 0.0
        for b in range(steps_per_epoch):
            batch = order[b * args.batch_size:(b + 1) * args.batch_size]
            n = len(batch)
            negs = np.array([rng.choice(pools[i]) if len(pools[i]) else rng.integers(len(docs))
                             for i in batch])
            cand_idx = np.concatenate([gold[batch], negs])  # positives first, then hard negatives
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                r = embed(model, [t for i in batch for t in reviews[i]], args.query_len)
                q = F.normalize(r.view(n, 5, -1).mean(dim=1), dim=-1)
                d = embed(model, [docs[j] for j in cand_idx], args.doc_len)
                logits = (q @ d.T).float() / args.temperature
            # mask candidates that are the same product as the instance's gold (false negatives)
            same = torch.from_numpy(cand_idx[None, :] == gold[batch][:, None]).to(logits.device)
            same[torch.arange(n), torch.arange(n)] = False
            logits = logits.masked_fill(same, float("-inf"))
            loss = F.cross_entropy(logits, torch.arange(n, device=logits.device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            running += loss.item()
            if step % 50 == 0 or b == steps_per_epoch - 1:
                print(f"epoch {epoch + 1} step {b + 1}/{steps_per_epoch} "
                      f"loss {running / (b + 1):.4f} lr {sched.get_last_lr()[0]:.2e} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        model.save(str(out))  # checkpoint every epoch, so a notebook shutdown loses at most one
        print(f"Saved epoch {epoch + 1} model to {out}", flush=True)
    model.eval()


if __name__ == "__main__":
    main()
