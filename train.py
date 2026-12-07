"""Train and evaluate the two-stage recommender on MovieLens.

    python train.py --smoke                 # tiny run on ml-latest-small, CPU, ~1 min
    python train.py --dataset 25m --epochs 8  # full run (GPU)

Writes out/metrics.json and out/RESULTS.md.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from towerrec.data import build_split, history_matrix, load_raw
from towerrec.metrics import hit_rank, summarize
from towerrec.model import Ranker, TwoTower, sampled_softmax_loss

K = 100


def seen_mask_rows(split, users: np.ndarray, extra: np.ndarray | None):
    """(row, item) pairs to exclude: every training item, plus `extra` per user."""
    s, e = split.offsets[users], split.offsets[users + 1]
    lens = e - s
    rows = np.repeat(np.arange(len(users)), lens)
    pos = np.concatenate([np.arange(a, b) for a, b in zip(s, e)]) if len(users) else np.array([], int)
    items = split.seq[pos]
    if extra is not None:
        rows = np.concatenate([rows, np.arange(len(users))])
        items = np.concatenate([items, extra])
    return rows, items


@torch.no_grad()
def retrieve(model, split, genres, users, hist, extra_seen, device, chunk=2048):
    model.eval()
    all_items = torch.arange(split.n_items, device=device)
    item_v = model.item_vec(all_items, genres)
    top_items, top_scores = [], []
    for i in range(0, len(users), chunk):
        u = users[i:i + chunk]
        uv = model.user_vec(torch.as_tensor(hist[i:i + chunk], device=device), genres)
        scores = uv @ item_v.T
        scores[:, 0] = -1e9
        r, it = seen_mask_rows(split, u, None if extra_seen is None else extra_seen[i:i + chunk])
        scores[torch.as_tensor(r, device=device), torch.as_tensor(it, device=device)] = -1e9
        s, idx = scores.topk(K, dim=1)
        top_items.append(idx.cpu().numpy())
        top_scores.append(s.cpu().numpy())
    return np.concatenate(top_items), np.concatenate(top_scores)


def popularity_topk(split, users, extra_seen):
    order = np.argsort(-split.popularity)
    order = order[order != 0]
    out = np.zeros((len(users), K), np.int64)
    for row, u in enumerate(users):
        seen = set(split.seq[split.offsets[u]:split.offsets[u + 1]].tolist())
        if extra_seen is not None:
            seen.add(int(extra_seen[row]))
        picked = []
        for it in order:
            if it not in seen:
                picked.append(it)
                if len(picked) == K:
                    break
        out[row] = picked
    return out


def ranker_features(split, hist, cand, cand_scores):
    """Per (user, candidate): retrieval score, retrieval rank, popularity, genre match, history length."""
    g = split.item_genres
    prof = g[hist].sum(1)
    prof = prof / (np.linalg.norm(prof, axis=1, keepdims=True) + 1e-9)
    cg = g[cand]
    cg = cg / (np.linalg.norm(cg, axis=2, keepdims=True) + 1e-9)
    genre_match = np.einsum("ukg,ug->uk", cg, prof)
    pop = np.log1p(split.popularity[cand]) / np.log1p(split.popularity.max())
    rank = np.broadcast_to(np.arange(K) / K, cand.shape)
    hlen = np.broadcast_to(np.log1p((hist > 0).sum(1, keepdims=True)) / 4, cand.shape)
    return np.stack([cand_scores, rank, pop, genre_match, hlen], -1).astype(np.float32)


def train_ranker(feats, labels, device, epochs=3, seed=0):
    torch.manual_seed(seed)
    x = torch.as_tensor(feats.reshape(-1, feats.shape[-1]), device=device)
    y = torch.as_tensor(labels.reshape(-1).astype(np.float32), device=device)
    ranker = Ranker(x.shape[1]).to(device)
    opt = torch.optim.Adam(ranker.parameters(), lr=2e-3)
    pos_w = torch.tensor((len(y) - y.sum().item()) / max(y.sum().item(), 1), device=device)
    for _ in range(epochs):
        perm = torch.randperm(len(y), device=device)
        for i in range(0, len(y), 8192):
            b = perm[i:i + 8192]
            loss = F.binary_cross_entropy_with_logits(ranker(x[b]), y[b], pos_weight=pos_w.sqrt())
            opt.zero_grad()
            loss.backward()
            opt.step()
    return ranker


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="1m", choices=["small", "1m", "25m"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=50)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    if a.smoke:
        a.dataset, a.epochs, a.batch = "small", 1, 512

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    split = build_split(*load_raw(a.dataset))
    print(f"{a.dataset}: {split.n_users} users, {split.n_items - 1} items, "
          f"{len(split.seq)} training interactions ({time.time() - t0:.0f}s)", flush=True)

    genres = torch.as_tensor(split.item_genres, device=device)
    model = TwoTower(split.n_items, genres.shape[1], a.dim, a.max_len).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-5)
    log_pop = torch.as_tensor(np.log(split.popularity / split.popularity.sum() + 1e-12),
                              device=device, dtype=torch.float32)

    # every training position that has at least one earlier item is an example
    user_of = np.repeat(np.arange(split.n_users), np.diff(split.offsets))
    pos_in_user = np.arange(len(split.seq)) - split.offsets[user_of]
    examples = np.nonzero(pos_in_user >= 1)[0]
    steps = max(1, len(examples) // a.batch)
    if a.smoke:
        steps = min(steps, 30)

    users = np.arange(split.n_users)
    hist_val = history_matrix(split, users, a.max_len)
    hist_test = np.concatenate([hist_val[:, 1:], split.val[:, None]], 1)

    best, best_state, history = -1.0, None, []
    for ep in range(a.epochs):
        model.train()
        t_ep, total = time.time(), 0.0
        order = rng.permutation(examples)
        for st in range(steps):
            j = order[st * a.batch:(st + 1) * a.batch]
            u = user_of[j]
            hist = torch.as_tensor(history_matrix(split, u, a.max_len, upto=pos_in_user[j]), device=device)
            tgt = torch.as_tensor(split.seq[j], device=device)
            loss = sampled_softmax_loss(model.user_vec(hist, genres), model.item_vec(tgt, genres),
                                        model.log_temp.exp(), log_pop[tgt], tgt)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        top, _ = retrieve(model, split, genres, users, hist_val, None, device)
        m = summarize(hit_rank(top, split.val))
        history.append({"epoch": ep + 1, "loss": total / steps, **m, "seconds": time.time() - t_ep})
        print(json.dumps(history[-1]), flush=True)
        if m["recall@100"] > best:
            best = m["recall@100"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    # stage 1 on validation (ranker training data) and on test
    val_top, val_s = retrieve(model, split, genres, users, hist_val, None, device)
    t = time.time()
    test_top, test_s = retrieve(model, split, genres, users, hist_test, split.val, device)
    retrieve_ms = 1000 * (time.time() - t) / len(users)

    # stage 2: re-rank the 100 candidates
    ranker = train_ranker(ranker_features(split, hist_val, val_top, val_s),
                          val_top == split.val[:, None], device, epochs=1 if a.smoke else 3)
    with torch.no_grad():
        f = torch.as_tensor(ranker_features(split, hist_test, test_top, test_s), device=device)
        rs = ranker(f.reshape(-1, f.shape[-1])).reshape(f.shape[:2]).cpu().numpy()
    reranked = np.take_along_axis(test_top, np.argsort(-rs, axis=1), 1)

    pop = popularity_topk(split, users, split.val)
    results = {
        "dataset": a.dataset, "users": int(split.n_users), "items": int(split.n_items - 1),
        "train_interactions": int(len(split.seq)), "device": device,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "none",
        "popularity_baseline": summarize(hit_rank(pop, split.test)),
        "two_tower_retrieval": summarize(hit_rank(test_top, split.test)),
        "two_tower_plus_ranker": summarize(hit_rank(reranked, split.test)),
        "retrieval_ms_per_user": retrieve_ms, "epochs": history,
        "total_minutes": (time.time() - t0) / 60, "args": vars(a),
    }
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "metrics.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    rows = [("Most-popular baseline", "popularity_baseline"),
            ("Two-tower retrieval only", "two_tower_retrieval"),
            ("Two-tower + re-ranker", "two_tower_plus_ranker")]
    lines = [f"# Results: MovieLens {a.dataset}", "",
             f"{split.n_users:,} users, {split.n_items - 1:,} movies, leave-last-out test "
             f"(each user's most recent movie is hidden). Device: {results['gpu']}.", "",
             "| Model | Recall@10 | NDCG@10 | Recall@100 |", "|---|---|---|---|"]
    for name, key in rows:
        r = results[key]
        lines.append(f"| {name} | {r['recall@10']:.4f} | {r['ndcg@10']:.4f} | {r['recall@100']:.4f} |")
    lines += ["", f"Retrieval over all movies: {retrieve_ms:.3f} ms per user (batched).",
              f"Total run time: {results['total_minutes']:.1f} min."]
    with open(os.path.join(a.out, "RESULTS.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
