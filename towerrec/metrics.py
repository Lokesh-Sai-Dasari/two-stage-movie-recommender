"""Ranking metrics for one held-out item per user."""
from __future__ import annotations

import numpy as np


def hit_rank(topk: np.ndarray, target: np.ndarray) -> np.ndarray:
    """0-based position of each user's target in their top-k list, or -1 if absent."""
    match = topk == target[:, None]
    return np.where(match.any(1), match.argmax(1), -1)


def recall_at(ranks: np.ndarray, k: int) -> float:
    return float(np.mean((ranks >= 0) & (ranks < k)))


def ndcg_at(ranks: np.ndarray, k: int) -> float:
    ok = (ranks >= 0) & (ranks < k)
    gains = np.zeros(len(ranks))
    gains[ok] = 1.0 / np.log2(ranks[ok] + 2)
    return float(gains.mean())


def summarize(ranks: np.ndarray) -> dict[str, float]:
    return {"recall@10": recall_at(ranks, 10), "recall@100": recall_at(ranks, 100),
            "ndcg@10": ndcg_at(ranks, 10)}
