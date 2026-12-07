"""Two-stage recommender: a two-tower retriever and a small re-ranker."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TwoTower(nn.Module):
    """User tower = attention-pooled recent watch history; item tower = id + genres.

    Both towers end in L2-normalised vectors, so retrieval is a dot product that
    an approximate-nearest-neighbour index could serve at scale.
    """

    def __init__(self, n_items: int, n_genres: int, dim: int = 64, max_len: int = 50):
        super().__init__()
        self.item_emb = nn.Embedding(n_items, dim, padding_idx=0)
        self.genre_proj = nn.Linear(n_genres, dim, bias=False)
        self.pos_emb = nn.Embedding(max_len, dim)
        self.attn = nn.Linear(dim, 1)
        self.user_mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
        self.item_mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
        self.log_temp = nn.Parameter(torch.tensor(2.5))  # exp(2.5) ~ 12
        nn.init.normal_(self.item_emb.weight, std=0.05)

    def item_raw(self, items: torch.Tensor, genres: torch.Tensor) -> torch.Tensor:
        return self.item_emb(items) + self.genre_proj(genres[items])

    def user_vec(self, hist: torch.Tensor, genres: torch.Tensor) -> torch.Tensor:
        mask = hist > 0
        x = self.item_raw(hist, genres) + self.pos_emb.weight[None, : hist.shape[1]]
        w = self.attn(x).squeeze(-1).masked_fill(~mask, -1e9)
        w = torch.softmax(w, dim=1) * mask.any(1, keepdim=True)
        pooled = (w.unsqueeze(-1) * x).sum(1)
        return F.normalize(self.user_mlp(pooled) + pooled, dim=-1)

    def item_vec(self, items: torch.Tensor, genres: torch.Tensor) -> torch.Tensor:
        raw = self.item_raw(items, genres)
        return F.normalize(self.item_mlp(raw) + raw, dim=-1)


def sampled_softmax_loss(u: torch.Tensor, v: torch.Tensor, temp: torch.Tensor,
                         log_q: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """In-batch softmax with log-Q correction for popularity sampling bias.

    Items in a batch appear in proportion to their popularity, so popular items get
    used as negatives too often; subtracting log(sampling prob) removes that bias.
    Duplicate targets in the batch are masked so an item is never its own negative.
    """
    logits = temp * (u @ v.T) - log_q[None, :]
    same = targets[:, None] == targets[None, :]
    eye = torch.eye(len(targets), dtype=torch.bool, device=u.device)
    logits = logits.masked_fill(same & ~eye, -1e9)
    return F.cross_entropy(logits, torch.arange(len(targets), device=u.device))


class Ranker(nn.Module):
    """Scores (user, candidate) pairs from a handful of interpretable features."""

    def __init__(self, n_feats: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_feats, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)
