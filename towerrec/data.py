"""Download MovieLens, build per-user watch sequences, and split leave-last-out.

Each user's ratings are sorted by time. The last item is the test target, the
second-to-last is the validation target, and everything before that is training
history. Any rating counts as an interaction (implicit feedback).
"""
from __future__ import annotations

import io
import os
import ssl
import urllib.request
import zipfile
from dataclasses import dataclass

import certifi
import numpy as np
import pandas as pd

URLS = {
    "small": "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip",
    "1m": "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
    "25m": "https://files.grouplens.org/datasets/movielens/ml-25m.zip",
}


def _download(name: str, cache: str) -> str:
    os.makedirs(cache, exist_ok=True)
    folder = os.path.join(cache, name)
    if os.path.isdir(folder):
        return folder
    print(f"downloading MovieLens {name} ...", flush=True)
    # certifi's bundle has the root this host chains to; some OS stores do not
    ctx = ssl.create_default_context(cafile=certifi.where())
    raw = urllib.request.urlopen(URLS[name], context=ctx, timeout=600).read()
    zipfile.ZipFile(io.BytesIO(raw)).extractall(folder)
    return folder


def load_raw(name: str, cache: str = "data") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (ratings[user, item, ts], movies[item, genres]) with raw ids."""
    folder = _download(name, cache)
    sub = os.path.join(folder, os.listdir(folder)[0])
    if name == "1m":
        r = pd.read_csv(os.path.join(sub, "ratings.dat"), sep="::", engine="python",
                        names=["user", "item", "rating", "ts"], encoding="latin-1")
        m = pd.read_csv(os.path.join(sub, "movies.dat"), sep="::", engine="python",
                        names=["item", "title", "genres"], encoding="latin-1")
    else:
        r = pd.read_csv(os.path.join(sub, "ratings.csv")).rename(
            columns={"userId": "user", "movieId": "item", "timestamp": "ts"})
        m = pd.read_csv(os.path.join(sub, "movies.csv")).rename(columns={"movieId": "item"})
    return r[["user", "item", "ts"]], m[["item", "genres"]]


@dataclass
class Split:
    n_users: int
    n_items: int            # item index 0 is padding, real items are 1..n_items-1
    seq: np.ndarray         # all training items, concatenated per user (time order)
    offsets: np.ndarray     # seq[offsets[u]:offsets[u+1]] is user u's training history
    val: np.ndarray         # validation target per user
    test: np.ndarray        # test target per user
    item_genres: np.ndarray  # (n_items, n_genres) multi-hot
    popularity: np.ndarray  # training interaction count per item


def build_split(ratings: pd.DataFrame, movies: pd.DataFrame, min_len: int = 5) -> Split:
    counts = ratings.groupby("user").size()
    ratings = ratings[ratings.user.isin(counts[counts >= min_len].index)]
    ratings = ratings.sort_values(["user", "ts", "item"], kind="stable")
    item_ids = {it: i + 1 for i, it in enumerate(sorted(ratings.item.unique()))}
    user_ids = {u: i for i, u in enumerate(sorted(ratings.user.unique()))}
    items = ratings.item.map(item_ids).to_numpy(np.int64)
    users = ratings.user.map(user_ids).to_numpy(np.int64)

    n_users, n_items = len(user_ids), len(item_ids) + 1
    starts = np.searchsorted(users, np.arange(n_users))
    ends = np.append(starts[1:], len(users))
    test = items[ends - 1]
    val = items[ends - 2]
    keep = np.ones(len(items), bool)
    keep[ends - 1] = False
    keep[ends - 2] = False
    seq = items[keep]
    lengths = (ends - starts) - 2
    offsets = np.concatenate([[0], np.cumsum(lengths)])

    genres = sorted({g for gs in movies.genres for g in gs.split("|")})
    gidx = {g: i for i, g in enumerate(genres)}
    item_genres = np.zeros((n_items, len(genres)), np.float32)
    for it, gs in zip(movies.item, movies.genres):
        if it in item_ids:
            for g in gs.split("|"):
                item_genres[item_ids[it], gidx[g]] = 1.0
    popularity = np.bincount(seq, minlength=n_items).astype(np.float64)
    return Split(n_users, n_items, seq, offsets, val, test, item_genres, popularity)


def history_matrix(split: Split, users: np.ndarray, max_len: int, upto: np.ndarray | None = None) -> np.ndarray:
    """Most recent `max_len` training items for each user (0-padded on the left).

    `upto[i]` optionally cuts user i's history at that position (exclusive), which is
    how training builds "history before the target" examples without leaking the target.
    """
    s = split.offsets[users]
    e = split.offsets[users + 1] if upto is None else s + upto
    idx = e[:, None] - max_len + np.arange(max_len)[None, :]
    valid = idx >= s[:, None]
    out = np.where(valid, split.seq[np.clip(idx, 0, len(split.seq) - 1)], 0)
    return out.astype(np.int64)
