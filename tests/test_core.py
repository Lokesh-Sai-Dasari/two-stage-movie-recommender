import numpy as np
import pandas as pd
import torch

from towerrec.data import build_split, history_matrix
from towerrec.metrics import hit_rank, ndcg_at, recall_at
from towerrec.model import TwoTower, sampled_softmax_loss


def toy():
    r = pd.DataFrame({"user": [1] * 6 + [2] * 5,
                      "item": [10, 20, 30, 40, 50, 60, 20, 30, 10, 70, 40],
                      "ts": list(range(6)) + list(range(5))})
    m = pd.DataFrame({"item": [10, 20, 30, 40, 50, 60, 70],
                      "genres": ["A", "B", "A|B", "C", "A", "C", "B"]})
    return build_split(r, m)


def test_leave_last_out_split():
    s = toy()
    assert s.n_users == 2 and s.n_items == 8
    # user 0: train 10,20,30,40 ; val 50 ; test 60  (ids are 1-based after remap)
    assert list(s.seq[s.offsets[0]:s.offsets[1]]) == [1, 2, 3, 4]
    assert s.val[0] == 5 and s.test[0] == 6
    assert s.popularity[0] == 0  # padding never counted


def test_history_has_no_future_items():
    s = toy()
    h = history_matrix(s, np.array([0, 0]), max_len=3, upto=np.array([2, 4]))
    assert list(h[0]) == [0, 1, 2]       # left-padded, stops before position 2
    assert list(h[1]) == [2, 3, 4]       # last three of the full training history


def test_metrics():
    top = np.array([[5, 6, 7], [1, 2, 3]])
    ranks = hit_rank(top, np.array([6, 9]))
    assert list(ranks) == [1, -1]
    assert recall_at(ranks, 2) == 0.5
    assert abs(ndcg_at(ranks, 10) - 0.5 / np.log2(3)) < 1e-9


def test_loss_masks_duplicate_targets_and_learns():
    torch.manual_seed(0)
    g = torch.zeros(8, 3)
    m = TwoTower(8, 3, dim=8, max_len=4)
    hist = torch.tensor([[0, 1, 2, 3], [0, 0, 4, 5], [0, 1, 2, 3]])
    tgt = torch.tensor([6, 7, 6])
    opt = torch.optim.Adam(m.parameters(), lr=0.05)
    losses = []
    for _ in range(40):
        loss = sampled_softmax_loss(m.user_vec(hist, g), m.item_vec(tgt, g), m.log_temp.exp(),
                                    torch.zeros(3), tgt)
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
    assert losses[-1] < losses[0]
