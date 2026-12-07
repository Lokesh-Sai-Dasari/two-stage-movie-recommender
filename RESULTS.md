Command: `python train.py --dataset 1m --epochs 8`  
Date: 2026-12-07  
Hardware: laptop, Intel Core i7-11800H CPU (no GPU used), Windows 11, Python 3.12

# Results: MovieLens 1m

6,040 users, 3,706 movies, leave-last-out test (each user's most recent movie is hidden). Device: none.

| Model | Recall@10 | NDCG@10 | Recall@100 |
|---|---|---|---|
| Most-popular baseline | 0.0353 | 0.0175 | 0.2131 |
| Two-tower retrieval only | 0.2877 | 0.1675 | 0.6401 |
| Two-tower + re-ranker | 0.2896 | 0.1688 | 0.6401 |

Retrieval over all movies: 0.044 ms per user (batched).
Total run time: 9.4 min.

The re-ranker's gain is tiny (+0.002 Recall@10). Its features are mostly signals the retriever already uses; the honest reading is that retrieval does nearly all the work here.

The MovieLens-25M configuration (`--dataset 25m`) is in the code but has not been run yet.
