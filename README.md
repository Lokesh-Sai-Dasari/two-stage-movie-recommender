# Two-stage movie recommender

Most large recommendation systems work in two steps. A fast **retrieval** model narrows millions of items down to about a hundred candidates per user. Then a **ranking** model orders that short list. This repo builds both steps on the public MovieLens dataset and measures them honestly. Each user's most recent movie is hidden, and the system has to find it among every movie in the catalogue, not among a small sampled list.

## How it works

- **Retrieval (two-tower model).** The *user tower* reads the user's last 50 movies, weights them with a learned attention score, and turns them into one vector. The *item tower* turns each movie's id and genres into a vector in the same space. A user's candidates are the movies whose vectors point the same way, which is just a dot product and could be served by a nearest-neighbour index. It is trained with in-batch softmax plus a log-Q correction. Popular movies show up as negatives more often than they should, and the correction removes that bias.
- **Re-ranking.** A small neural network re-scores the 100 retrieved movies. It uses the retrieval score, the retrieval rank, the movie's popularity, how well the movie's genres match the user's history, and the length of the history. It is trained on the validation split (the second-to-last movie per user) and tested on the last movie.
- **Baseline.** Recommend the most popular movies the user has not seen yet.
- **No leakage.** Training examples use only the movies watched *before* the target, and every movie a user has already rated is removed from their candidates.

## Run it

```
pip install -r requirements.txt
python train.py --smoke                    # ~1 min on CPU (ml-latest-small)
python train.py --dataset 1m --epochs 8    # MovieLens-1M, a few minutes on CPU
python train.py --dataset 25m --epochs 8   # MovieLens-25M (162k users), GPU recommended; not run yet
pytest -q
```

Results go to `out/metrics.json` and `out/RESULTS.md`. A CI file is in `ci/github-actions.yml`. Copy it to `.github/workflows/` to enable it.

## Results

See [RESULTS.md](RESULTS.md).

## Data

MovieLens by GroupLens Research (F. Maxwell Harper and Joseph A. Konstan, 2015, *The MovieLens Datasets: History and Context*, ACM TiiS). The data is downloaded at run time and is not redistributed here.

Built with AI pair-programming (Claude Code); I reviewed and ran it.
