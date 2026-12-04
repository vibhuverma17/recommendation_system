# Recommendation and ranking systems

How recommenders are built and evaluated, from a data-science perspective: a theory page plus three notebooks on real data.

**Read the guide:** [Recommendation and ranking systems, end to end](https://vibhuverma17.github.io/recommendation_system/)

- **Part I · Foundations:** the user-item matrix, implicit feedback, time-based splits, popularity and EASE baselines, item-kNN, matrix factorization (SGD and implicit ALS), content-based and hybrid models, cold start.
- **Part II · Ranking and deep models:** pointwise, pairwise (BPR) and listwise losses, two-tower retrieval with in-batch negatives, the candidate-then-rank funnel, LambdaMART and feature engineering, DeepFM and DCN, SASRec and BERT4Rec, LLMs in recommendation.
- **Part III · Evaluation and beyond accuracy:** precision, recall, MAP, MRR and NDCG, sampled-metric pitfalls, coverage, diversity, novelty and MMR re-ranking, position bias, IPS and off-policy evaluation, bandits, and the whole pipeline as a checklist.

The page is theory only: every part works the maths through with real numbers and ends with key takeaways and a self-check. Four in-browser playgrounds: matrix factorization, ranking metrics, MMR diversity and a bandit simulation.

## Notebooks

All three use [MovieLens-1M](https://grouplens.org/datasets/movielens/1m/): 1,000,209 ratings of 3,706 movies by 6,040 users. Ratings of 4–5 stars count as likes.

| Notebook | What it does | Result |
|---|---|---|
| [01 · Build a recommender](01_build_recommender.ipynb) | Explore the data, split by time (each user's last like is test), build popularity, item-kNN and EASE, evaluate against the full catalogue | Test recall@10: popularity 0.039, item-kNN 0.074, EASE 0.100 |
| [02 · A method for improving it](02_improve.ipynb) | Measure → diagnose → one hypothesis → one change → keep only if validation improves → test once. Tries tuning, recency-weighted history and a second-stage ranker | Test NDCG@10 from 0.049 to 0.091 (+86%), mostly from weighting recent likes |
| [03 · A self-improving recommender](03_self_improving.ipynb) | Replays May–October 2000 two weeks at a time. Each round it retrains, re-tunes itself across 11 configurations and switches model only if the challenger wins by 5% | NDCG@10 +19% over a static model, +8% over retraining alone |

Shared helpers (data loading, models, metrics) are in [`recsys_utils.py`](recsys_utils.py).

### Run them

```bash
uv sync
uv run jupyter lab
```

The dataset (6 MB) downloads into `data/` on first run. Each notebook runs in a few minutes on a laptop.

A companion to [nn2llms](https://github.com/vibhuverma17/nn2llms).
