# Recommendation and ranking systems

How recommenders are built and evaluated, from a data-science perspective: a theory page plus three notebooks on real data.

**Read the guide:** [Recommendation and ranking systems, end to end](https://vibhuverma17.github.io/recommendation_system/)

- **Part I · Foundations:** the user-item matrix, implicit feedback, time-based splits, popularity and EASE baselines, item-kNN, matrix factorization (SGD and implicit ALS), content-based and hybrid models, cold start.
- **Part II · Ranking and deep models:** pointwise, pairwise (BPR) and listwise losses, two-tower retrieval with in-batch negatives, the candidate-then-rank funnel, LambdaMART and feature engineering, DeepFM and DCN, SASRec and BERT4Rec, LLMs in recommendation.
- **Part III · Evaluation and beyond accuracy:** precision, recall, MAP, MRR and NDCG, sampled-metric pitfalls, coverage, diversity, novelty and MMR re-ranking, position bias, IPS and off-policy evaluation, bandits, and the whole pipeline as a checklist.

The page is theory only: every part works the maths through with real numbers and ends with key takeaways and a self-check. Four in-browser playgrounds: matrix factorization, ranking metrics, MMR diversity and a bandit simulation.

## Notebooks

All three use [MovieLens-1M](https://grouplens.org/datasets/movielens/1m/): 1,000,209 ratings of 3,706 movies by 6,040 users. Ratings of 4–5 stars count as likes.

| Notebook | What it covers | Result (test set) |
|---|---|---|
| [01 · Build a recommender](01_build_recommender.ipynb) | Implicit feedback, sparsity and the long tail; a time-based split (and why ties in timestamps leak); precision, recall, MAP, MRR and NDCG; popularity, item-kNN and EASE; matrix factorization with implicit ALS (and folding in new users) and with BPR (a pairwise ranking loss); learned movie embeddings | Recall@10: popularity 0.042, item-kNN 0.083, ALS 0.097, EASE 0.108 |
| [02 · A method for improving it](02_improve.ipynb) | Measure → diagnose → one hypothesis → one change → keep only if validation improves → test once. Error analysis by segment; tuning; recency-weighted history; a two-stage candidate + ranker pipeline with feature importance; a SASRec Transformer. Then cold start (content-based and hybrid) and diversity re-ranking with MMR (diversity, novelty, coverage) | NDCG@10 from 0.053 (EASE) to 0.094 (+ recency) to 0.143 (SASRec) |
| [03 · A self-improving recommender](03_self_improving.ipynb) | Replays May–October 2000 two weeks at a time: retrain every round, re-tune across 11 configurations, promote a challenger only if it wins by 5%. Then learning from your own traffic: exploration with greedy, ε-greedy and Thompson sampling, and position bias corrected with inverse propensity scoring. Ends with a map of every concept to its notebook section and page part | NDCG@10 +15% over a model that is never retrained; Thompson sampling loses 3× fewer likes than greedy; IPS recovers true like rates to within 0.01 |

Shared helpers (data loading, models, metrics) are in [`recsys_utils.py`](recsys_utils.py).

### Run them

```bash
uv sync
uv run jupyter lab
```

The dataset (6 MB) downloads into `data/` on first run. Notebooks 01 and 03 run in a few minutes; 02 trains SASRec for about 5 minutes on an Apple GPU (longer on a CPU). Every notebook is saved with its outputs, so you can read the results on GitHub without running anything.

A companion to [nn2llms](https://github.com/vibhuverma17/nn2llms).
