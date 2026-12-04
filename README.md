# Recommendation and ranking systems

An end-to-end guide to recommendation and ranking systems from a data-science perspective, in one page.

**Read it:** [vibhuverma17.github.io/recommendation_system](https://vibhuverma17.github.io/recommendation_system/)

- **Part I · Foundations:** the user-item matrix, implicit feedback, time-based splits, popularity and EASE baselines, item-kNN, matrix factorization (SGD and implicit ALS), content-based and hybrid models, cold start.
- **Part II · Ranking and deep models:** pointwise, pairwise (BPR) and listwise losses, two-tower retrieval with in-batch negatives, the candidate-then-rank funnel, LambdaMART and feature engineering, DeepFM and DCN, SASRec and BERT4Rec, LLMs in recommendation.
- **Part III · Evaluation and beyond accuracy:** precision, recall, MAP, MRR and NDCG, sampled-metric pitfalls, coverage, diversity, novelty and MMR re-ranking, position bias, IPS and off-policy evaluation, bandits, and the whole pipeline as a checklist.

Theory only, no code: every part has the maths worked through with real numbers, key takeaways and a self-check. Four in-browser playgrounds: matrix factorization, ranking metrics, MMR diversity and a bandit simulation.

Open `index.html` in a browser; it has no dependencies. A companion to [nn2llms](https://github.com/vibhuverma17/nn2llms).
