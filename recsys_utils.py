"""Small helpers shared by the notebooks: data loading, splitting, models and metrics.

Notebook 01 builds each of these step by step; notebooks 02 and 03 import them from here.
"""

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize

DATA = Path(__file__).parent / "data"
URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"


def load_movielens():
    """Download MovieLens-1M once, return (ratings, movies). Ratings in the same second are ordered by a random tiebreak."""
    folder = DATA / "ml-1m"
    if not folder.exists():
        DATA.mkdir(exist_ok=True)
        with urllib.request.urlopen(URL) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extractall(DATA)
    ratings = pd.read_csv(folder / "ratings.dat", sep="::", engine="python",
                          names=["user_id", "item_id", "rating", "timestamp"])
    movies = pd.read_csv(folder / "movies.dat", sep="::", engine="python",
                         names=["item_id", "title", "genres"], encoding="latin-1")
    ratings["tiebreak"] = np.random.default_rng(0).permutation(len(ratings))
    return ratings, movies


def leave_last_out(pos):
    """Per user, by time: last positive = test, second last = validation, rest = train."""
    pos = pos.sort_values(["user_id", "timestamp", "tiebreak"])
    from_end = pos.groupby("user_id").cumcount(ascending=False)
    return pos[from_end >= 2], pos[from_end == 1], pos[from_end == 0]


class Index:
    """Maps raw user and item ids to matrix rows and columns, from the training data only."""

    def __init__(self, train):
        self.users = pd.Index(sorted(train.user_id.unique()))
        self.items = pd.Index(sorted(train.item_id.unique()))

    def matrix(self, df):
        """0/1 user x item matrix of the rows of df whose user and item are known."""
        u = self.users.get_indexer(df.user_id)
        i = self.items.get_indexer(df.item_id)
        keep = (u >= 0) & (i >= 0)
        X = csr_matrix((np.ones(keep.sum(), dtype=np.float32), (u[keep], i[keep])),
                       shape=(len(self.users), len(self.items)))
        X.data[:] = 1.0
        return X

    def holdout(self, df):
        """{user row: set of item columns} for held-out rows with a known user and item."""
        u = self.users.get_indexer(df.user_id)
        i = self.items.get_indexer(df.item_id)
        out = {}
        for uu, ii in zip(u, i):
            if uu >= 0 and ii >= 0:
                out.setdefault(uu, set()).add(ii)
        return out


def popularity(X):
    """Every model returns a function score(Xu, rows): users' history rows and their row numbers -> scores for every item."""
    pop = np.asarray(X.sum(axis=0)).ravel()
    return lambda Xu, rows: np.tile(pop, (Xu.shape[0], 1))


def item_knn(X, neighbours=100):
    """Cosine similarity between item columns, keeping each item's top neighbours."""
    Xn = normalize(X, axis=0)
    S = (Xn.T @ Xn).toarray()
    np.fill_diagonal(S, 0.0)
    if neighbours < S.shape[0]:
        cut = -np.partition(-S, neighbours - 1, axis=0)[neighbours - 1]
        S[S < cut[None, :]] = 0.0
    return lambda Xu, rows: np.asarray(Xu @ S)


def ease(X, lam=500.0):
    """EASE (Steck, 2019): closed-form item-item linear model."""
    G = (X.T @ X).toarray().astype(np.float64)
    G[np.diag_indices_from(G)] += lam
    P = np.linalg.inv(G)
    B = -P / np.diag(P)
    B[np.diag_indices_from(B)] = 0.0
    return lambda Xu, rows: np.asarray(Xu @ B)


def recommend(score_fn, X, users, k=10, batch=1000):
    """Top-k item columns for each user, never recommending items already in X."""
    out = []
    for start in range(0, len(users), batch):
        u = users[start:start + batch]
        Xu = X[u]
        s = score_fn(Xu, u).astype(np.float64)
        s[Xu.nonzero()] = -np.inf
        top = np.argpartition(-s, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(s, top, axis=1), axis=1)
        out.append(np.take_along_axis(top, order, axis=1))
    return np.vstack(out)


def evaluate(score_fn, X, holdout, k=10):
    """Mean recall@k and NDCG@k over users in holdout, ranking against the full catalogue."""
    users = np.array(sorted(holdout))
    return evaluate_recs(recommend(score_fn, X, users, k), users, holdout, k)


def evaluate_recs(recs, users, holdout, k=10):
    """Mean recall@k and NDCG@k for ready-made top-k lists (one row per user)."""
    discount = 1.0 / np.log2(np.arange(2, k + 2))
    recall, ndcg = [], []
    for u, row in zip(users, recs):
        rel = holdout[u]
        hit = np.array([i in rel for i in row])
        recall.append(hit.sum() / len(rel))
        ndcg.append((hit * discount).sum() / discount[:min(len(rel), k)].sum())
    return {f"recall@{k}": float(np.mean(recall)), f"ndcg@{k}": float(np.mean(ndcg))}


def coverage(recs, n_items):
    """Share of the catalogue that appears in at least one user's list."""
    return len(np.unique(recs)) / n_items
