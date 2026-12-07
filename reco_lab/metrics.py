"""Evaluation metrics: RMSE, MAE, Precision@K, Recall@K.

Rating-prediction accuracy uses RMSE/MAE over held-out triples.
Ranking quality uses Precision@K / Recall@K with relevance defined as
a held-out rating >= 4 (the user actually liked the item), averaged
over users who have at least one relevant held-out item.
"""

from __future__ import annotations

import numpy as np

RELEVANCE_THRESHOLD = 4.0


def rmse(y_true, y_pred) -> float:
    """Root mean squared error."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.size == 0:
        return 0.0
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred) -> float:
    """Mean absolute error."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.size == 0:
        return 0.0
    return float(np.mean(np.abs(y_true - y_pred)))


def precision_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """Fraction of the top-K recommendations that are relevant.

    P@K = |recommended[:K] ∩ relevant| / K.  The denominator is K even
    when fewer than K items were recommended (a short list is penalised,
    the standard convention).
    """
    if k <= 0:
        raise ValueError("k must be positive")
    hits = len(set(recommended[:k]) & relevant)
    return hits / float(k)


def recall_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """Fraction of all relevant items recovered in the top-K.

    R@K = |recommended[:K] ∩ relevant| / |relevant|; 0.0 when the user
    has no relevant items.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    if not relevant:
        return 0.0
    hits = len(set(recommended[:k]) & relevant)
    return hits / float(len(relevant))


def global_mean_rmse(train: np.ndarray, test_triples) -> float:
    """RMSE of the trivial baseline: always predict the train mean."""
    observed = train[train > 0]
    mu = float(observed.mean()) if observed.size else 3.0
    return rmse([r for _, _, r in test_triples], [mu] * len(test_triples))


def evaluate_recommender(
    recommender,
    test_triples: list[tuple[int, int, float]],
    k: int = 10,
) -> dict:
    """Full evaluation of a fitted recommender on held-out triples.

    The recommender must provide ``predict(user, item) -> float`` and
    ``recommend(user, n) -> list[int]``.  Returns RMSE, MAE,
    Precision@K and Recall@K (ranking metrics macro-averaged over
    users with at least one relevant test item, rating >= 4).
    """
    y_true = [r for _, _, r in test_triples]
    y_pred = [recommender.predict(u, i) for u, i, _ in test_triples]

    relevant_by_user: dict[int, set[int]] = {}
    for u, i, r in test_triples:
        if r >= RELEVANCE_THRESHOLD:
            relevant_by_user.setdefault(u, set()).add(i)

    precisions, recalls = [], []
    for u, relevant in relevant_by_user.items():
        recs = recommender.recommend(u, k)
        precisions.append(precision_at_k(recs, relevant, k))
        recalls.append(recall_at_k(recs, relevant, k))

    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        f"precision@{k}": float(np.mean(precisions)) if precisions else 0.0,
        f"recall@{k}": float(np.mean(recalls)) if recalls else 0.0,
        "n_test": len(test_triples),
        "n_ranked_users": len(precisions),
    }
