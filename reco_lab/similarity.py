"""Cosine similarity and Pearson correlation for sparse ratings.

Ratings matrices use 0 for "not rated".  Pairwise similarities are
computed over co-rated entries only, following Herlocker et al. (1999):
Pearson correlation is mean-centred over the co-rated subset, which
makes it invariant to a user's personal rating offset (a strict rater
and a generous rater can still correlate perfectly).
"""

from __future__ import annotations

import numpy as np


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine of the angle between two dense vectors, in [-1, 1].

    Returns 0.0 when either vector has zero norm (no direction to
    compare), rather than dividing by zero.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def pearson_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation of two dense vectors, in [-1, 1].

    Mean-centred cosine.  Invariant to adding a constant to either
    vector and to positive rescaling.  Returns 0.0 for constant vectors
    (zero variance carries no correlational signal).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a_centred = a - a.mean()
    b_centred = b - b.mean()
    return cosine_similarity(a_centred, b_centred)


def _pair_similarity(
    x: np.ndarray, y: np.ndarray, metric: str, min_overlap: int
) -> float:
    """Similarity of two sparse rating vectors over co-rated entries."""
    both = (x > 0) & (y > 0)
    if int(both.sum()) < min_overlap:
        return 0.0
    xv, yv = x[both], y[both]
    if metric == "cosine":
        return cosine_similarity(xv, yv)
    if metric == "pearson":
        return pearson_correlation(xv, yv)
    raise ValueError(f"unknown metric: {metric!r}")


def pairwise_similarity(
    matrix: np.ndarray, metric: str = "pearson", min_overlap: int = 2
) -> np.ndarray:
    """Similarity between every pair of rows of a ratings matrix.

    Pairs with fewer than ``min_overlap`` co-rated entries get
    similarity 0.0 (treated as unrelated — too little evidence).
    The diagonal is 1.0 for rows with at least ``min_overlap`` ratings.
    """
    n = matrix.shape[0]
    sims = np.zeros((n, n), dtype=float)
    for a in range(n):
        sims[a, a] = 1.0 if int(np.count_nonzero(matrix[a])) >= min_overlap else 0.0
        for b in range(a + 1, n):
            s = _pair_similarity(matrix[a], matrix[b], metric, min_overlap)
            sims[a, b] = s
            sims[b, a] = s
    return sims


def user_similarity(
    ratings: np.ndarray, metric: str = "pearson", min_overlap: int = 2
) -> np.ndarray:
    """(n_users, n_users) similarity matrix."""
    return pairwise_similarity(ratings, metric=metric, min_overlap=min_overlap)


def item_similarity(
    ratings: np.ndarray, metric: str = "cosine", min_overlap: int = 2
) -> np.ndarray:
    """(n_items, n_items) similarity matrix (rows of the transpose)."""
    return pairwise_similarity(
        ratings.T, metric=metric, min_overlap=min_overlap
    )
