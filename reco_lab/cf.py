"""Neighbourhood collaborative filtering and the popularity baseline.

User-based CF (Herlocker et al., 1999) predicts with a similarity-
weighted, mean-centred average over the k nearest neighbours who rated
the item:

    r_hat_ui = mean_u + sum_v sim(u,v) * (r_vi - mean_v) / sum_v |sim(u,v)|

Item-based CF (Sarwar et al., 2001) uses a similarity-weighted average
of the target user's own ratings of similar items:

    r_hat_ui = sum_j sim(i,j) * r_uj / sum_j |sim(i,j)|

Both fall back gracefully: no usable neighbours -> item mean ->
user mean -> global mean.  Cold-start users (no train ratings) receive
the popularity ranking: items ordered by a Bayesian-average score
(sum of ratings + m * global mean) / (count + m), which rewards items
that are both well rated and frequently rated.
"""

from __future__ import annotations

import numpy as np

from .data import RATING_MAX, RATING_MIN, global_mean_of
from .similarity import item_similarity, user_similarity


def _clip(rating: float) -> float:
    return float(min(RATING_MAX, max(RATING_MIN, rating)))


class _BaseRecommender:
    """Shared bookkeeping: means, seen sets, popularity fallback."""

    def __init__(self, train: np.ndarray):
        self.train = np.array(train, dtype=float)
        self.n_users, self.n_items = self.train.shape
        self.global_mean = global_mean_of(self.train)
        counts_u = np.count_nonzero(self.train, axis=1)
        counts_i = np.count_nonzero(self.train, axis=0)
        sums_u = self.train.sum(axis=1)
        sums_i = self.train.sum(axis=0)
        self.user_counts = counts_u
        self.item_counts = counts_i
        self.user_means = np.where(
            counts_u > 0, sums_u / np.maximum(counts_u, 1), self.global_mean
        )
        self.item_means = np.where(
            counts_i > 0, sums_i / np.maximum(counts_i, 1), self.global_mean
        )
        # Bayesian-average popularity score (shrinkage m = 5 ratings).
        m = 5.0
        self.popularity_scores = (sums_i + m * self.global_mean) / (counts_i + m)
        self._popularity_order = list(
            np.argsort(-self.popularity_scores, kind="stable")
        )

    def is_cold_user(self, user: int) -> bool:
        return (
            user < 0
            or user >= self.n_users
            or int(self.user_counts[user]) == 0
        )

    def is_cold_item(self, item: int) -> bool:
        return (
            item < 0
            or item >= self.n_items
            or int(self.item_counts[item]) == 0
        )

    def fallback_predict(self, user: int, item: int) -> float:
        """Item mean if the item is known, else user mean, else global."""
        if not self.is_cold_item(item):
            return _clip(float(self.item_means[item]))
        if not self.is_cold_user(user):
            return _clip(float(self.user_means[user]))
        return _clip(self.global_mean)

    def popularity_recommend(self, user: int, n: int) -> list[int]:
        rated = set()
        if 0 <= user < self.n_users:
            rated = set(int(i) for i in np.flatnonzero(self.train[user] > 0))
        return [int(i) for i in self._popularity_order if int(i) not in rated][:n]

    def _rank_by_prediction(self, user: int, n: int) -> list[int]:
        rated = set(int(i) for i in np.flatnonzero(self.train[user] > 0))
        scored = [
            (self.predict(user, i), -i, i)
            for i in range(self.n_items)
            if i not in rated
        ]
        scored.sort(reverse=True)
        return [i for _, _, i in scored[:n]]

    def recommend(self, user: int, n: int = 10) -> list[int]:
        if self.is_cold_user(user):
            return self.popularity_recommend(user, n)
        return self._rank_by_prediction(user, n)


class PopularityRecommender(_BaseRecommender):
    """Non-personalised baseline: everybody gets the popular items."""

    def predict(self, user: int, item: int) -> float:
        return self.fallback_predict(user, item)

    def recommend(self, user: int, n: int = 10) -> list[int]:
        return self.popularity_recommend(user, n)


class GlobalMeanRecommender(_BaseRecommender):
    """Trivial baseline: always predict the global mean."""

    def predict(self, user: int, item: int) -> float:
        return _clip(self.global_mean)

    def recommend(self, user: int, n: int = 10) -> list[int]:
        return self.popularity_recommend(user, n)


class UserBasedCF(_BaseRecommender):
    """User-based k-NN collaborative filtering."""

    def __init__(
        self,
        train: np.ndarray,
        k: int = 20,
        metric: str = "pearson",
        min_overlap: int = 2,
    ):
        super().__init__(train)
        self.k = k
        self.metric = metric
        self.sims = user_similarity(
            self.train, metric=metric, min_overlap=min_overlap
        )

    def predict(self, user: int, item: int) -> float:
        if self.is_cold_user(user) or self.is_cold_item(item):
            return self.fallback_predict(user, item)
        raters = np.flatnonzero(self.train[:, item] > 0)
        neighbours = []
        for v in raters:
            if v == user:
                continue
            s = float(self.sims[user, v])
            if s > 0.0:
                neighbours.append((s, int(v)))
        if not neighbours:
            return self.fallback_predict(user, item)
        neighbours.sort(reverse=True)
        neighbours = neighbours[: self.k]
        numerator = sum(
            s * (float(self.train[v, item]) - float(self.user_means[v]))
            for s, v in neighbours
        )
        denominator = sum(abs(s) for s, _ in neighbours)
        if denominator == 0.0:
            return self.fallback_predict(user, item)
        return _clip(float(self.user_means[user]) + numerator / denominator)


class ItemBasedCF(_BaseRecommender):
    """Item-based k-NN collaborative filtering."""

    def __init__(
        self,
        train: np.ndarray,
        k: int = 20,
        metric: str = "cosine",
        min_overlap: int = 2,
    ):
        super().__init__(train)
        self.k = k
        self.metric = metric
        self.sims = item_similarity(
            self.train, metric=metric, min_overlap=min_overlap
        )

    def predict(self, user: int, item: int) -> float:
        if self.is_cold_user(user) or self.is_cold_item(item):
            return self.fallback_predict(user, item)
        rated = np.flatnonzero(self.train[user] > 0)
        neighbours = []
        for j in rated:
            if j == item:
                continue
            s = float(self.sims[item, j])
            if s > 0.0:
                neighbours.append((s, int(j)))
        if not neighbours:
            return self.fallback_predict(user, item)
        neighbours.sort(reverse=True)
        neighbours = neighbours[: self.k]
        numerator = sum(
            s * float(self.train[user, j]) for s, j in neighbours
        )
        denominator = sum(abs(s) for s, _ in neighbours)
        if denominator == 0.0:
            return self.fallback_predict(user, item)
        return _clip(numerator / denominator)
