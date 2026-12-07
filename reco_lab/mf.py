"""Matrix factorization trained by stochastic gradient descent.

Model (Koren, Bell & Volinsky, 2009):

    r_hat_ui = mu + b_u + b_i + p_u . q_i

trained by minimising the regularised squared error over observed
ratings:

    sum_(u,i) (r_ui - r_hat_ui)^2 + lambda * (||p_u||^2 + ||q_i||^2
                                              + b_u^2 + b_i^2)

SGD updates per observed rating (e_ui = r_ui - r_hat_ui):

    b_u += lr * (e_ui - lambda * b_u)
    b_i += lr * (e_ui - lambda * b_i)
    p_u += lr * (e_ui * q_i - lambda * p_u)
    q_i += lr * (e_ui * p_u - lambda * q_i)      (p_u before its update)

Updates are shuffled each epoch with a seeded RNG, so training is fully
deterministic for a given seed.  Train/test RMSE are recorded after
every epoch (the learning curve).  Cold users/items fall back to the
known bias terms and, for recommendation, to the popularity ranking.
"""

from __future__ import annotations

import numpy as np

from .cf import _BaseRecommender, _clip
from .data import matrix_triples
from .metrics import rmse


class MatrixFactorization(_BaseRecommender):
    """Biased matrix factorization with SGD training."""

    def __init__(
        self,
        train: np.ndarray,
        n_factors: int = 12,
        lr: float = 0.02,
        reg: float = 0.05,
        epochs: int = 100,
        seed: int = 42,
        init_scale: float = 0.1,
    ):
        super().__init__(train)
        self.n_factors = n_factors
        self.lr = lr
        self.reg = reg
        self.epochs = epochs
        self.seed = seed
        self.init_scale = init_scale
        self.mu = self.global_mean
        self.P: np.ndarray | None = None
        self.Q: np.ndarray | None = None
        self.bu: np.ndarray | None = None
        self.bi: np.ndarray | None = None
        self.history: dict[str, list[float]] = {"train_rmse": [], "test_rmse": []}
        self._fitted = False

    # -- internal helpers -------------------------------------------------
    def _raw_predict(self, user: int, item: int) -> float:
        pred = self.mu
        user_known = 0 <= user < self.n_users and int(self.user_counts[user]) > 0
        item_known = 0 <= item < self.n_items and int(self.item_counts[item]) > 0
        if user_known:
            pred += float(self.bu[user])
        if item_known:
            pred += float(self.bi[item])
        if user_known and item_known:
            pred += float(self.P[user] @ self.Q[item])
        return pred

    def _rmse_over(self, triples) -> float:
        if not triples:
            return 0.0
        return rmse(
            [r for _, _, r in triples],
            [_clip(self._raw_predict(u, i)) for u, i, _ in triples],
        )

    # -- training ---------------------------------------------------------
    def fit(
        self, test_triples: list[tuple[int, int, float]] | None = None
    ) -> "MatrixFactorization":
        rng = np.random.default_rng(self.seed)
        self.P = rng.normal(
            0.0, self.init_scale, size=(self.n_users, self.n_factors)
        )
        self.Q = rng.normal(
            0.0, self.init_scale, size=(self.n_items, self.n_factors)
        )
        self.bu = np.zeros(self.n_users)
        self.bi = np.zeros(self.n_items)

        triples = matrix_triples(self.train)
        self.history = {"train_rmse": [], "test_rmse": []}

        for _epoch in range(self.epochs):
            order = rng.permutation(len(triples))
            for idx in order:
                u, i, r = triples[int(idx)]
                pred = (
                    self.mu
                    + self.bu[u]
                    + self.bi[i]
                    + float(self.P[u] @ self.Q[i])
                )
                err = r - pred
                self.bu[u] += self.lr * (err - self.reg * self.bu[u])
                self.bi[i] += self.lr * (err - self.reg * self.bi[i])
                p_u = self.P[u].copy()
                q_i = self.Q[i].copy()
                self.P[u] += self.lr * (err * q_i - self.reg * p_u)
                self.Q[i] += self.lr * (err * p_u - self.reg * q_i)
            self.history["train_rmse"].append(self._rmse_over(triples))
            if test_triples:
                self.history["test_rmse"].append(self._rmse_over(test_triples))

        self._fitted = True
        return self

    # -- inference --------------------------------------------------------
    def predict(self, user: int, item: int) -> float:
        if not self._fitted:
            return self.fallback_predict(user, item)
        if self.is_cold_user(user) and self.is_cold_item(item):
            return _clip(self.mu)
        return _clip(self._raw_predict(user, item))

    def recommend(self, user: int, n: int = 10) -> list[int]:
        if not self._fitted or self.is_cold_user(user):
            return self.popularity_recommend(user, n)
        return self._rank_by_prediction(user, n)
