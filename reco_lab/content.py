"""Content-based filtering over item feature vectors.

A user profile is the ratings-weighted average of the feature vectors
of items the user rated, with weights centred by the user's mean
rating (liked items pull the profile toward their features, disliked
items push it away):

    profile_u = sum_i (r_ui - mean_u) * f_i / sum_i |r_ui - mean_u|

Prediction maps the cosine similarity between profile and item
features back onto the rating scale, centred on the user's mean:

    r_hat_ui = clip(mean_u + cos(profile_u, f_i) * scale_u, 1, 5)

where scale_u is the user's rating standard deviation (floored at 0.5
so a one-note rater still gets a usable spread).  Cold users fall back
to the popularity ranking; items with no features or users with a
zero profile fall back to item/user/global means.
"""

from __future__ import annotations

import numpy as np

from .cf import _BaseRecommender, _clip
from .similarity import cosine_similarity


class ContentBasedRecommender(_BaseRecommender):
    """Content-based recommender over dense item feature vectors."""

    def __init__(self, train: np.ndarray, item_features: np.ndarray):
        super().__init__(train)
        self.item_features = np.array(item_features, dtype=float)
        if self.item_features.shape[0] != self.n_items:
            raise ValueError(
                "item_features must have one row per item "
                f"({self.item_features.shape[0]} != {self.n_items})"
            )
        self.profiles = np.zeros(
            (self.n_users, self.item_features.shape[1]), dtype=float
        )
        self.scales = np.ones(self.n_users, dtype=float)
        for u in range(self.n_users):
            rated = np.flatnonzero(self.train[u] > 0)
            if len(rated) == 0:
                continue
            weights = self.train[u, rated] - float(self.user_means[u])
            denom = float(np.sum(np.abs(weights)))
            if denom > 0.0:
                self.profiles[u] = (weights @ self.item_features[rated]) / denom
            std = float(np.std(self.train[u, rated]))
            self.scales[u] = max(std, 0.5)

    def user_profile(self, user: int) -> np.ndarray:
        """The learned feature-space profile of a user (zeros if cold)."""
        if self.is_cold_user(user):
            return np.zeros(self.item_features.shape[1])
        return self.profiles[user].copy()

    def predict(self, user: int, item: int) -> float:
        if self.is_cold_user(user) or self.is_cold_item(item):
            return self.fallback_predict(user, item)
        profile = self.profiles[user]
        if float(np.linalg.norm(profile)) == 0.0:
            return self.fallback_predict(user, item)
        sim = cosine_similarity(profile, self.item_features[item])
        return _clip(
            float(self.user_means[user]) + sim * float(self.scales[user])
        )
