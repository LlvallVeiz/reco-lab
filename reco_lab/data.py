"""Synthetic ratings data generation, splitting, and persistence.

The generator plants a known latent-factor structure so that matrix
factorization has real signal to recover:

    r_ui = clip(round(mu + b_u + b_i + p_u . q_i + eps), 1, 5)

with p_u, q_i ~ N(0, factor_scale), biases b ~ N(0, bias_scale) and
Gaussian noise eps ~ N(0, noise_scale).  Item genre features are derived
from the item latent factors (each genre is a random prototype direction
in factor space; an item's genre is the prototype it aligns with most),
so content features are genuinely correlated with the planted structure
rather than independent noise.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

RATING_MIN = 1.0
RATING_MAX = 5.0


@dataclass
class Dataset:
    """A ratings matrix plus item content features.

    ratings: (n_users, n_items) float array; 0 means "not rated",
             observed ratings lie in [1, 5].
    item_features: (n_items, n_features) float array (genre one-hot rows).
    """

    ratings: np.ndarray
    item_features: np.ndarray
    user_factors: np.ndarray | None = None
    item_factors: np.ndarray | None = None
    user_biases: np.ndarray | None = None
    item_biases: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    @property
    def n_users(self) -> int:
        return int(self.ratings.shape[0])

    @property
    def n_items(self) -> int:
        return int(self.ratings.shape[1])

    @property
    def n_ratings(self) -> int:
        return int(np.count_nonzero(self.ratings))

    @property
    def density(self) -> float:
        return self.n_ratings / float(self.n_users * self.n_items)

    def triples(self) -> list[tuple[int, int, float]]:
        """All observed ratings as (user, item, rating) triples."""
        users, items = np.nonzero(self.ratings)
        return [
            (int(u), int(i), float(self.ratings[u, i]))
            for u, i in zip(users, items)
        ]


def generate_synthetic(
    n_users: int = 150,
    n_items: int = 100,
    n_factors: int = 8,
    density: float = 0.3,
    seed: int = 42,
    n_genres: int = 6,
    global_mean: float = 3.3,
    factor_scale: float = 0.65,
    bias_scale: float = 0.35,
    noise_scale: float = 0.3,
    min_ratings_per_user: int = 5,
    min_ratings_per_item: int = 3,
) -> Dataset:
    """Generate a synthetic ratings dataset with planted latent structure.

    Deterministic for a given seed (numpy Generator with a fixed seed).
    Every user ends up with at least ``min_ratings_per_user`` ratings and
    every item with at least ``min_ratings_per_item`` (subject to the
    matrix being large enough), so per-user holdout splits are meaningful.
    """
    if n_users <= 0 or n_items <= 0 or n_factors <= 0:
        raise ValueError("n_users, n_items and n_factors must be positive")
    if not 0.0 < density <= 1.0:
        raise ValueError("density must lie in (0, 1]")

    rng = np.random.default_rng(seed)

    user_factors = rng.normal(0.0, factor_scale, size=(n_users, n_factors))
    item_factors = rng.normal(0.0, factor_scale, size=(n_items, n_factors))
    user_biases = rng.normal(0.0, bias_scale, size=n_users)
    item_biases = rng.normal(0.0, bias_scale, size=n_items)

    # True (noiseless) scores, then Gaussian noise, then clip + round to
    # the 1-5 explicit-rating scale.
    scores = (
        global_mean
        + user_biases[:, None]
        + item_biases[None, :]
        + user_factors @ item_factors.T
        + rng.normal(0.0, noise_scale, size=(n_users, n_items))
    )
    full_ratings = np.clip(np.round(scores), RATING_MIN, RATING_MAX)

    # Observation mask: Bernoulli(density), then top up sparse rows/cols.
    mask = rng.random((n_users, n_items)) < density
    for u in range(n_users):
        missing = min_ratings_per_user - int(mask[u].sum())
        if missing > 0:
            unrated = np.flatnonzero(~mask[u])
            take = rng.choice(
                unrated, size=min(missing, len(unrated)), replace=False
            )
            mask[u, take] = True
    for i in range(n_items):
        missing = min_ratings_per_item - int(mask[:, i].sum())
        if missing > 0:
            unrated = np.flatnonzero(~mask[:, i])
            take = rng.choice(
                unrated, size=min(missing, len(unrated)), replace=False
            )
            mask[take, i] = True

    ratings = np.where(mask, full_ratings, 0.0)

    # Genre features correlated with item factors: each genre is a random
    # prototype direction; an item belongs to its best-aligned genre.
    prototypes = rng.normal(0.0, 1.0, size=(n_genres, n_factors))
    genre_scores = item_factors @ prototypes.T
    genres = np.argmax(genre_scores, axis=1)
    item_features = np.zeros((n_items, n_genres), dtype=float)
    item_features[np.arange(n_items), genres] = 1.0

    return Dataset(
        ratings=ratings,
        item_features=item_features,
        user_factors=user_factors,
        item_factors=item_factors,
        user_biases=user_biases,
        item_biases=item_biases,
        meta={
            "n_users": n_users,
            "n_items": n_items,
            "n_factors": n_factors,
            "density": density,
            "seed": seed,
            "n_genres": n_genres,
            "global_mean": global_mean,
            "noise_scale": noise_scale,
        },
    )


def matrix_triples(matrix: np.ndarray) -> list[tuple[int, int, float]]:
    """Observed (user, item, rating) triples of a ratings matrix."""
    users, items = np.nonzero(matrix)
    return [
        (int(u), int(i), float(matrix[u, i])) for u, i in zip(users, items)
    ]


def global_mean_of(matrix: np.ndarray) -> float:
    """Mean of observed ratings; 3.0 (scale midpoint) if none observed."""
    observed = matrix[matrix > 0]
    if observed.size == 0:
        return 3.0
    return float(observed.mean())


def train_test_split(
    ratings: np.ndarray,
    test_frac: float = 0.2,
    seed: int = 42,
    per_user: bool = True,
) -> tuple[np.ndarray, list[tuple[int, int, float]]]:
    """Split a ratings matrix into a train matrix and held-out triples.

    Per-user holdout (default): each user with at least two ratings holds
    out ``max(1, round(test_frac * count))`` of their ratings, so every
    such user appears in both train and test.  Users with a single rating
    keep it in train.  With ``per_user=False`` the holdout is a uniform
    random sample of all observed ratings.

    Train and test are disjoint and together cover all observed ratings.
    Deterministic for a given seed.
    """
    if not 0.0 < test_frac < 1.0:
        raise ValueError("test_frac must lie in (0, 1)")
    rng = np.random.default_rng(seed)
    train = np.array(ratings, dtype=float, copy=True)
    test: list[tuple[int, int, float]] = []

    if per_user:
        for u in range(ratings.shape[0]):
            rated = np.flatnonzero(ratings[u] > 0)
            if len(rated) < 2:
                continue
            n_test = max(1, int(round(test_frac * len(rated))))
            n_test = min(n_test, len(rated) - 1)  # keep >=1 train rating
            held = rng.choice(rated, size=n_test, replace=False)
            for i in held:
                test.append((u, int(i), float(ratings[u, i])))
                train[u, i] = 0.0
    else:
        triples = matrix_triples(ratings)
        order = rng.permutation(len(triples))
        n_test = max(1, int(round(test_frac * len(triples))))
        for idx in order[:n_test]:
            u, i, r = triples[int(idx)]
            test.append((u, i, r))
            train[u, i] = 0.0

    test.sort()
    return train, test


def save_dataset(dataset: Dataset, path: str) -> str:
    """Save a dataset to ``.npz`` (default) or ``.json``; returns path."""
    if path.endswith(".json"):
        payload = {
            "ratings": dataset.ratings.tolist(),
            "item_features": dataset.item_features.tolist(),
            "meta": dataset.meta,
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
    else:
        np.savez(
            path,
            ratings=dataset.ratings,
            item_features=dataset.item_features,
            meta_json=np.array(json.dumps(dataset.meta)),
        )
    return path


def load_dataset(path: str) -> Dataset:
    """Load a dataset saved by :func:`save_dataset`."""
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
        return Dataset(
            ratings=np.array(payload["ratings"], dtype=float),
            item_features=np.array(payload["item_features"], dtype=float),
            meta=payload.get("meta", {}),
        )
    with np.load(path) as blob:
        meta = {}
        if "meta_json" in blob:
            meta = json.loads(str(blob["meta_json"]))
        return Dataset(
            ratings=np.array(blob["ratings"], dtype=float),
            item_features=np.array(blob["item_features"], dtype=float),
            meta=meta,
        )
