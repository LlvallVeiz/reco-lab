"""Tests for reco-lab (unittest, stdlib only).

Run from the project root:  python3 -m unittest discover -s tests -v
"""

import contextlib
import io
import math
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from reco_lab import cli
from reco_lab.cf import (
    GlobalMeanRecommender,
    ItemBasedCF,
    PopularityRecommender,
    UserBasedCF,
)
from reco_lab.content import ContentBasedRecommender
from reco_lab.data import (
    generate_synthetic,
    load_dataset,
    save_dataset,
    train_test_split,
)
from reco_lab.metrics import (
    evaluate_recommender,
    global_mean_rmse,
    mae,
    precision_at_k,
    recall_at_k,
    rmse,
)
from reco_lab.mf import MatrixFactorization
from reco_lab.similarity import (
    cosine_similarity,
    pearson_correlation,
    user_similarity,
)


class TestDataGeneration(unittest.TestCase):
    def test_shapes(self):
        ds = generate_synthetic(n_users=20, n_items=15, seed=1)
        self.assertEqual(ds.ratings.shape, (20, 15))
        self.assertEqual(ds.item_features.shape, (15, 6))

    def test_rating_values_on_scale(self):
        ds = generate_synthetic(n_users=30, n_items=25, seed=2)
        values = set(np.unique(ds.ratings).tolist())
        self.assertTrue(values <= {0.0, 1.0, 2.0, 3.0, 4.0, 5.0})

    def test_item_features_are_one_hot(self):
        ds = generate_synthetic(n_users=10, n_items=20, seed=3)
        self.assertTrue(np.allclose(ds.item_features.sum(axis=1), 1.0))
        self.assertTrue(set(np.unique(ds.item_features).tolist()) <= {0.0, 1.0})

    def test_density_approximately_matches(self):
        ds = generate_synthetic(
            n_users=150, n_items=100, density=0.3, seed=42
        )
        self.assertAlmostEqual(ds.density, 0.3, delta=0.03)

    def test_every_user_and_item_has_ratings(self):
        ds = generate_synthetic(n_users=40, n_items=30, density=0.15, seed=4)
        self.assertTrue(np.all(np.count_nonzero(ds.ratings, axis=1) >= 5))
        self.assertTrue(np.all(np.count_nonzero(ds.ratings, axis=0) >= 3))

    def test_seeded_generation_is_deterministic(self):
        a = generate_synthetic(n_users=25, n_items=20, seed=99)
        b = generate_synthetic(n_users=25, n_items=20, seed=99)
        self.assertTrue(np.array_equal(a.ratings, b.ratings))
        self.assertTrue(np.array_equal(a.item_features, b.item_features))

    def test_different_seed_differs(self):
        a = generate_synthetic(n_users=25, n_items=20, seed=1)
        b = generate_synthetic(n_users=25, n_items=20, seed=2)
        self.assertFalse(np.array_equal(a.ratings, b.ratings))

    def test_invalid_density_rejected(self):
        with self.assertRaises(ValueError):
            generate_synthetic(density=1.5)


class TestSplitAndPersistence(unittest.TestCase):
    def test_split_is_disjoint_and_complete(self):
        ds = generate_synthetic(n_users=40, n_items=30, seed=5)
        train, test = train_test_split(ds.ratings, test_frac=0.25, seed=5)
        for u, i, r in test:
            self.assertEqual(train[u, i], 0.0)
            self.assertEqual(ds.ratings[u, i], r)
        self.assertEqual(
            int(np.count_nonzero(train)) + len(test), ds.n_ratings
        )

    def test_per_user_holdout_keeps_train_and_test(self):
        ds = generate_synthetic(n_users=40, n_items=30, seed=6)
        train, test = train_test_split(ds.ratings, test_frac=0.2, seed=6)
        test_users = {u for u, _, _ in test}
        for u in range(ds.n_users):
            self.assertGreater(int(np.count_nonzero(train[u])), 0)
            self.assertIn(u, test_users)

    def test_split_deterministic(self):
        ds = generate_synthetic(n_users=30, n_items=20, seed=7)
        _, test_a = train_test_split(ds.ratings, seed=7)
        _, test_b = train_test_split(ds.ratings, seed=7)
        self.assertEqual(test_a, test_b)

    def test_save_load_npz_roundtrip(self):
        ds = generate_synthetic(n_users=15, n_items=12, seed=8)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "data.npz")
            save_dataset(ds, path)
            loaded = load_dataset(path)
        self.assertTrue(np.array_equal(ds.ratings, loaded.ratings))
        self.assertTrue(np.array_equal(ds.item_features, loaded.item_features))

    def test_save_load_json_roundtrip(self):
        ds = generate_synthetic(n_users=12, n_items=10, seed=9)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "data.json")
            save_dataset(ds, path)
            loaded = load_dataset(path)
        self.assertTrue(np.array_equal(ds.ratings, loaded.ratings))


class TestSimilarity(unittest.TestCase):
    def test_cosine_identical_is_one(self):
        v = np.array([1.0, 2.0, 3.0])
        self.assertAlmostEqual(cosine_similarity(v, v), 1.0)

    def test_cosine_orthogonal_is_zero(self):
        self.assertAlmostEqual(
            cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 1.0])), 0.0
        )

    def test_cosine_opposite_is_minus_one(self):
        v = np.array([1.0, -2.0, 0.5])
        self.assertAlmostEqual(cosine_similarity(v, -v), -1.0)

    def test_cosine_zero_vector_is_zero(self):
        self.assertEqual(
            cosine_similarity(np.zeros(3), np.array([1.0, 2.0, 3.0])), 0.0
        )

    def test_pearson_identical_is_one(self):
        v = np.array([2.0, 5.0, 3.0, 4.0])
        self.assertAlmostEqual(pearson_correlation(v, v), 1.0)

    def test_pearson_invariant_to_shift(self):
        a = np.array([1.0, 2.0, 4.0, 5.0])
        b = a + 10.0  # a generous rater with the same taste pattern
        self.assertAlmostEqual(pearson_correlation(a, b), 1.0)

    def test_pearson_invariant_to_positive_scale(self):
        a = np.array([1.0, 3.0, 2.0, 5.0])
        self.assertAlmostEqual(pearson_correlation(a, 3.0 * a), 1.0)

    def test_pearson_perfect_negative(self):
        a = np.array([1.0, 2.0, 3.0, 4.0])
        b = np.array([4.0, 3.0, 2.0, 1.0])
        self.assertAlmostEqual(pearson_correlation(a, b), -1.0)

    def test_pearson_constant_vector_is_zero(self):
        self.assertEqual(
            pearson_correlation(np.array([3.0, 3.0, 3.0]), np.array([1.0, 2.0, 3.0])),
            0.0,
        )

    def test_user_similarity_symmetric_with_unit_diagonal(self):
        ds = generate_synthetic(n_users=20, n_items=15, seed=10)
        sims = user_similarity(ds.ratings, metric="pearson")
        self.assertTrue(np.allclose(sims, sims.T))
        self.assertTrue(np.allclose(np.diag(sims), 1.0))


class TestMetrics(unittest.TestCase):
    def test_rmse_known_case(self):
        # errors 0 and 1 -> sqrt(0.5)
        self.assertAlmostEqual(
            rmse([3.0, 4.0], [3.0, 5.0]), math.sqrt(0.5)
        )

    def test_mae_known_case(self):
        self.assertAlmostEqual(mae([3.0, 4.0], [3.0, 5.0]), 0.5)

    def test_perfect_prediction_zero_error(self):
        self.assertEqual(rmse([1.0, 5.0], [1.0, 5.0]), 0.0)
        self.assertEqual(mae([1.0, 5.0], [1.0, 5.0]), 0.0)

    def test_precision_at_k_hand_case(self):
        recommended = [10, 20, 30, 40, 50]
        relevant = {20, 40, 60}
        self.assertAlmostEqual(precision_at_k(recommended, relevant, 5), 0.4)
        self.assertAlmostEqual(precision_at_k(recommended, relevant, 2), 0.5)
        self.assertAlmostEqual(precision_at_k(recommended, relevant, 1), 0.0)

    def test_recall_at_k_hand_case(self):
        recommended = [10, 20, 30, 40, 50]
        relevant = {20, 40, 60}
        self.assertAlmostEqual(recall_at_k(recommended, relevant, 5), 2 / 3)
        self.assertAlmostEqual(recall_at_k(recommended, relevant, 2), 1 / 3)

    def test_recall_empty_relevant_is_zero(self):
        self.assertEqual(recall_at_k([1, 2], set(), 2), 0.0)

    def test_evaluate_recommender_keys_and_ranges(self):
        ds = generate_synthetic(n_users=40, n_items=30, seed=11)
        train, test = train_test_split(ds.ratings, seed=11)
        result = evaluate_recommender(PopularityRecommender(train), test, k=5)
        self.assertEqual(result["n_test"], len(test))
        self.assertGreater(result["rmse"], 0.0)
        self.assertTrue(0.0 <= result["precision@5"] <= 1.0)
        self.assertTrue(0.0 <= result["recall@5"] <= 1.0)


class TestCollaborativeFiltering(unittest.TestCase):
    def test_user_cf_tiny_hand_built_matrix(self):
        # u0 and u1 agree perfectly on items 0-1; u1 loves item 2,
        # so u0's prediction for item 2 must be high (exactly 13/3).
        train = np.array(
            [
                [5.0, 1.0, 0.0],
                [5.0, 1.0, 5.0],
                [1.0, 5.0, 1.0],
            ]
        )
        cf = UserBasedCF(train, k=5, metric="pearson")
        self.assertAlmostEqual(cf.predict(0, 2), 13.0 / 3.0, places=6)
        self.assertGreater(cf.predict(0, 2), 4.0)

    def test_item_cf_tiny_hand_built_matrix(self):
        # Item 2 moves exactly with items 0 and 1 (cosine 1 on co-raters);
        # u0 rated 0 and 1 at 5, so item 2 must be predicted high.
        train = np.array(
            [
                [5.0, 5.0, 0.0, 1.0],
                [5.0, 5.0, 5.0, 1.0],
                [1.0, 1.0, 1.0, 5.0],
            ]
        )
        cf = ItemBasedCF(train, k=5, metric="cosine")
        self.assertGreater(cf.predict(0, 2), 4.0)

    def test_no_overlap_falls_back_to_item_mean(self):
        # u0 shares <2 co-rated items with every rater of item 1,
        # so prediction falls back to item 1's mean: (2+3)/2 = 2.5.
        train = np.array(
            [
                [5.0, 0.0],
                [0.0, 2.0],
                [3.0, 3.0],
            ]
        )
        cf = UserBasedCF(train, metric="pearson", min_overlap=2)
        self.assertAlmostEqual(cf.predict(0, 1), 2.5)

    def test_recommend_excludes_rated_items(self):
        ds = generate_synthetic(n_users=30, n_items=25, seed=12)
        cf = ItemBasedCF(ds.ratings)
        recs = cf.recommend(0, 10)
        rated = set(int(i) for i in np.flatnonzero(ds.ratings[0] > 0))
        self.assertTrue(set(recs).isdisjoint(rated))
        self.assertEqual(len(recs), 10)

    def test_predictions_stay_on_rating_scale(self):
        ds = generate_synthetic(n_users=30, n_items=25, seed=13)
        for rec in (
            UserBasedCF(ds.ratings),
            ItemBasedCF(ds.ratings),
            PopularityRecommender(ds.ratings),
        ):
            for u in range(5):
                for i in range(5):
                    self.assertTrue(1.0 <= rec.predict(u, i) <= 5.0)


class TestColdStartAndPopularity(unittest.TestCase):
    def _train_with_cold_user(self):
        train = np.array(
            [
                [5.0, 4.0, 1.0],
                [5.0, 4.0, 1.0],
                [0.0, 4.0, 5.0],
                [0.0, 0.0, 0.0],  # cold user
            ]
        )
        return train

    def test_popularity_order_hand_case(self):
        # Bayesian scores: item0 (10+5*3.625)/7 > item1 > item2.
        pop = PopularityRecommender(self._train_with_cold_user())
        self.assertEqual(pop.recommend(3, 3), [0, 1, 2])

    def test_cold_user_gets_popularity_fallback(self):
        train = self._train_with_cold_user()
        pop = PopularityRecommender(train)
        for rec in (UserBasedCF(train), ItemBasedCF(train)):
            self.assertEqual(rec.recommend(3, 3), pop.recommend(3, 3))

    def test_cold_user_predict_is_item_mean(self):
        pop = PopularityRecommender(self._train_with_cold_user())
        self.assertAlmostEqual(pop.predict(3, 0), 5.0)  # item 0 mean
        self.assertAlmostEqual(pop.predict(3, 1), 4.0)  # item 1 mean

    def test_unseen_item_predict_is_user_mean(self):
        pop = PopularityRecommender(self._train_with_cold_user())
        # item 99 does not exist; user 0's mean is 10/3.
        self.assertAlmostEqual(pop.predict(0, 99), 10.0 / 3.0)

    def test_global_mean_recommender(self):
        train = self._train_with_cold_user()
        rec = GlobalMeanRecommender(train)
        self.assertAlmostEqual(rec.predict(0, 0), 29.0 / 8.0)


class TestMatrixFactorization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = generate_synthetic(
            n_users=100, n_items=70, n_factors=6, density=0.35, seed=11
        )
        cls.train, cls.test = train_test_split(
            cls.ds.ratings, test_frac=0.2, seed=11
        )
        cls.mf = MatrixFactorization(
            cls.train, n_factors=10, lr=0.02, reg=0.05, epochs=80, seed=11
        ).fit(test_triples=cls.test)
        cls.baseline = global_mean_rmse(cls.train, cls.test)

    def test_mf_beats_global_mean_baseline(self):
        result = evaluate_recommender(self.mf, self.test, k=10)
        self.assertLess(result["rmse"], self.baseline - 0.10)

    def test_learning_curve_recorded_and_improves(self):
        self.assertEqual(len(self.mf.history["train_rmse"]), 80)
        self.assertEqual(len(self.mf.history["test_rmse"]), 80)
        self.assertLess(
            self.mf.history["train_rmse"][-1], self.mf.history["train_rmse"][0]
        )

    def test_training_is_deterministic(self):
        a = MatrixFactorization(
            self.train, n_factors=6, epochs=5, seed=3
        ).fit()
        b = MatrixFactorization(
            self.train, n_factors=6, epochs=5, seed=3
        ).fit()
        self.assertAlmostEqual(a.predict(0, 1), b.predict(0, 1), places=12)
        self.assertTrue(np.array_equal(a.P, b.P))

    def test_predictions_clipped_to_scale(self):
        for u in range(10):
            for i in range(10):
                self.assertTrue(1.0 <= self.mf.predict(u, i) <= 5.0)

    def test_cold_user_recommend_is_popularity(self):
        train = np.vstack([self.train, np.zeros((1, self.train.shape[1]))])
        mf = MatrixFactorization(train, n_factors=6, epochs=3, seed=1).fit()
        pop = PopularityRecommender(train)
        cold = train.shape[0] - 1
        self.assertEqual(mf.recommend(cold, 10), pop.recommend(cold, 10))

    def test_cold_user_and_item_predict_is_global_mean(self):
        pred = self.mf.predict(10_000, 10_000)
        self.assertAlmostEqual(pred, self.mf.global_mean, places=9)

    def test_unfitted_mf_falls_back_safely(self):
        mf = MatrixFactorization(self.train, epochs=1)
        self.assertTrue(1.0 <= mf.predict(0, 0) <= 5.0)


class TestContentBased(unittest.TestCase):
    def _tiny(self):
        # Items 0,1,4 are genre 0; items 2,3,5 are genre 1.
        # User 0 loves genre 0 (5,5) and dislikes genre 1 (1,1).
        train = np.array(
            [
                [5.0, 5.0, 1.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 3.0, 3.0],
            ]
        )
        features = np.array(
            [
                [1.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [0.0, 1.0],
                [1.0, 0.0],
                [0.0, 1.0],
            ]
        )
        return ContentBasedRecommender(train, features)

    def test_profile_points_at_liked_genre(self):
        rec = self._tiny()
        profile = rec.user_profile(0)
        self.assertGreater(profile[0], 0.0)
        self.assertLess(profile[1], 0.0)

    def test_liked_genre_predicted_higher(self):
        rec = self._tiny()
        self.assertGreater(rec.predict(0, 4), 4.0)   # genre 0
        self.assertLess(rec.predict(0, 5), 2.0)      # genre 1
        self.assertEqual(rec.recommend(0, 1), [4])

    def test_cold_user_profile_is_zero_and_falls_back(self):
        train = np.array([[5.0, 1.0], [0.0, 0.0]])
        features = np.array([[1.0, 0.0], [0.0, 1.0]])
        rec = ContentBasedRecommender(train, features)
        self.assertTrue(np.allclose(rec.user_profile(1), 0.0))
        pop = PopularityRecommender(train)
        self.assertEqual(rec.recommend(1, 2), pop.recommend(1, 2))

    def test_feature_row_count_validated(self):
        with self.assertRaises(ValueError):
            ContentBasedRecommender(np.ones((2, 3)), np.ones((4, 2)))


class TestCLI(unittest.TestCase):
    def _run(self, argv):
        with contextlib.redirect_stdout(io.StringIO()):
            return cli.main(argv)

    def test_generate_then_evaluate(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = os.path.join(tmp, "d.npz")
            self.assertEqual(
                self._run(
                    [
                        "generate", "--users", "40", "--items", "30",
                        "--seed", "5", "--out", data,
                    ]
                ),
                0,
            )
            self.assertTrue(os.path.exists(data))
            self.assertEqual(
                self._run(["evaluate", "--data", data, "--epochs", "5"]), 0
            )

    def test_train_and_recommend(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = os.path.join(tmp, "d.npz")
            self._run(
                ["generate", "--users", "40", "--items", "30",
                 "--seed", "6", "--out", data]
            )
            self.assertEqual(
                self._run(["train", "--data", data, "--epochs", "5"]), 0
            )
            for method in cli.METHODS:
                self.assertEqual(
                    self._run(
                        [
                            "recommend", "--data", data, "--user", "0",
                            "--method", method, "--epochs", "5", "--n", "5",
                        ]
                    ),
                    0,
                )

    def test_plot_writes_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = os.path.join(tmp, "d.npz")
            out = os.path.join(tmp, "plot.png")
            self._run(
                ["generate", "--users", "40", "--items", "30",
                 "--seed", "7", "--out", data]
            )
            self.assertEqual(
                self._run(
                    ["plot", "--data", data, "--epochs", "5", "--out", out]
                ),
                0,
            )
            self.assertTrue(os.path.exists(out))
            self.assertGreater(os.path.getsize(out), 1000)

    def test_recommend_rejects_out_of_range_user(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = os.path.join(tmp, "d.npz")
            self._run(
                ["generate", "--users", "10", "--items", "8",
                 "--seed", "8", "--out", data]
            )
            with contextlib.redirect_stderr(io.StringIO()):
                code = self._run(
                    ["recommend", "--data", data, "--user", "999"]
                )
            self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
