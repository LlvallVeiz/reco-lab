"""reco-lab: a recommender-systems lab built from scratch.

Implements user/item collaborative filtering, SGD matrix factorization,
content-based filtering, a popularity baseline with cold-start
fallbacks, and RMSE/MAE/Precision@K/Recall@K evaluation on a synthetic
dataset with planted latent structure.
"""

from .cf import (
    GlobalMeanRecommender,
    ItemBasedCF,
    PopularityRecommender,
    UserBasedCF,
)
from .content import ContentBasedRecommender
from .data import Dataset, generate_synthetic, load_dataset, save_dataset, train_test_split
from .metrics import evaluate_recommender, mae, precision_at_k, recall_at_k, rmse
from .mf import MatrixFactorization
from .similarity import cosine_similarity, pearson_correlation

__all__ = [
    "ContentBasedRecommender",
    "Dataset",
    "GlobalMeanRecommender",
    "ItemBasedCF",
    "MatrixFactorization",
    "PopularityRecommender",
    "UserBasedCF",
    "cosine_similarity",
    "evaluate_recommender",
    "generate_synthetic",
    "load_dataset",
    "mae",
    "pearson_correlation",
    "precision_at_k",
    "recall_at_k",
    "rmse",
    "save_dataset",
    "train_test_split",
]

__version__ = "1.0.0"
