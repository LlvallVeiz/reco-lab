"""Command-line interface for reco-lab.

Commands:
  generate   write a synthetic dataset (.npz or .json)
  train      train matrix factorization and print metrics
  recommend  top-N recommendations for one user with a chosen method
  evaluate   compare all methods on a held-out split (table)
  plot       save learning-curve + method-comparison PNG figures
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from .cf import ItemBasedCF, PopularityRecommender, UserBasedCF
from .content import ContentBasedRecommender
from .data import (
    Dataset,
    generate_synthetic,
    global_mean_of,
    load_dataset,
    save_dataset,
    train_test_split,
)
from .metrics import evaluate_recommender, global_mean_rmse
from .mf import MatrixFactorization

METHODS = ("mf", "user-cf", "item-cf", "content", "popularity")


def _load_or_generate(args) -> Dataset:
    if getattr(args, "data", None):
        return load_dataset(args.data)
    return generate_synthetic(
        n_users=args.users,
        n_items=args.items,
        n_factors=args.factors,
        density=args.density,
        seed=args.seed,
    )


def build_recommender(method: str, train: np.ndarray, dataset: Dataset, args):
    """Instantiate (and for MF, train) a recommender by name."""
    if method == "mf":
        mf = MatrixFactorization(
            train,
            n_factors=args.mf_factors,
            lr=args.lr,
            reg=args.reg,
            epochs=args.epochs,
            seed=args.seed,
        )
        return mf.fit()
    if method == "user-cf":
        return UserBasedCF(train, k=args.k, metric="pearson")
    if method == "item-cf":
        return ItemBasedCF(train, k=args.k, metric="cosine")
    if method == "content":
        return ContentBasedRecommender(train, dataset.item_features)
    if method == "popularity":
        return PopularityRecommender(train)
    raise ValueError(f"unknown method: {method!r}")


def _print_metrics_table(results: dict[str, dict], k: int) -> None:
    header = (
        f"{'method':<12} {'RMSE':>7} {'MAE':>7} "
        f"{'P@' + str(k):>7} {'R@' + str(k):>7}"
    )
    print(header)
    print("-" * len(header))
    for name, m in results.items():
        print(
            f"{name:<12} {m['rmse']:>7.4f} {m['mae']:>7.4f} "
            f"{m[f'precision@{k}']:>7.4f} {m[f'recall@{k}']:>7.4f}"
        )


def cmd_generate(args) -> int:
    dataset = generate_synthetic(
        n_users=args.users,
        n_items=args.items,
        n_factors=args.factors,
        density=args.density,
        seed=args.seed,
        n_genres=args.genres,
    )
    save_dataset(dataset, args.out)
    print(
        f"wrote {args.out}: {dataset.n_users} users x {dataset.n_items} items, "
        f"{dataset.n_ratings} ratings (density {dataset.density:.3f}), "
        f"seed {args.seed}"
    )
    return 0


def cmd_train(args) -> int:
    dataset = _load_or_generate(args)
    train, test = train_test_split(
        dataset.ratings, test_frac=args.test_frac, seed=args.seed
    )
    mf = MatrixFactorization(
        train,
        n_factors=args.mf_factors,
        lr=args.lr,
        reg=args.reg,
        epochs=args.epochs,
        seed=args.seed,
    ).fit(test_triples=test)
    metrics = evaluate_recommender(mf, test, k=args.k)
    baseline = global_mean_rmse(train, test)
    print(
        f"MF trained: {args.epochs} epochs, {args.mf_factors} factors, "
        f"lr={args.lr}, reg={args.reg}"
    )
    print(f"global-mean baseline RMSE : {baseline:.4f}")
    print(f"MF test RMSE              : {metrics['rmse']:.4f}")
    print(f"MF test MAE               : {metrics['mae']:.4f}")
    print(f"MF Precision@{args.k}          : {metrics[f'precision@{args.k}']:.4f}")
    print(f"MF Recall@{args.k}             : {metrics[f'recall@{args.k}']:.4f}")
    print(f"train RMSE epoch 1 -> {args.epochs}: "
          f"{mf.history['train_rmse'][0]:.4f} -> {mf.history['train_rmse'][-1]:.4f}")
    return 0


def cmd_recommend(args) -> int:
    dataset = _load_or_generate(args)
    if not 0 <= args.user < dataset.n_users:
        print(
            f"error: user {args.user} out of range "
            f"[0, {dataset.n_users}) — cold-start users get popularity "
            "recommendations from a valid in-range id with no ratings",
            file=sys.stderr,
        )
        return 2
    recommender = build_recommender(args.method, dataset.ratings, dataset, args)
    recs = recommender.recommend(args.user, args.n)
    print(f"top-{args.n} for user {args.user} via {args.method}:")
    for rank, item in enumerate(recs, start=1):
        pred = recommender.predict(args.user, item)
        genre = int(np.argmax(dataset.item_features[item]))
        print(f"  {rank:>2}. item {item:<4} genre {genre}  predicted {pred:.2f}")
    return 0


def cmd_evaluate(args) -> int:
    dataset = _load_or_generate(args)
    train, test = train_test_split(
        dataset.ratings, test_frac=args.test_frac, seed=args.seed
    )
    print(
        f"dataset: {dataset.n_users} users x {dataset.n_items} items, "
        f"{dataset.n_ratings} ratings; test triples: {len(test)}"
    )
    print(f"global-mean baseline RMSE: {global_mean_rmse(train, test):.4f}")
    results = {}
    for method in METHODS:
        recommender = build_recommender(method, train, dataset, args)
        results[method] = evaluate_recommender(recommender, test, k=args.k)
    _print_metrics_table(results, args.k)
    return 0


def cmd_plot(args) -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dataset = _load_or_generate(args)
    train, test = train_test_split(
        dataset.ratings, test_frac=args.test_frac, seed=args.seed
    )
    mf = MatrixFactorization(
        train,
        n_factors=args.mf_factors,
        lr=args.lr,
        reg=args.reg,
        epochs=args.epochs,
        seed=args.seed,
    ).fit(test_triples=test)

    results = {"mf": evaluate_recommender(mf, test, k=args.k)}
    for method in METHODS:
        if method == "mf":
            continue
        recommender = build_recommender(method, train, dataset, args)
        results[method] = evaluate_recommender(recommender, test, k=args.k)
    baseline = global_mean_rmse(train, test)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    epochs = np.arange(1, len(mf.history["train_rmse"]) + 1)
    axes[0].plot(epochs, mf.history["train_rmse"], label="train RMSE")
    if mf.history["test_rmse"]:
        axes[0].plot(epochs, mf.history["test_rmse"], label="test RMSE")
    axes[0].axhline(baseline, linestyle="--", color="grey",
                    label=f"global-mean RMSE ({baseline:.3f})")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("RMSE")
    axes[0].set_title("Matrix factorization learning curve")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    names = list(results.keys())
    x = np.arange(len(names))
    width = 0.38
    axes[1].bar(x - width / 2, [results[m]["rmse"] for m in names],
                width=width, label="RMSE")
    axes[1].bar(x + width / 2, [results[m]["mae"] for m in names],
                width=width, label="MAE")
    axes[1].axhline(baseline, linestyle="--", color="grey",
                    label="global-mean RMSE")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=20, ha="right")
    axes[1].set_ylabel("error")
    axes[1].set_title("Method comparison (lower is better)")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    plt.close(fig)
    print(f"wrote {args.out}")
    _print_metrics_table(results, args.k)
    return 0


def _add_dataset_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data", default=None,
                        help="dataset .npz/.json (default: generate synthetic)")
    parser.add_argument("--users", type=int, default=150)
    parser.add_argument("--items", type=int, default=100)
    parser.add_argument("--factors", type=int, default=8,
                        help="true latent factors of the generator")
    parser.add_argument("--density", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--mf-factors", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--reg", type=float, default=0.05)
    parser.add_argument("--k", type=int, default=10,
                        help="neighbours for CF / K for Precision@K, Recall@K")
    parser.add_argument("--test-frac", type=float, default=0.2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reco_lab",
        description="Recommender-systems lab: CF, matrix factorization, "
                    "content-based filtering, evaluated from scratch.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generate", help="write a synthetic dataset")
    p.add_argument("--users", type=int, default=150)
    p.add_argument("--items", type=int, default=100)
    p.add_argument("--factors", type=int, default=8)
    p.add_argument("--density", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--genres", type=int, default=6)
    p.add_argument("--out", default="dataset.npz")
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("train", help="train MF and print metrics")
    _add_dataset_args(p)
    _add_model_args(p)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("recommend", help="top-N for one user")
    _add_dataset_args(p)
    _add_model_args(p)
    p.add_argument("--user", type=int, required=True)
    p.add_argument("--method", choices=METHODS, default="mf")
    p.add_argument("--n", type=int, default=10)
    p.set_defaults(func=cmd_recommend)

    p = sub.add_parser("evaluate", help="compare all methods")
    _add_dataset_args(p)
    _add_model_args(p)
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("plot", help="save learning curve + comparison PNG")
    _add_dataset_args(p)
    _add_model_args(p)
    p.add_argument("--out", default="reco_lab_plot.png")
    p.set_defaults(func=cmd_plot)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
