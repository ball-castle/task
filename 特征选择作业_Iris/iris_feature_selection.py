#!/usr/bin/env python3
"""Reproduce the Iris feature-selection tables and nested 5-fold comparison.

Input: the historical UCI iris.data file in this directory.
Dependency: NumPy.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

FEATURES = ("sepal_length", "sepal_width", "petal_length", "petal_width")
CLASSES = ("Iris-setosa", "Iris-versicolor", "Iris-virginica")
PAIRS = tuple(itertools.combinations(range(4), 2))
N_FOLDS = 5
RANDOM_STATE = 42
K_NEIGHBORS = 5
N_QUANTILE_BINS = 3
METHODS = ("J1", "J2", "J3", "Pearson", "MaxVar", "Chi2", "Wrapper", "All4")


def load_data(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows: list[list[float]] = []
    labels: list[str] = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.reader(stream):
            if not row or not row[0].strip():
                continue
            if len(row) < 5:
                raise ValueError(f"Malformed Iris row: {row!r}")
            rows.append([float(value) for value in row[:4]])
            labels.append(row[4].strip())

    X = np.asarray(rows, dtype=float)
    y = np.asarray(labels)
    counts = {name: int(np.sum(y == name)) for name in CLASSES}
    if X.shape != (150, 4) or counts != {name: 50 for name in CLASSES}:
        raise ValueError(f"Expected 150 rows, four features, and 50 per class; got {X.shape}, {counts}.")
    # These checks identify the historical UCI iris.data variant used here.
    if not np.array_equal(X[34], [4.9, 3.1, 1.5, 0.1]):
        raise ValueError("Row 35 does not match the historical UCI iris.data version.")
    if not np.array_equal(X[37], [4.9, 3.1, 1.5, 0.1]):
        raise ValueError("Row 38 does not match the historical UCI iris.data version.")
    return X, y


def scatter_matrices(Z: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the class-prior-weighted Sb and within-class Sw from the course lecture."""
    classes = np.unique(y)
    overall = Z.mean(axis=0)
    Sb = np.zeros((Z.shape[1], Z.shape[1]), dtype=float)
    Sw = np.zeros_like(Sb)
    for label in classes:
        group = Z[y == label]
        prior = len(group) / len(y)
        mean = group.mean(axis=0)
        delta = mean - overall
        Sb += prior * np.outer(delta, delta)
        centered = group - mean
        Sw += prior * (centered.T @ centered / len(group))
    return Sb, Sw


def separability_scores(X: np.ndarray, y: np.ndarray, pair: tuple[int, int]) -> dict[str, float]:
    Sb, Sw = scatter_matrices(X[:, pair], y)
    det_b = float(np.linalg.det(Sb))
    det_w = float(np.linalg.det(Sw))
    if det_b <= 0 or det_w <= 0:
        raise ValueError(f"Non-positive determinant for pair {pair}: det(Sb)={det_b}, det(Sw)={det_w}")
    return {
        "J1": float(np.trace(Sw + Sb)),
        "J2": float(np.trace(np.linalg.solve(Sw, Sb))),
        "J3": float(np.log(det_b / det_w)),
    }


def binned_chi_square(values: np.ndarray, y: np.ndarray, n_bins: int = N_QUANTILE_BINS) -> dict:
    """Pearson chi-square score for a class-by-quantile-bin contingency table."""
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(values, quantiles))
    if len(edges) < 3:
        raise ValueError("Quantile binning produced fewer than two non-empty bins.")
    bin_id = np.searchsorted(edges[1:-1], values, side="right")
    classes = np.unique(y)
    observed = np.asarray(
        [[np.sum((y == label) & (bin_id == b)) for b in range(len(edges) - 1)] for label in classes],
        dtype=float,
    )
    expected = observed.sum(axis=1, keepdims=True) * observed.sum(axis=0, keepdims=True) / len(y)
    if np.any(expected <= 0):
        raise ValueError("A contingency-table expected frequency is non-positive.")
    statistic = float(np.sum((observed - expected) ** 2 / expected))
    degrees_of_freedom = int((len(classes) - 1) * (observed.shape[1] - 1))
    return {
        "score": statistic,
        "bins": int(observed.shape[1]),
        "degrees_of_freedom": degrees_of_freedom,
        "min_expected": float(expected.min()),
        "edges": [float(x) for x in edges],
        "observed": observed.astype(int).tolist(),
    }


def filter_scores(X: np.ndarray, y: np.ndarray) -> dict[str, dict]:
    result: dict[str, dict] = {}
    for j, name in enumerate(FEATURES):
        class_correlations = []
        for label in np.unique(y):
            indicator = (y == label).astype(float)
            class_correlations.append(abs(float(np.corrcoef(X[:, j], indicator)[0, 1])))
        result[name] = {
            "pearson_mean_abs": float(np.mean(class_correlations)),
            "variance_population_cm2": float(np.var(X[:, j], ddof=0)),
            "chi2": binned_chi_square(X[:, j], y),
        }
    return result


def all_pair_scores(X: np.ndarray, y: np.ndarray) -> list[dict]:
    return [
        {
            "pair": [FEATURES[i] for i in pair],
            **separability_scores(X, y, pair),
        }
        for pair in PAIRS
    ]


def select_pair(method: str, X: np.ndarray, y: np.ndarray) -> tuple[tuple[int, ...], list[float]]:
    if method in ("J1", "J2", "J3"):
        score_rows = all_pair_scores(X, y)
        scores = [row[method] for row in score_rows]
        return PAIRS[int(np.argmax(scores))], scores

    table = filter_scores(X, y)
    if method == "Pearson":
        values = [table[name]["pearson_mean_abs"] for name in FEATURES]
    elif method == "MaxVar":
        values = [table[name]["variance_population_cm2"] for name in FEATURES]
    elif method == "Chi2":
        values = [table[name]["chi2"]["score"] for name in FEATURES]
    else:
        raise ValueError(f"Unsupported selector: {method}")
    # Stable ordering: ties follow the feature order at the top of the file.
    selected = sorted(range(len(FEATURES)), key=lambda i: (-values[i], i))[:2]
    return tuple(sorted(selected)), [float(value) for value in values]


def stratified_folds(y: np.ndarray, n_splits: int = N_FOLDS, seed: int = RANDOM_STATE):
    """Deterministic stratified fold allocation with class counts balanced per fold."""
    classes = np.unique(y)
    encoded = np.searchsorted(classes, y)
    sorted_labels = np.sort(encoded)
    allocation = np.asarray(
        [np.bincount(sorted_labels[i::n_splits], minlength=len(classes)) for i in range(n_splits)]
    )
    rng = np.random.RandomState(seed)
    test_fold = np.empty(len(y), dtype=int)
    for class_id in range(len(classes)):
        folds_for_class = np.arange(n_splits).repeat(allocation[:, class_id])
        rng.shuffle(folds_for_class)
        test_fold[encoded == class_id] = folds_for_class
    return [
        (np.flatnonzero(test_fold != fold), np.flatnonzero(test_fold == fold))
        for fold in range(n_splits)
    ]


def knn_predict(train_X: np.ndarray, train_y: np.ndarray, test_X: np.ndarray, k: int = K_NEIGHBORS) -> np.ndarray:
    """Standardize from the training subset, then use deterministic Euclidean 5-NN."""
    mean = train_X.mean(axis=0)
    scale = train_X.std(axis=0, ddof=0)
    scale[scale == 0] = 1.0
    train_scaled = (train_X - mean) / scale
    test_scaled = (test_X - mean) / scale
    classes = np.unique(train_y)
    predictions = []
    for row in test_scaled:
        distance2 = np.sum((train_scaled - row) ** 2, axis=1)
        nearest = np.argsort(distance2, kind="stable")[:k]
        votes = np.asarray([np.sum(train_y[nearest] == label) for label in classes])
        predictions.append(classes[int(np.argmax(votes))])
    return np.asarray(predictions)


def wrapper_cv_scores(X: np.ndarray, y: np.ndarray, seed: int = RANDOM_STATE) -> list[dict]:
    scores = []
    folds = stratified_folds(y, N_FOLDS, seed)
    for pair in PAIRS:
        fold_accuracy = []
        for train_idx, valid_idx in folds:
            predicted = knn_predict(
                X[train_idx][:, pair], y[train_idx], X[valid_idx][:, pair]
            )
            fold_accuracy.append(float(np.mean(predicted == y[valid_idx])))
        scores.append(
            {
                "pair": [FEATURES[i] for i in pair],
                "fold_accuracy": fold_accuracy,
                "mean_accuracy": float(np.mean(fold_accuracy)),
            }
        )
    return scores


def wrapper_select(X: np.ndarray, y: np.ndarray, seed: int = RANDOM_STATE) -> tuple[tuple[int, ...], list[dict]]:
    scores = wrapper_cv_scores(X, y, seed)
    # np.argmax picks the first candidate pair in PAIRS when means are tied.
    winner = int(np.argmax([item["mean_accuracy"] for item in scores]))
    return PAIRS[winner], scores


def evaluate_outer_folds(X: np.ndarray, y: np.ndarray) -> dict[str, dict]:
    results: dict[str, dict] = {}
    outer = stratified_folds(y, N_FOLDS, RANDOM_STATE)
    for method in METHODS:
        fold_rows = []
        for fold_no, (train_idx, test_idx) in enumerate(outer, start=1):
            train_X, train_y = X[train_idx], y[train_idx]
            if method == "All4":
                pair = tuple(range(4))
            elif method == "Wrapper":
                pair, _ = wrapper_select(train_X, train_y, RANDOM_STATE)
            else:
                pair, _ = select_pair(method, train_X, train_y)
            predicted = knn_predict(
                train_X[:, pair], train_y, X[test_idx][:, pair]
            )
            accuracy = float(np.mean(predicted == y[test_idx]))
            fold_rows.append(
                {
                    "fold": fold_no,
                    "selected_features": [FEATURES[i] for i in pair],
                    "correct": int(np.sum(predicted == y[test_idx])),
                    "test_size": int(len(test_idx)),
                    "accuracy": accuracy,
                }
            )
        values = np.asarray([row["accuracy"] for row in fold_rows], dtype=float)
        results[method] = {
            "folds": fold_rows,
            "mean_accuracy": float(values.mean()),
            "sample_sd": float(values.std(ddof=1)),
        }
    return results


def analyze(data_path: Path) -> dict:
    X, y = load_data(data_path)
    pair_rows = all_pair_scores(X, y)
    filters = filter_scores(X, y)
    full_wrapper = wrapper_cv_scores(X, y, RANDOM_STATE)
    max_mean = max(item["mean_accuracy"] for item in full_wrapper)
    full_wrapper_ties = [
        item for item in full_wrapper if abs(item["mean_accuracy"] - max_mean) <= 1e-12
    ]
    wrapper_tiebreak = full_wrapper_ties[0] if full_wrapper_ties else None
    pair_labels = {}
    for method in ("J1", "J2", "J3", "Pearson", "MaxVar", "Chi2"):
        pair, values = select_pair(method, X, y)
        pair_labels[method] = {
            "selected_features": [FEATURES[i] for i in pair],
            "scores_in_candidate_order": values,
        }
    outer_training_min_expected = min(
        binned_chi_square(X[train_idx, j], y[train_idx])["min_expected"]
        for train_idx, _ in stratified_folds(y, N_FOLDS, RANDOM_STATE)
        for j in range(len(FEATURES))
    )
    return {
        "dataset": {
            "file": data_path.name,
            "version": "historical UCI iris.data",
            "rows": int(X.shape[0]),
            "features": list(FEATURES),
            "classes": {name: int(np.sum(y == name)) for name in CLASSES},
            "row_35": [float(x) for x in X[34]],
            "row_38": [float(x) for x in X[37]],
        },
        "settings": {
            "outer_folds": N_FOLDS,
            "inner_folds": N_FOLDS,
            "shuffle": True,
            "random_state": RANDOM_STATE,
            "knn_k": K_NEIGHBORS,
            "standardization": "fit on each training subset only",
            "quantile_bins": N_QUANTILE_BINS,
            "quantile_edges_are_fit_from_training_subset": True,
            "wrapper_tiebreak": "first lexicographic candidate pair in original feature order",
        },
        "global_descriptive_pair_scores": pair_rows,
        "global_filter_scores": filters,
        "outer_training_min_expected_frequency": float(outer_training_min_expected),
        "global_selector_results": pair_labels,
        "full_data_wrapper_inner_cv": {
            "candidate_scores": full_wrapper,
            "best_mean_accuracy": float(max_mean),
            "tied_best_pairs": full_wrapper_ties,
            "first_pair_after_tiebreak": wrapper_tiebreak["pair"] if wrapper_tiebreak else None,
        },
        "nested_outer_evaluation": evaluate_outer_folds(X, y),
        "petal_length_width_correlation": float(np.corrcoef(X[:, 2], X[:, 3])[0, 1]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).with_name("iris.data"),
        help="path to the historical UCI iris.data CSV (default: next to this script)",
    )
    args = parser.parse_args()
    result = analyze(args.data)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
