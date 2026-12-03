#!/usr/bin/env python3
"""课程手写数字分类实验：Bernoulli Bayes、Fisher LDA 与一对一 SVM。

仅依赖 NumPy 和 Pillow。SVM 的两类软间隔优化通过 SMO 完成，代码可
直接复现课程要求的 40/10 分层划分、内部参数比较和五折高阶验证。
"""

from __future__ import annotations

import csv
from itertools import combinations
import json
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "202610月第一次实验要求" / "2-手写数字集"
OUT_DIR = BASE_DIR / "结果"
CLASSES = np.arange(10, dtype=int)
SEED = 2026
MAIN_THRESHOLD = 0.05
THRESHOLDS = (0.02, 0.05, 0.10, 0.15)
SVM_C_VALUES = (0.1, 1.0, 10.0)
RBF_GAMMAS = (0.01, 0.04, 0.16)


def ensure_output_dir() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)


def numeric_filename_key(path: Path) -> tuple[int, str]:
    match = re.search(r"(\d+)(?=\.png$)", path.name, re.IGNORECASE)
    return (int(match.group(1)) if match else -1, path.name)


def image_occupancy(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """返回 5×5 区块白色笔画占比和灰度图；28×28 图像按等比例边界切块。"""
    image = Image.open(path).convert("L")
    gray = np.asarray(image, dtype=np.uint8)
    if gray.shape != (28, 28):
        raise ValueError(f"预期 28×28 图像，实际为 {gray.shape}: {path}")
    white = gray >= 128
    occupancy = np.empty((5, 5), dtype=float)
    for row in range(5):
        r0, r1 = row * 28 // 5, (row + 1) * 28 // 5
        for col in range(5):
            c0, c1 = col * 28 // 5, (col + 1) * 28 // 5
            occupancy[row, col] = white[r0:r1, c0:c1].mean()
    return occupancy.reshape(-1), gray


def load_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, list[Path], tuple[np.ndarray, np.ndarray]]:
    paths: list[Path] = []
    labels: list[int] = []
    occupancies: list[np.ndarray] = []
    first_gray: np.ndarray | None = None
    first_occupancy: np.ndarray | None = None

    if not DATA_DIR.is_dir():
        raise FileNotFoundError(f"找不到课程图片目录：{DATA_DIR}")
    for label in CLASSES:
        class_dir = DATA_DIR / str(label)
        class_files = sorted(class_dir.glob("*.png"), key=numeric_filename_key)
        if len(class_files) != 50:
            raise ValueError(f"类别 {label} 应有 50 张图片，实际为 {len(class_files)}")
        for image_path in class_files:
            occupancy, gray = image_occupancy(image_path)
            if first_gray is None:
                first_gray = gray
                first_occupancy = occupancy
            paths.append(image_path)
            labels.append(int(label))
            occupancies.append(occupancy)

    if first_gray is None or first_occupancy is None:
        raise ValueError("图片目录为空")
    return (
        np.asarray(occupancies, dtype=float),
        np.asarray(labels, dtype=int),
        np.asarray([path.name for path in paths], dtype=object),
        paths,
        (first_gray, first_occupancy),
    )


def make_five_folds(y: np.ndarray, seed: int = SEED) -> tuple[np.ndarray, list[np.ndarray]]:
    """每类独立打乱后分为 5 折，每折恰有 10 张/类。"""
    rng = np.random.default_rng(seed)
    fold_id = np.full(len(y), -1, dtype=int)
    folds: list[list[int]] = [[] for _ in range(5)]
    for label in CLASSES:
        idx = np.flatnonzero(y == label)
        if len(idx) != 50:
            raise ValueError(f"类别 {label} 的样本数不是 50")
        rng.shuffle(idx)
        for fold, part in enumerate(np.array_split(idx, 5)):
            fold_id[part] = fold
            folds[fold].extend(part.tolist())
    return fold_id, [np.asarray(sorted(fold), dtype=int) for fold in folds]


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    if not rows and not fieldnames:
        return
    names = fieldnames or list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, labels: np.ndarray = CLASSES) -> np.ndarray:
    index = {int(label): i for i, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    for true_label, pred_label in zip(y_true, y_pred):
        matrix[index[int(true_label)], index[int(pred_label)]] += 1
    return matrix


def metrics_from_confusion(matrix: np.ndarray) -> dict[str, float]:
    support = matrix.sum(axis=1).astype(float)
    predicted = matrix.sum(axis=0).astype(float)
    true_positive = np.diag(matrix).astype(float)
    precision = np.divide(true_positive, predicted, out=np.zeros_like(true_positive), where=predicted > 0)
    recall = np.divide(true_positive, support, out=np.zeros_like(true_positive), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(precision), where=(precision + recall) > 0)
    total = float(matrix.sum())
    accuracy = float(true_positive.sum() / total) if total else 0.0
    weighted_precision = float(np.average(precision, weights=support)) if total else 0.0
    weighted_recall = float(np.average(recall, weights=support)) if total else 0.0
    weighted_f1 = float(np.average(f1, weights=support)) if total else 0.0
    return {
        "accuracy": accuracy,
        "error_rate": 1.0 - accuracy,
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1,
        "precision_by_class": precision,
        "recall_by_class": recall,
        "f1_by_class": f1,
        "support_by_class": support.astype(int),
    }


def fit_bernoulli_nb(X: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    class_counts = np.asarray([(y == label).sum() for label in CLASSES], dtype=float)
    priors = class_counts / len(y)
    probabilities = np.empty((len(CLASSES), X.shape[1]), dtype=float)
    for label in CLASSES:
        class_rows = X[y == label]
        probabilities[label] = (class_rows.sum(axis=0) + alpha) / (len(class_rows) + 2 * alpha)
    return probabilities, priors


def predict_bernoulli_nb(model: tuple[np.ndarray, np.ndarray], X: np.ndarray) -> np.ndarray:
    probabilities, priors = model
    p = np.clip(probabilities, 1e-12, 1 - 1e-12)
    log_probability = np.log(p)
    log_absence = np.log1p(-p)
    scores = X @ log_probability.T + (1 - X) @ log_absence.T + np.log(priors)[None, :]
    return CLASSES[np.argmax(scores, axis=1)]


def fisher_regularized_covariance(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    means = np.stack([X[y == label].mean(axis=0) for label in CLASSES])
    within = np.zeros((X.shape[1], X.shape[1]), dtype=float)
    for label in CLASSES:
        centered = X[y == label] - means[label]
        within += centered.T @ centered
    covariance = within / max(len(y) - len(CLASSES), 1)
    scale = max(float(np.trace(covariance)) / X.shape[1], 1e-8)
    regularization = 1e-3 * scale
    covariance = covariance + regularization * np.eye(X.shape[1])
    return means, covariance, regularization


def fit_fisher(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    means, covariance, regularization = fisher_regularized_covariance(X, y)
    class_counts = np.asarray([(y == label).sum() for label in CLASSES], dtype=float)
    priors = class_counts / len(y)
    weights = np.linalg.solve(covariance, means.T).T
    intercepts = -0.5 * np.einsum("ij,ij->i", means, weights) + np.log(priors)
    return weights, intercepts, regularization


def predict_fisher(model: tuple[np.ndarray, np.ndarray, float], X: np.ndarray) -> np.ndarray:
    weights, intercepts, _ = model
    return CLASSES[np.argmax(X @ weights.T + intercepts[None, :], axis=1)]


def fisher_binary_prior_analysis(
    X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray
) -> list[dict]:
    labels = (3, 8)
    train_mask = np.isin(y_train, labels)
    test_mask = np.isin(y_test, labels)
    train_x, train_y = X_train[train_mask], y_train[train_mask]
    test_x, test_y = X_test[test_mask], y_test[test_mask]
    mean3 = train_x[train_y == 3].mean(axis=0)
    mean8 = train_x[train_y == 8].mean(axis=0)
    within = np.zeros((train_x.shape[1], train_x.shape[1]), dtype=float)
    for label in labels:
        centered = train_x[train_y == label] - train_x[train_y == label].mean(axis=0)
        within += centered.T @ centered
    covariance = within / max(len(train_y) - 2, 1)
    scale = max(float(np.trace(covariance)) / train_x.shape[1], 1e-8)
    covariance += (1e-3 * scale) * np.eye(train_x.shape[1])
    direction = np.linalg.solve(covariance, mean3 - mean8)
    z_train = train_x @ direction
    z_test = test_x @ direction
    m3 = float(z_train[train_y == 3].mean())
    m8 = float(z_train[train_y == 8].mean())
    pooled_variance = float(
        (np.square(z_train[train_y == 3] - m3).sum() + np.square(z_train[train_y == 8] - m8).sum())
        / max(len(z_train) - 2, 1)
    )
    pooled_variance = max(pooled_variance, 1e-12)
    rows: list[dict] = []
    for prior3 in (0.5, 0.7, 0.9):
        scores3 = -0.5 * np.square(z_test - m3) / pooled_variance + math.log(prior3)
        scores8 = -0.5 * np.square(z_test - m8) / pooled_variance + math.log(1.0 - prior3)
        prediction = np.where(scores3 >= scores8, 3, 8)
        matrix = confusion_matrix(test_y, prediction, np.asarray(labels, dtype=int))
        metric = metrics_from_confusion(matrix)
        rows.append({
            "prior_digit3": prior3,
            "prior_digit8": 1.0 - prior3,
            "accuracy": metric["accuracy"],
            "precision_digit3": float(metric["precision_by_class"][0]),
            "recall_digit3": float(metric["recall_by_class"][0]),
            "f1_digit3": float(metric["f1_by_class"][0]),
            "recall_digit8": float(metric["recall_by_class"][1]),
            "f1_digit8": float(metric["f1_by_class"][1]),
            "correct_digit3": int(matrix[0, 0]),
            "missed_digit3_as_8": int(matrix[0, 1]),
            "correct_digit8": int(matrix[1, 1]),
            "missed_digit8_as_3": int(matrix[1, 0]),
        })
    return rows


def kernel_matrix(X1: np.ndarray, X2: np.ndarray, kernel: str, gamma: float = 0.04) -> np.ndarray:
    if kernel == "linear":
        return X1 @ X2.T
    if kernel == "rbf":
        norm1 = np.sum(X1 * X1, axis=1)[:, None]
        norm2 = np.sum(X2 * X2, axis=1)[None, :]
        distances = np.maximum(norm1 + norm2 - 2 * (X1 @ X2.T), 0.0)
        return np.exp(-gamma * distances)
    raise ValueError(f"不支持的核函数：{kernel}")


def train_binary_smo(
    K: np.ndarray,
    y: np.ndarray,
    C_bounds: np.ndarray,
    seed: int,
    tolerance: float = 1e-3,
    max_passes: int = 8,
    max_iterations: int = 12000,
) -> dict:
    """Platt SMO；K 为训练核矩阵，C_bounds 允许一对多分类采用平衡类别权重。"""
    n = len(y)
    alpha = np.zeros(n, dtype=float)
    bias = 0.0
    errors = -y.astype(float).copy()
    rng = np.random.default_rng(seed)
    passes = 0
    iteration = 0
    changed_total = 0
    eps = 1e-7

    while passes < max_passes and iteration < max_iterations:
        changed = 0
        for i in range(n):
            if iteration >= max_iterations:
                break
            iteration += 1
            ei = float(errors[i])
            yi = float(y[i])
            ci = float(C_bounds[i])
            violates = (yi * ei < -tolerance and alpha[i] < ci - eps) or (yi * ei > tolerance and alpha[i] > eps)
            if not violates:
                continue

            gaps = np.abs(ei - errors)
            gaps[i] = -1.0
            candidates = np.argsort(gaps)[::-1][: min(20, n - 1)]
            if len(candidates) > 1:
                tail = candidates[1:].copy()
                rng.shuffle(tail)
                candidates = np.concatenate((candidates[:1], tail))
            updated = False

            for j_raw in candidates:
                j = int(j_raw)
                yj = float(y[j])
                cj = float(C_bounds[j])
                alpha_i_old, alpha_j_old = float(alpha[i]), float(alpha[j])
                if yi != yj:
                    low = max(0.0, alpha_j_old - alpha_i_old)
                    high = min(cj, ci + alpha_j_old - alpha_i_old)
                else:
                    low = max(0.0, alpha_i_old + alpha_j_old - ci)
                    high = min(cj, alpha_i_old + alpha_j_old)
                if high - low < eps:
                    continue

                eta = 2.0 * K[i, j] - K[i, i] - K[j, j]
                if eta >= -1e-12:
                    continue
                alpha_j_new = alpha_j_old - yj * (ei - float(errors[j])) / eta
                alpha_j_new = min(high, max(low, alpha_j_new))
                if abs(alpha_j_new - alpha_j_old) < eps * (1.0 + abs(alpha_j_new) + abs(alpha_j_old)):
                    continue
                alpha_i_new = alpha_i_old + yi * yj * (alpha_j_old - alpha_j_new)
                delta_i = alpha_i_new - alpha_i_old
                delta_j = alpha_j_new - alpha_j_old

                b1 = bias - ei - yi * delta_i * K[i, i] - yj * delta_j * K[i, j]
                b2 = bias - float(errors[j]) - yi * delta_i * K[i, j] - yj * delta_j * K[j, j]
                if eps < alpha_i_new < ci - eps:
                    new_bias = b1
                elif eps < alpha_j_new < cj - eps:
                    new_bias = b2
                else:
                    new_bias = 0.5 * (b1 + b2)

                alpha[i] = alpha_i_new
                alpha[j] = alpha_j_new
                delta_bias = new_bias - bias
                errors += yi * delta_i * K[:, i] + yj * delta_j * K[:, j] + delta_bias
                bias = new_bias
                changed += 1
                changed_total += 1
                updated = True
                break

            if not updated:
                continue

        passes = 0 if changed else passes + 1

    support = np.flatnonzero(alpha > 1e-6)
    return {
        "support": support,
        "coefficients": alpha[support] * y[support],
        "bias": float(bias),
        "iterations": int(iteration),
        "updates": int(changed_total),
        "converged": passes >= max_passes,
    }


def fit_svm_ovo(
    X: np.ndarray, y: np.ndarray, kernel: str, C: float, gamma: float, seed: int
) -> tuple[list[dict], str]:
    models: list[dict] = []
    total_support = 0
    total_iterations = 0
    convergence_count = 0
    for pair_index, (class_a, class_b) in enumerate(combinations(CLASSES.tolist(), 2)):
        pair_mask = (y == class_a) | (y == class_b)
        pair_X = X[pair_mask]
        pair_y = np.where(y[pair_mask] == class_a, 1.0, -1.0)
        K = kernel_matrix(pair_X, pair_X, kernel, gamma)
        bounds = np.full(len(pair_y), C, dtype=float)
        model = train_binary_smo(K, pair_y, bounds, seed + pair_index * 37)
        model["positive_label"] = int(class_a)
        model["negative_label"] = int(class_b)
        model["support_vectors"] = pair_X[model["support"]]
        total_support += len(model["support"])
        total_iterations += int(model["iterations"])
        convergence_count += int(bool(model["converged"]))
        models.append(model)
    mean_support = total_support / max(len(models), 1)
    mean_iterations = total_iterations / max(len(models), 1)
    summary = (
        f"{len(models)} 对；每对平均 {mean_support:.1f} 个支持向量；"
        f"平均 {mean_iterations:.0f} 次样本扫描；收敛 {convergence_count}/{len(models)}"
    )
    return models, summary


def predict_svm_ovo(
    models: list[dict], X_query: np.ndarray, kernel: str, gamma: float
) -> np.ndarray:
    votes = np.zeros((len(X_query), len(CLASSES)), dtype=int)
    margins = np.zeros((len(X_query), len(CLASSES)), dtype=float)
    for model in models:
        support_vectors = model["support_vectors"]
        decision = kernel_matrix(X_query, support_vectors, kernel, gamma) @ model["coefficients"] + model["bias"]
        class_a, class_b = model["positive_label"], model["negative_label"]
        choose_a = decision >= 0
        votes[choose_a, class_a] += 1
        votes[~choose_a, class_b] += 1
        margins[:, class_a] += decision
        margins[:, class_b] -= decision
    winners = np.empty(len(X_query), dtype=int)
    for i in range(len(X_query)):
        most_votes = int(votes[i].max())
        tied = np.flatnonzero(votes[i] == most_votes)
        winners[i] = int(tied[np.argmax(margins[i, tied])])
    return winners


def svm_parameter_search(X_train: np.ndarray, y_train: np.ndarray, seed: int) -> tuple[list[dict], dict, dict, list[str]]:
    rng = np.random.default_rng(seed)
    fit_parts: list[int] = []
    validation_parts: list[int] = []
    for label in CLASSES:
        idx = np.flatnonzero(y_train == label).copy()
        rng.shuffle(idx)
        validation_parts.extend(idx[:8].tolist())
        fit_parts.extend(idx[8:].tolist())
    fit_idx = np.asarray(sorted(fit_parts), dtype=int)
    validation_idx = np.asarray(sorted(validation_parts), dtype=int)
    X_fit, y_fit = X_train[fit_idx], y_train[fit_idx]
    X_validation, y_validation = X_train[validation_idx], y_train[validation_idx]
    grid_rows: list[dict] = []
    logs: list[str] = []

    candidates: list[tuple[str, float, float]] = [("linear", C, 0.0) for C in SVM_C_VALUES]
    candidates.extend(("rbf", C, gamma) for gamma in RBF_GAMMAS for C in SVM_C_VALUES)
    for candidate_index, (kernel, C, gamma) in enumerate(candidates):
        models, support_log = fit_svm_ovo(X_fit, y_fit, kernel, C, gamma, seed + candidate_index * 1009)
        fit_prediction = predict_svm_ovo(models, X_fit, kernel, gamma)
        fit_metric = metrics_from_confusion(confusion_matrix(y_fit, fit_prediction))
        prediction = predict_svm_ovo(models, X_validation, kernel, gamma)
        metric = metrics_from_confusion(confusion_matrix(y_validation, prediction))
        grid_rows.append({
            "kernel": kernel,
            "C": C,
            "gamma": gamma if kernel == "rbf" else "",
            "fit_accuracy": fit_metric["accuracy"],
            "fit_macro_f1": fit_metric["macro_f1"],
            "validation_accuracy": metric["accuracy"],
            "validation_macro_precision": metric["macro_precision"],
            "validation_macro_recall": metric["macro_recall"],
            "validation_macro_f1": metric["macro_f1"],
            "fit_samples": len(fit_idx),
            "validation_samples": len(validation_idx),
            "support_iteration_summary": support_log,
        })
        logs.append(f"{kernel} C={C:g} gamma={gamma:g}: val F1={metric['macro_f1']:.3f}")

    linear_rows = [row for row in grid_rows if row["kernel"] == "linear"]
    rbf_rows = [row for row in grid_rows if row["kernel"] == "rbf"]
    best_linear_row = max(linear_rows, key=lambda row: (row["validation_macro_f1"], row["validation_accuracy"], -row["C"]))
    best_rbf_row = max(rbf_rows, key=lambda row: (row["validation_macro_f1"], row["validation_accuracy"], -row["C"], -row["gamma"]))
    best_linear = {"kernel": "linear", "C": float(best_linear_row["C"]), "gamma": 0.0}
    best_rbf = {"kernel": "rbf", "C": float(best_rbf_row["C"]), "gamma": float(best_rbf_row["gamma"])}
    return grid_rows, best_linear, best_rbf, logs


def threshold_cross_validation(occupancies: np.ndarray, y: np.ndarray, folds: list[np.ndarray]) -> tuple[list[dict], list[dict]]:
    fold_rows: list[dict] = []
    summary_rows: list[dict] = []
    all_idx = np.arange(len(y))
    for threshold in THRESHOLDS:
        X = (occupancies > threshold).astype(float)
        fold_metrics: list[dict] = []
        for fold_number, test_idx in enumerate(folds):
            train_mask = np.ones(len(y), dtype=bool)
            train_mask[test_idx] = False
            train_idx = all_idx[train_mask]
            model = fit_bernoulli_nb(X[train_idx], y[train_idx], alpha=1.0)
            prediction = predict_bernoulli_nb(model, X[test_idx])
            metric = metrics_from_confusion(confusion_matrix(y[test_idx], prediction))
            record = {
                "threshold": threshold,
                "fold": fold_number + 1,
                "train_samples": len(train_idx),
                "test_samples": len(test_idx),
                "accuracy": metric["accuracy"],
                "macro_precision": metric["macro_precision"],
                "macro_recall": metric["macro_recall"],
                "macro_f1": metric["macro_f1"],
            }
            fold_rows.append(record)
            fold_metrics.append(record)
        summary_rows.append({
            "threshold": threshold,
            "accuracy_mean": float(np.mean([row["accuracy"] for row in fold_metrics])),
            "accuracy_sd": float(np.std([row["accuracy"] for row in fold_metrics], ddof=1)),
            "macro_f1_mean": float(np.mean([row["macro_f1"] for row in fold_metrics])),
            "macro_f1_sd": float(np.std([row["macro_f1"] for row in fold_metrics], ddof=1)),
            "folds": len(folds),
        })
    return fold_rows, summary_rows


def save_summary_plots(
    example_gray: np.ndarray,
    example_occupancy: np.ndarray,
    thresholds: list[dict],
    fisher_priors: list[dict],
    svm_grid: list[dict],
    confusions: dict[str, np.ndarray],
) -> None:
    font_path_options = [
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\simsun.ttc"),
    ]
    font_path = next((path for path in font_path_options if path.exists()), None)

    def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        if font_path:
            try:
                return ImageFont.truetype(str(font_path), size=size, index=1 if bold else 0)
            except OSError:
                pass
        return ImageFont.load_default()

    # 图 1：原图、5×5 区域占有率和 T=0.05 后的二值特征。
    canvas = Image.new("RGB", (1120, 410), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((30, 20), "5×5 区块特征提取示例", fill="#17324D", font=font(27, True))
    source = Image.fromarray(example_gray.astype(np.uint8)).convert("RGB").resize((280, 280), Image.Resampling.NEAREST)
    canvas.paste(source, (45, 82))
    draw.text((45, 372), "28×28 灰度图（白色笔画）", fill="#333333", font=font(18))
    for i in range(1, 5):
        draw.line((45 + i * 56, 82, 45 + i * 56, 362), fill="#E65B4F", width=2)
        draw.line((45, 82 + i * 56, 325, 82 + i * 56), fill="#E65B4F", width=2)
    for row in range(5):
        for col in range(5):
            value = float(example_occupancy[row * 5 + col])
            x0, y0 = 430 + col * 92, 95 + row * 56
            shade = int(245 - 155 * value)
            draw.rectangle((x0, y0, x0 + 78, y0 + 44), fill=(shade, min(255, shade + 7), 255), outline="#96A6B4")
            draw.text((x0 + 12, y0 + 12), f"{value:.2f}", fill="#142B40", font=font(17))
    draw.text((430, 372), "区块白色像素占比", fill="#333333", font=font(18))
    for row in range(5):
        for col in range(5):
            value = float(example_occupancy[row * 5 + col])
            active = value > MAIN_THRESHOLD
            x0, y0 = 940 + col * 30, 112 + row * 42
            draw.rectangle((x0, y0, x0 + 23, y0 + 30), fill="#2D7BB5" if active else "#F1F3F5", outline="#7D8C99")
    draw.text((920, 372), "T=0.05 二值特征", fill="#333333", font=font(18))
    canvas.save(OUT_DIR / "图1_特征提取.png")

    # 图 2：四种分类器的 10×10 混淆矩阵。
    panel_w, panel_h = 530, 420
    canvas = Image.new("RGB", (panel_w * 2, panel_h * 2), "white")
    draw = ImageDraw.Draw(canvas)
    titles = ["Bernoulli Bayes", "Fisher 线性判别", "SVM 线性核", "SVM RBF 核"]
    keys = ["Bayes", "Fisher", "SVM-linear", "SVM-rbf"]
    for panel, (key, title) in enumerate(zip(keys, titles)):
        matrix = confusions[key]
        ox = (panel % 2) * panel_w
        oy = (panel // 2) * panel_h
        draw.text((ox + 80, oy + 12), title, fill="#17324D", font=font(23, True))
        x_start, y_start, cell = ox + 86, oy + 64, 32
        draw.text((ox + 8, oy + 43), "真实类 ↓   预测类 →", fill="#455A6B", font=font(13))
        maximum = max(1, int(matrix.max()))
        for i in range(10):
            draw.text((x_start - 22, y_start + i * cell + 8), str(i), fill="#283746", font=font(13))
            draw.text((x_start + i * cell + 11, y_start - 20), str(i), fill="#283746", font=font(13))
            for j in range(10):
                value = int(matrix[i, j])
                strength = value / maximum
                color = (int(244 - 95 * strength), int(249 - 80 * strength), 255)
                x0, y0 = x_start + j * cell, y_start + i * cell
                draw.rectangle((x0, y0, x0 + cell - 1, y0 + cell - 1), fill=color, outline="white")
                if value:
                    text_color = "#16324F" if strength < 0.6 else "white"
                    bbox = draw.textbbox((0, 0), str(value), font=font(12))
                    tw = bbox[2] - bbox[0]
                    draw.text((x0 + (cell - tw) / 2, y0 + 7), str(value), fill=text_color, font=font(12))
        correct = int(np.trace(matrix))
        total = int(matrix.sum())
        draw.text((x_start, y_start + 10 * cell + 8), f"正确 {correct}/{total}", fill="#455A6B", font=font(14))
    canvas.save(OUT_DIR / "图2_测试集混淆矩阵.png")

    # 图 3：五折交叉验证下不同 T 的 Bayes 宏 F1。
    canvas = Image.new("RGB", (850, 490), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((35, 18), "特征占有率阈值与 Bayes 宏 F1", fill="#17324D", font=font(25, True))
    x0, y0, width, height = 105, 75, 690, 315
    low, high = 0.0, 1.0
    for tick in range(6):
        value = low + (high - low) * tick / 5
        y = y0 + height - int(height * value)
        draw.line((x0, y, x0 + width, y), fill="#E5E9ED", width=1)
        draw.text((45, y - 8), f"{value:.1f}", fill="#455A6B", font=font(14))
    draw.line((x0, y0, x0, y0 + height), fill="#526779", width=2)
    draw.line((x0, y0 + height, x0 + width, y0 + height), fill="#526779", width=2)
    points = []
    for i, row in enumerate(thresholds):
        x = x0 + 55 + i * (width - 110) / max(len(thresholds) - 1, 1)
        value = float(row["macro_f1_mean"])
        sd = float(row["macro_f1_sd"])
        y = y0 + height - int(height * value)
        y_top = y0 + height - int(height * min(1.0, value + sd))
        y_bottom = y0 + height - int(height * max(0.0, value - sd))
        draw.line((x, y_top, x, y_bottom), fill="#E18135", width=3)
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill="#277DA1", outline="white", width=2)
        draw.text((x - 23, y0 + height + 13), f"{float(row['threshold']):.2f}", fill="#283746", font=font(15))
        draw.text((x - 32, y - 31), f"{value:.3f}", fill="#17324D", font=font(14, True))
        points.append((x, y))
    if len(points) > 1:
        draw.line(points, fill="#277DA1", width=3)
    draw.text((305, 443), "区块占有率阈值 T（误差线为折间标准差）", fill="#455A6B", font=font(16))
    canvas.save(OUT_DIR / "图3_阈值敏感性.png")

    # 图 4：SVM 参数比较（验证集宏 F1）。
    canvas = Image.new("RGB", (900, 500), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((35, 18), "SVM 验证集参数比较（宏 F1）", fill="#17324D", font=font(25, True))
    x0, y0, width, height = 110, 88, 700, 310
    rbfs = [row for row in svm_grid if row["kernel"] == "rbf"]
    c_values = sorted({float(row["C"]) for row in rbfs})
    gamma_values = sorted({float(row["gamma"]) for row in rbfs})
    cell_w, cell_h = 122, 62
    for ri, gamma in enumerate(gamma_values):
        draw.text((22, y0 + ri * cell_h + 20), f"γ={gamma:g}", fill="#283746", font=font(16))
        for ci, C in enumerate(c_values):
            row = next(row for row in rbfs if float(row["C"]) == C and float(row["gamma"]) == gamma)
            value = float(row["validation_macro_f1"])
            strength = max(0.0, min(1.0, value))
            color = (int(243 - 112 * strength), int(248 - 95 * strength), 255)
            x, y = x0 + ci * cell_w, y0 + ri * cell_h
            draw.rectangle((x, y, x + cell_w - 4, y + cell_h - 4), fill=color, outline="#FFFFFF", width=2)
            draw.text((x + 39, y + 8), f"C={C:g}", fill="#283746", font=font(15))
            draw.text((x + 35, y + 32), f"F1={value:.3f}", fill="#17324D", font=font(15, True))
    linear_rows = [row for row in svm_grid if row["kernel"] == "linear"]
    bar_x, bar_y = 550, 106
    draw.text((bar_x, 80), "线性核", fill="#17324D", font=font(19, True))
    for i, row in enumerate(sorted(linear_rows, key=lambda item: float(item["C"]))):
        value = float(row["validation_macro_f1"])
        y = bar_y + i * 76
        draw.text((bar_x, y), f"C={float(row['C']):g}", fill="#283746", font=font(15))
        draw.rectangle((bar_x + 62, y + 1, bar_x + 62 + 190 * value, y + 23), fill="#277DA1")
        draw.text((bar_x + 264, y), f"{value:.3f}", fill="#17324D", font=font(15))
    draw.text((110, 440), "RBF 核行：γ；列：C。参数依据内部验证集宏 F1 选择。", fill="#455A6B", font=font(16))
    canvas.save(OUT_DIR / "图4_SVM参数比较.png")

    # 图 5：Fisher 的先验概率影响。
    canvas = Image.new("RGB", (850, 470), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((35, 18), "Fisher 判别对数字 3 与 8 的先验敏感性", fill="#17324D", font=font(25, True))
    x0, y0, width, height = 110, 78, 670, 300
    for tick in range(6):
        value = tick / 5
        y = y0 + height - int(height * value)
        draw.line((x0, y, x0 + width, y), fill="#E5E9ED", width=1)
        draw.text((47, y - 8), f"{value:.1f}", fill="#455A6B", font=font(13))
    draw.line((x0, y0, x0, y0 + height), fill="#526779", width=2)
    draw.line((x0, y0 + height, x0 + width, y0 + height), fill="#526779", width=2)
    x_points = []
    for i, row in enumerate(fisher_priors):
        x = x0 + 80 + i * (width - 160) / max(len(fisher_priors) - 1, 1)
        x_points.append(x)
        draw.text((x - 30, y0 + height + 13), f"{float(row['prior_digit3']):.1f}", fill="#283746", font=font(15))
    series = [
        ("数字 3 召回率", "recall_digit3", "#277DA1"),
        ("数字 3 精确率", "precision_digit3", "#D98636"),
        ("数字 8 召回率", "recall_digit8", "#6B8E4E"),
    ]
    for label, key, color in series:
        points = []
        for x, row in zip(x_points, fisher_priors):
            value = float(row[key])
            y = y0 + height - int(height * value)
            points.append((x, y))
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color)
        if len(points) > 1:
            draw.line(points, fill=color, width=3)
    for i, (label, _, color) in enumerate(series):
        x, y = 175 + i * 205, 430
        draw.line((x, y + 8, x + 27, y + 8), fill=color, width=3)
        draw.text((x + 35, y), label, fill="#283746", font=font(14))
    canvas.save(OUT_DIR / "图5_Fisher先验敏感性.png")


def main() -> None:
    ensure_output_dir()
    occupancies, y, filenames, paths, example = load_dataset()
    fold_id, folds = make_five_folds(y, SEED)
    X = (occupancies > MAIN_THRESHOLD).astype(float)
    test_idx = folds[0]
    train_idx = np.flatnonzero(fold_id != 0)
    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    # 固定的 40/10 分层划分清单及折号，便于逐样本复现。
    split_rows = []
    for idx, path in enumerate(paths):
        split_rows.append({
            "file": str(path.relative_to(BASE_DIR)),
            "label": int(y[idx]),
            "fold": int(fold_id[idx]) + 1,
            "main_split": "test" if fold_id[idx] == 0 else "train",
        })
    write_csv(OUT_DIR / "数据划分清单.csv", split_rows)

    predictions: dict[str, np.ndarray] = {}
    model_logs: list[str] = []
    bayes = fit_bernoulli_nb(X_train, y_train, alpha=1.0)
    predictions["Bayes"] = predict_bernoulli_nb(bayes, X_test)
    fisher = fit_fisher(X_train, y_train)
    predictions["Fisher"] = predict_fisher(fisher, X_test)
    model_logs.append(f"Fisher 协方差正则项 λ={fisher[2]:.8f}")

    svm_grid, best_linear, best_rbf, tuning_logs = svm_parameter_search(X_train, y_train, SEED + 1)
    model_logs.extend(tuning_logs)
    for model_name, setting in (("SVM-linear", best_linear), ("SVM-rbf", best_rbf)):
        fitted, support_log = fit_svm_ovo(
            X_train, y_train, setting["kernel"], setting["C"], setting["gamma"], SEED + 5000 + int(setting["C"] * 10) + int(setting["gamma"] * 1000)
        )
        predictions[model_name] = predict_svm_ovo(fitted, X_test, setting["kernel"], setting["gamma"])
        setting["support_summary"] = support_log
        model_logs.append(f"{model_name} 最终模型：{support_log}")

    summary_rows: list[dict] = []
    per_class_rows: list[dict] = []
    confusions: dict[str, np.ndarray] = {}
    model_settings = {
        "Bayes": "Bernoulli 特征独立；Laplace α=1",
        "Fisher": f"共享协方差 Fisher 线性判别；λ={fisher[2]:.8f}",
        "SVM-linear": f"一对一投票；线性核；C={best_linear['C']:g}",
        "SVM-rbf": f"一对一投票；RBF 核；C={best_rbf['C']:g}，γ={best_rbf['gamma']:g}",
    }
    for model_name, prediction in predictions.items():
        matrix = confusion_matrix(y_test, prediction)
        confusions[model_name] = matrix
        metric = metrics_from_confusion(matrix)
        summary_rows.append({
            "model": model_name,
            "setting": model_settings[model_name],
            "accuracy": metric["accuracy"],
            "error_rate": metric["error_rate"],
            "macro_precision": metric["macro_precision"],
            "macro_recall": metric["macro_recall"],
            "macro_f1": metric["macro_f1"],
            "weighted_precision": metric["weighted_precision"],
            "weighted_recall": metric["weighted_recall"],
            "weighted_f1": metric["weighted_f1"],
            "test_samples": len(y_test),
        })
        for label in CLASSES:
            per_class_rows.append({
                "model": model_name,
                "digit": int(label),
                "precision": float(metric["precision_by_class"][label]),
                "recall": float(metric["recall_by_class"][label]),
                "f1": float(metric["f1_by_class"][label]),
                "support": int(metric["support_by_class"][label]),
            })
        matrix_rows = [{"true_digit": int(label), **{f"pred_{j}": int(matrix[label, j]) for j in CLASSES}} for label in CLASSES]
        write_csv(OUT_DIR / f"混淆矩阵_{model_name}.csv", matrix_rows)

    prior_rows = fisher_binary_prior_analysis(X_train, y_train, X_test, y_test)
    threshold_fold_rows, threshold_summary = threshold_cross_validation(occupancies, y, folds)

    write_csv(OUT_DIR / "模型测试集指标.csv", summary_rows)
    write_csv(OUT_DIR / "各类别指标.csv", per_class_rows)
    write_csv(OUT_DIR / "SVM参数比较.csv", svm_grid)
    write_csv(OUT_DIR / "Fisher先验敏感性.csv", prior_rows)
    write_csv(OUT_DIR / "阈值五折验证明细.csv", threshold_fold_rows)
    write_csv(OUT_DIR / "阈值五折验证汇总.csv", threshold_summary)
    save_summary_plots(example[0], example[1], threshold_summary, prior_rows, svm_grid, confusions)

    summary = {
        "data": {
            "images": int(len(y)),
            "images_per_digit": {str(label): int((y == label).sum()) for label in CLASSES},
            "image_size": [28, 28],
            "feature": "5x5 白色笔画占有率；占比严格大于 T 记为 1",
            "main_threshold": MAIN_THRESHOLD,
            "main_split_seed": SEED,
            "main_train_count": int(len(train_idx)),
            "main_test_count": int(len(test_idx)),
            "train_per_digit": 40,
            "test_per_digit": 10,
        },
        "models": summary_rows,
        "svm_selected": {"linear": best_linear, "rbf": best_rbf},
        "fisher_prior_sensitivity_digit3_vs_digit8": prior_rows,
        "bayes_threshold_5fold": threshold_summary,
        "run_notes": model_logs,
    }
    (OUT_DIR / "实验汇总.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"数据量：{len(y)} 张；训练 {len(train_idx)}，测试 {len(test_idx)}；每类 50 张。")
    print("模型测试集指标：")
    for row in summary_rows:
        print(
            f"{row['model']:12s} Acc={row['accuracy']:.3f} "
            f"Macro-P={row['macro_precision']:.3f} Macro-R={row['macro_recall']:.3f} "
            f"Macro-F1={row['macro_f1']:.3f} Error={row['error_rate']:.3f}"
        )
    print(f"SVM 选择：linear C={best_linear['C']:g}; RBF C={best_rbf['C']:g}, gamma={best_rbf['gamma']:g}")
    print("Fisher 先验分析：", json.dumps(prior_rows, ensure_ascii=False))
    print("Bayes 阈值五折汇总：", json.dumps(threshold_summary, ensure_ascii=False))
    print(f"结果目录：{OUT_DIR}")


if __name__ == "__main__":
    main()

