from __future__ import annotations

import argparse
import csv
import json
import pickle
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "结果"
SEED = 2026
CLASS_IDS = (1, 2, 3)
CLASS_NAMES = {1: "汽车", 2: "鸟", 3: "猫"}


def unpickle_batch(path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    with path.open("rb") as stream:
        obj = pickle.load(stream, encoding="bytes")
    images = np.asarray(obj[b"data"], dtype=np.uint8)
    labels = np.asarray(obj[b"labels"], dtype=np.int64)
    names = [name.decode("utf-8") if isinstance(name, bytes) else str(name)
             for name in obj.get(b"filenames", [b""] * len(labels))]
    return images, labels, names


def load_selected_data(data_dir: Path) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray, list[str]]:
    train_images, train_labels, train_names = [], [], []
    for batch_number in range(1, 6):
        batch_name = f"data_batch_{batch_number}"
        images, labels, names = unpickle_batch(data_dir / batch_name)
        keep = np.isin(labels, CLASS_IDS)
        train_images.append(images[keep])
        train_labels.append(labels[keep])
        train_names.extend([f"{batch_name}/{name}" for name, flag in zip(names, keep) if flag])
    x_train = np.concatenate(train_images, axis=0)
    y_train = np.concatenate(train_labels, axis=0)

    test_images, test_labels, test_names = unpickle_batch(data_dir / "test_batch")
    keep = np.isin(test_labels, CLASS_IDS)
    x_test = test_images[keep]
    y_test = test_labels[keep]
    test_names = [f"test_batch/{name}" for name, flag in zip(test_names, keep) if flag]

    if x_train.shape[1] != 3072 or x_test.shape[1] != 3072:
        raise ValueError("CIFAR-10 images must have 3072 channel-first pixel values.")
    expected_train = {label: 5000 for label in CLASS_IDS}
    expected_test = {label: 1000 for label in CLASS_IDS}
    actual_train = {label: int(np.sum(y_train == label)) for label in CLASS_IDS}
    actual_test = {label: int(np.sum(y_test == label)) for label in CLASS_IDS}
    if actual_train != expected_train or actual_test != expected_test:
        raise ValueError(f"Unexpected selected class counts: train={actual_train}, test={actual_test}")
    return x_train, y_train, train_names, x_test, y_test, test_names


def as_float_pixels(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float32) / 255.0


def gaussian_diagonal_scores(x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray,
                             priors: dict[int, float] | None = None,
                             variance_floor: float = 1e-5) -> np.ndarray:
    classes = np.asarray(CLASS_IDS, dtype=int)
    score = np.empty((len(x_eval), len(classes)), dtype=np.float64)
    for column, label in enumerate(classes):
        rows = x_train[y_train == label]
        mean = rows.mean(axis=0, dtype=np.float64)
        variance = rows.var(axis=0, ddof=1, dtype=np.float64)
        variance = np.maximum(variance, variance_floor)
        prior = priors[label] if priors is not None else len(rows) / len(y_train)
        diff = x_eval.astype(np.float64) - mean
        score[:, column] = (np.log(prior)
                            - 0.5 * np.sum(np.log(2 * np.pi * variance)
                                           + diff * diff / variance, axis=1))
    return score


def fisher_diagonal_scores(x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray,
                           priors: dict[int, float] | None = None) -> np.ndarray:
    classes = np.asarray(CLASS_IDS, dtype=int)
    means = []
    pooled = np.zeros(x_train.shape[1], dtype=np.float64)
    degrees = 0
    counts = {}
    for label in classes:
        rows = x_train[y_train == label].astype(np.float64)
        mean = rows.mean(axis=0)
        means.append(mean)
        counts[label] = len(rows)
        pooled += (len(rows) - 1) * rows.var(axis=0, ddof=1)
        degrees += len(rows) - 1
    pooled /= max(degrees, 1)
    ridge = 1e-3 * float(np.mean(pooled))
    pooled = np.maximum(pooled + ridge, 1e-5)
    means = np.asarray(means)
    weights = means / pooled[None, :]
    bias = -0.5 * np.sum(means * weights, axis=1)
    score = x_eval.astype(np.float64) @ weights.T + bias[None, :]
    for column, label in enumerate(classes):
        prior = priors[label] if priors is not None else counts[label] / len(y_train)
        score[:, column] += np.log(prior)
    return score


def metric_record(y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> tuple[dict, list[dict], np.ndarray]:
    labels = np.asarray(CLASS_IDS, dtype=int)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    summary = {
        "model": model_name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "error_rate": float(1.0 - accuracy_score(y_true, y_pred)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "weighted_f1": float(np.average(f1, weights=support)),
    }
    per_class = []
    for index, label in enumerate(labels):
        per_class.append({
            "model": model_name,
            "class_id": int(label),
            "class_name": CLASS_NAMES[int(label)],
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        })
    return summary, per_class, matrix


def rbf_kernel_gpu(x: torch.Tensor, centers: torch.Tensor, gamma: float) -> torch.Tensor:
    x_norm = torch.sum(x * x, dim=1, keepdim=True)
    center_norm = torch.sum(centers * centers, dim=1).unsqueeze(0)
    squared_distance = (x_norm + center_norm - 2.0 * (x @ centers.T)).clamp_min_(0.0)
    return torch.exp(-gamma * squared_distance)


def nystroem_features_gpu(x_fit: torch.Tensor, x_eval: torch.Tensor, gamma: float,
                          n_components: int = 128, seed: int = SEED) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device=x_fit.device)
    generator.manual_seed(seed)
    indices = torch.randperm(len(x_fit), generator=generator, device=x_fit.device)[:n_components]
    components = x_fit[indices]
    basis_kernel = rbf_kernel_gpu(components, components, gamma)
    eigenvalues, eigenvectors = torch.linalg.eigh(basis_kernel.double())
    threshold = max(float(eigenvalues.max().item()) * 1e-10, 1e-9)
    keep = eigenvalues > threshold
    normalizer = (eigenvectors[:, keep] / torch.sqrt(eigenvalues[keep]).unsqueeze(0)) @ eigenvectors[:, keep].T
    normalizer = normalizer.to(dtype=x_fit.dtype)
    z_fit = rbf_kernel_gpu(x_fit, components, gamma) @ normalizer
    z_eval = rbf_kernel_gpu(x_eval, components, gamma) @ normalizer
    return z_fit.contiguous(), z_eval.contiguous()


def fit_gpu_squared_hinge_svm(x_fit: torch.Tensor, y_fit: np.ndarray, x_eval: torch.Tensor,
                              c_value: float, max_iter: int = 180) -> np.ndarray:
    """Fit a linear one-vs-rest squared-hinge SVM on the selected CUDA device."""
    n_classes = len(CLASS_IDS)
    class_to_column = {label: index for index, label in enumerate(CLASS_IDS)}
    y_columns = torch.as_tensor([class_to_column[int(label)] for label in y_fit],
                                dtype=torch.long, device=x_fit.device)
    targets = -torch.ones((len(y_fit), n_classes), dtype=x_fit.dtype, device=x_fit.device)
    targets[torch.arange(len(y_fit), device=x_fit.device), y_columns] = 1.0
    weights = torch.zeros((x_fit.shape[1], n_classes), dtype=x_fit.dtype,
                          device=x_fit.device, requires_grad=True)
    bias = torch.zeros(n_classes, dtype=x_fit.dtype, device=x_fit.device, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [weights, bias], lr=1.0, max_iter=max_iter, max_eval=max_iter * 2,
        tolerance_grad=1e-4, tolerance_change=1e-9, history_size=10,
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad(set_to_none=True)
        margins = torch.relu(1.0 - targets * (x_fit @ weights + bias))
        objective = 0.5 * (torch.sum(weights * weights) + torch.sum(bias * bias))
        objective = objective + c_value * torch.sum(margins * margins)
        objective.backward()
        return objective

    optimizer.step(closure)
    with torch.no_grad():
        scores = x_eval @ weights + bias
        predicted_columns = torch.argmax(scores, dim=1).cpu().numpy()
    return np.asarray(CLASS_IDS, dtype=np.int64)[predicted_columns]


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def rgb_to_gray(x_u8: np.ndarray) -> np.ndarray:
    channels = x_u8.reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    gray = (0.299 * channels[:, 0] + 0.587 * channels[:, 1]
            + 0.114 * channels[:, 2])
    return gray.reshape(len(gray), -1).astype(np.float32)


def draw_sample_figure(x_train_u8: np.ndarray, y_train: np.ndarray, path: Path) -> None:
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(3, 5, figsize=(8.2, 5.0))
    for row, label in enumerate(CLASS_IDS):
        candidates = np.flatnonzero(y_train == label)
        selected = rng.choice(candidates, size=5, replace=False)
        for col, index in enumerate(selected):
            image = x_train_u8[index].reshape(3, 32, 32).transpose(1, 2, 0)
            axes[row, col].imshow(image)
            axes[row, col].axis("off")
            if row == 0:
                axes[row, col].set_title(f"样本 {col + 1}", fontsize=8)
        axes[row, 0].text(-0.20, 0.5, CLASS_NAMES[label], transform=axes[row, 0].transAxes,
                          ha="right", va="center", fontsize=10)
    fig.suptitle("CIFAR-10 三类 RGB 样本", fontsize=13)
    fig.tight_layout(rect=(0.05, 0.0, 1.0, 0.93))
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def draw_confusion_figure(matrices: dict[str, np.ndarray], path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 7.0))
    labels = [CLASS_NAMES[label] for label in CLASS_IDS]
    for ax, (name, matrix) in zip(axes.flat, matrices.items()):
        image = ax.imshow(matrix, cmap="Blues")
        ax.set_title(name, fontsize=10)
        ax.set_xticks(range(3), labels, rotation=20)
        ax.set_yticks(range(3), labels)
        ax.set_xlabel("预测类别")
        ax.set_ylabel("真实类别")
        threshold = max(1, matrix.max() * 0.55)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{matrix[i, j]}", ha="center", va="center",
                        color="white" if matrix[i, j] > threshold else "black", fontsize=9)
    fig.suptitle("固定测试集混淆矩阵", fontsize=13)
    fig.subplots_adjust(top=0.90, wspace=0.42, hspace=0.45)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def draw_performance_figure(summary_rows: list[dict], per_class_rows: list[dict], path: Path) -> None:
    names = [row["model"] for row in summary_rows]
    short_names = [name.replace("Gaussian Bayes ", "Bayes ").replace("Fisher ", "Fisher ")
                   .replace("SVM ", "SVM ") for name in names]
    x = np.arange(len(names))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8))
    axes[0].bar(x - width / 2, [row["accuracy"] for row in summary_rows], width,
                label="准确率", color="#4385BE")
    axes[0].bar(x + width / 2, [row["macro_f1"] for row in summary_rows], width,
                label="宏平均 F1", color="#E28E2C")
    axes[0].set_xticks(x, short_names, rotation=20, ha="right", fontsize=8)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("指标")
    axes[0].set_title("总体测试指标")
    axes[0].legend(frameon=False)
    class_colors = {1: "#4385BE", 2: "#59A14F", 3: "#E28E2C"}
    for label in CLASS_IDS:
        values = [next(row["recall"] for row in per_class_rows
                       if row["model"] == model and row["class_id"] == label)
                  for model in names]
        axes[1].plot(x, values, marker="o", linewidth=1.8,
                     color=class_colors[label], label=CLASS_NAMES[label])
    axes[1].set_xticks(x, short_names, rotation=20, ha="right", fontsize=8)
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("召回率")
    axes[1].set_title("各类别召回率")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def draw_high_order_figure(bayes_rows: list[dict], prior_rows: list[dict], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
    bayes_names = [row["representation"] for row in bayes_rows]
    axes[0].bar(bayes_names, [row["macro_f1"] for row in bayes_rows], color=["#4385BE", "#E28E2C"])
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("宏平均 F1")
    axes[0].set_title("Bayes：RGB 与灰度特征")
    for idx, row in enumerate(bayes_rows):
        axes[0].text(idx, row["macro_f1"] + 0.02, f"{row['macro_f1']:.3f}", ha="center", fontsize=9)
    for label in CLASS_IDS:
        values = [row[f"recall_{label}"] for row in prior_rows]
        axes[1].plot([row["prior_car"] for row in prior_rows], values,
                     marker="o", linewidth=1.8, label=CLASS_NAMES[label])
    axes[1].set_xlabel("汽车类别先验")
    axes[1].set_ylabel("类别召回率")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Fisher：改变汽车先验")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def draw_svm_tuning_figure(linear_rows: list[dict], rbf_rows: list[dict], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    linear_rows = sorted(linear_rows, key=lambda row: row["C"])
    axes[0].plot([row["C"] for row in linear_rows],
                 [row["validation_macro_f1"] for row in linear_rows],
                 marker="o", color="#4385BE")
    axes[0].set_xscale("log")
    axes[0].set_ylim(0, 1)
    axes[0].set_xlabel("C")
    axes[0].set_ylabel("验证集宏平均 F1")
    axes[0].set_title("线性 SVM 参数选择")
    gammas = sorted({row["gamma"] for row in rbf_rows})
    c_values = sorted({row["C"] for row in rbf_rows})
    grid = np.asarray([[next(row["validation_macro_f1"] for row in rbf_rows
                             if row["gamma"] == gamma and row["C"] == c)
                        for c in c_values] for gamma in gammas])
    image = axes[1].imshow(grid, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    axes[1].set_xticks(range(len(c_values)), [str(c) for c in c_values])
    axes[1].set_yticks(range(len(gammas)), [f"{v:g}" for v in gammas])
    axes[1].set_xlabel("C")
    axes[1].set_ylabel("γ")
    axes[1].set_title("RBF 近似 SVM 参数选择")
    for i in range(len(gammas)):
        for j in range(len(c_values)):
            axes[1].text(j, i, f"{grid[i, j]:.3f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=axes[1], fraction=0.047, pad=0.04, label="验证集宏平均 F1")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    parser = argparse.ArgumentParser(description="CIFAR-10 汽车、鸟、猫三类分类实验")
    parser.add_argument("--data-dir", type=Path,
                        default=BASE_DIR / "数据集" / "cifar-10-batches-py",
                        help="解压后的 cifar-10-batches-py 目录")
    args = parser.parse_args()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this run. Activate the GPU environment with CUDA-enabled PyTorch.")
    device = torch.device("cuda:0")
    print(f"CUDA device: {torch.cuda.get_device_name(device)}; torch={torch.__version__}; cuda={torch.version.cuda}", flush=True)

    x_train_u8, y_train, train_names, x_test_u8, y_test, test_names = load_selected_data(args.data_dir)
    x_train = as_float_pixels(x_train_u8)
    x_test = as_float_pixels(x_test_u8)
    idx_fit, idx_val = train_test_split(
        np.arange(len(y_train)), test_size=0.20, stratify=y_train, random_state=SEED
    )
    x_fit, y_fit = x_train[idx_fit], y_train[idx_fit]
    x_val, y_val = x_train[idx_val], y_train[idx_val]
    x_fit_gpu = torch.as_tensor(x_fit, dtype=torch.float32, device=device)
    x_val_gpu = torch.as_tensor(x_val, dtype=torch.float32, device=device)

    linear_c_values = (0.01, 0.1, 1.0, 10.0)
    linear_rows = []
    for c_value in linear_c_values:
        prediction = fit_gpu_squared_hinge_svm(x_fit_gpu, y_fit, x_val_gpu, c_value)
        summary, _, _ = metric_record(y_val, prediction, "linear")
        linear_rows.append({"kernel": "linear", "C": c_value, "gamma": "",
                            "validation_accuracy": summary["accuracy"],
                            "validation_macro_f1": summary["macro_f1"],
                            "nystroem_components": 0})
        print(f"Linear SVM C={c_value:g}: validation macro-F1={summary['macro_f1']:.4f}", flush=True)
    best_linear = max(linear_rows, key=lambda row: (row["validation_macro_f1"], row["validation_accuracy"], -row["C"]))
    print("Linear SVM validation:", best_linear)

    rbf_rows = []
    gamma_values = (0.0001, 0.0005, 0.001, 0.002)
    rbf_c_values = (0.1, 1.0, 10.0)
    component_count = 128
    for gamma in gamma_values:
        z_fit, z_val = nystroem_features_gpu(x_fit_gpu, x_val_gpu, gamma,
                                             n_components=component_count, seed=SEED)
        for c_value in rbf_c_values:
            prediction = fit_gpu_squared_hinge_svm(z_fit, y_fit, z_val, c_value)
            summary, _, _ = metric_record(y_val, prediction, "rbf")
            rbf_rows.append({"kernel": "RBF-Nystroem", "C": c_value, "gamma": gamma,
                             "validation_accuracy": summary["accuracy"],
                             "validation_macro_f1": summary["macro_f1"],
                             "nystroem_components": component_count})
        print(f"RBF tuning complete for gamma={gamma:g}", flush=True)
    best_rbf = max(rbf_rows, key=lambda row: (row["validation_macro_f1"], row["validation_accuracy"], -row["C"]))
    print("RBF SVM validation:", best_rbf)

    predictions: dict[str, np.ndarray] = {}
    summaries, per_class_rows, matrices = [], [], {}

    bayes_prediction = np.asarray(CLASS_IDS)[np.argmax(gaussian_diagonal_scores(x_train, y_train, x_test), axis=1)]
    predictions["Gaussian Bayes (RGB)"] = bayes_prediction

    fisher_prediction = np.asarray(CLASS_IDS)[np.argmax(fisher_diagonal_scores(x_train, y_train, x_test), axis=1)]
    predictions["Fisher"] = fisher_prediction

    x_train_gpu = torch.as_tensor(x_train, dtype=torch.float32, device=device)
    x_test_gpu = torch.as_tensor(x_test, dtype=torch.float32, device=device)
    predictions["SVM linear"] = fit_gpu_squared_hinge_svm(
        x_train_gpu, y_train, x_test_gpu, float(best_linear["C"])
    )

    z_train, z_test = nystroem_features_gpu(x_train_gpu, x_test_gpu,
                                            gamma=float(best_rbf["gamma"]),
                                            n_components=component_count, seed=SEED)
    predictions["SVM RBF approx"] = fit_gpu_squared_hinge_svm(
        z_train, y_train, z_test, float(best_rbf["C"])
    )

    for model_name, prediction in predictions.items():
        summary, per_class, matrix = metric_record(y_test, prediction, model_name)
        summaries.append(summary)
        per_class_rows.extend(per_class)
        matrices[model_name] = matrix

    gray_train = rgb_to_gray(x_train_u8)
    gray_test = rgb_to_gray(x_test_u8)
    gray_prediction = np.asarray(CLASS_IDS)[np.argmax(gaussian_diagonal_scores(gray_train, y_train, gray_test), axis=1)]
    gray_summary, gray_per_class, _ = metric_record(y_test, gray_prediction, "Gaussian Bayes (grayscale)")
    rgb_summary, rgb_per_class, _ = metric_record(y_test, bayes_prediction, "Gaussian Bayes (RGB)")
    bayes_challenge = []
    for representation, summary, per_class in (("RGB 3072 维", rgb_summary, rgb_per_class),
                                                ("灰度 1024 维", gray_summary, gray_per_class)):
        row = {"representation": representation, "accuracy": summary["accuracy"],
               "macro_f1": summary["macro_f1"]}
        for label in CLASS_IDS:
            row[f"recall_{label}"] = next(item["recall"] for item in per_class if item["class_id"] == label)
        bayes_challenge.append(row)

    prior_rows = []
    for prior_car in (1/3, 0.5, 0.7):
        priors = {1: prior_car, 2: (1-prior_car)/2, 3: (1-prior_car)/2}
        prediction = np.asarray(CLASS_IDS)[np.argmax(fisher_diagonal_scores(x_train, y_train, x_test, priors=priors), axis=1)]
        summary, per_class, _ = metric_record(y_test, prediction, "Fisher prior")
        row = {"prior_car": prior_car, "prior_bird": priors[2], "prior_cat": priors[3],
               "accuracy": summary["accuracy"], "macro_f1": summary["macro_f1"]}
        for label in CLASS_IDS:
            row[f"recall_{label}"] = next(item["recall"] for item in per_class if item["class_id"] == label)
        prior_rows.append(row)

    confusion_rows = []
    for model_name, matrix in matrices.items():
        for i, true_label in enumerate(CLASS_IDS):
            for j, predicted_label in enumerate(CLASS_IDS):
                confusion_rows.append({"model": model_name, "true_class": CLASS_NAMES[true_label],
                                       "predicted_class": CLASS_NAMES[predicted_label],
                                       "count": int(matrix[i, j])})

    prediction_rows = []
    for index in range(len(y_test)):
        row = {"filename": test_names[index], "true_label": CLASS_NAMES[int(y_test[index])]}
        for model_name, prediction in predictions.items():
            row[model_name] = CLASS_NAMES[int(prediction[index])]
        prediction_rows.append(row)

    split_rows = []
    split_rows.extend({"split": "train", "filename": name, "class_id": int(label),
                       "class_name": CLASS_NAMES[int(label)]}
                      for name, label in zip(train_names, y_train))
    split_rows.extend({"split": "official_test", "filename": name, "class_id": int(label),
                       "class_name": CLASS_NAMES[int(label)]}
                      for name, label in zip(test_names, y_test))

    save_csv(RESULT_DIR / "模型测试集指标.csv", summaries)
    save_csv(RESULT_DIR / "各类别指标.csv", per_class_rows)
    save_csv(RESULT_DIR / "混淆矩阵.csv", confusion_rows)
    save_csv(RESULT_DIR / "SVM参数比较.csv", linear_rows + rbf_rows)
    save_csv(RESULT_DIR / "Bayes_RGB与灰度.csv", bayes_challenge)
    save_csv(RESULT_DIR / "Fisher先验敏感性.csv", prior_rows)
    save_csv(RESULT_DIR / "测试集预测.csv", prediction_rows)
    save_csv(RESULT_DIR / "数据划分清单.csv", split_rows)

    summary_json = {
        "dataset": "CIFAR-10",
        "selected_classes": {str(label): CLASS_NAMES[label] for label in CLASS_IDS},
        "train_count_per_class": {CLASS_NAMES[label]: int(np.sum(y_train == label)) for label in CLASS_IDS},
        "test_count_per_class": {CLASS_NAMES[label]: int(np.sum(y_test == label)) for label in CLASS_IDS},
        "image_shape": [32, 32, 3],
        "flattened_features": 3072,
        "seed": SEED,
        "gpu_device": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "tuning_split": {"fit": len(idx_fit), "validation": len(idx_val), "validation_fraction": 0.20},
        "linear_svm_selected": best_linear,
        "rbf_svm_selected": best_rbf,
        "models": summaries,
        "bayes_rgb_vs_grayscale": bayes_challenge,
        "fisher_prior_sensitivity": prior_rows,
        "source": "Krizhevsky, Nair and Hinton, CIFAR-10 dataset, official Python version.",
        "notes": [
            "Official test batch was used only for the final evaluation.",
            "Each CIFAR vector stores R, G and B channel planes; display reshapes to RGB HWC.",
            "Gaussian Bayes uses independent per-pixel Gaussian densities with a variance floor.",
            "Fisher uses a shared pooled diagonal covariance with trace-scaled ridge regularization.",
            "SVM fits use a one-vs-rest squared-hinge objective optimized by CUDA PyTorch LBFGS.",
            "RBF SVM uses a 128-component Nystroem map computed on CUDA to make full training tractable."
        ]
    }
    (RESULT_DIR / "实验汇总.json").write_text(json.dumps(summary_json, ensure_ascii=False, indent=2), encoding="utf-8")

    draw_sample_figure(x_train_u8, y_train, RESULT_DIR / "图1_CIFAR10样本.png")
    draw_confusion_figure(matrices, RESULT_DIR / "图2_测试集混淆矩阵.png")
    draw_performance_figure(summaries, per_class_rows, RESULT_DIR / "图3_模型性能比较.png")
    draw_high_order_figure(bayes_challenge, prior_rows, RESULT_DIR / "图4_高阶实验.png")
    draw_svm_tuning_figure(linear_rows, rbf_rows, RESULT_DIR / "图5_SVM参数选择.png")

    print("Training images:", len(y_train), "Test images:", len(y_test))
    for row in summaries:
        print(f"{row['model']:22s} acc={row['accuracy']:.4f} macro-F1={row['macro_f1']:.4f}")
    print("Results:", RESULT_DIR)


if __name__ == "__main__":
    main()
