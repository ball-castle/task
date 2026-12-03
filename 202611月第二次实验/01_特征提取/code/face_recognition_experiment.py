"""Compare raw pixels, eigenfaces and Fisherfaces on shared stratified splits."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
import io
import json
from pathlib import Path, PurePosixPath
import platform
import re
import sys
import tarfile
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.linalg import svd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits

from download_data import (
    DEFAULT_CACHE, ORL_URL, YALE_ARCHIVES, YALE_FTP, YALE_P00_URL, file_digest
)

ORL_OFFICIAL = "https://www.cl.cam.ac.uk/research/dtg/attarchive/facedatabase.html"
YALE_OFFICIAL = "https://www.cs.yale.edu/cvc/projects/yalefacesB/yalefacesB.html"


@dataclass
class Dataset:
    key: str
    title: str
    files: list
    labels: np.ndarray
    groups: np.ndarray
    pixels: np.ndarray
    size: int
    source_sizes: list
    source: dict


def load_images(records, key, title, size, expected, source):
    """Records yield a sample identifier, subject, acquisition group and image bytes."""
    files, labels, groups, rows = [], [], [], []
    native_sizes = set()
    for name, subject, group, contents in records:
        with Image.open(io.BytesIO(contents)) as image:
            native_sizes.add(image.size)
            resized = image.convert("L").resize((size, size), Image.Resampling.LANCZOS)
            rows.append(np.asarray(resized, dtype=np.float32).ravel() / 255)
        files.append(name)
        labels.append(subject)
        groups.append(group)
    if Counter(labels) != expected or len(set(files)) != len(files):
        raise ValueError(f"{title}: invalid sample names/counts: {dict(Counter(labels))}")
    order = np.argsort(files)
    return Dataset(key, title, list(np.array(files)[order]), np.array(labels)[order],
                   np.array(groups)[order], np.stack(rows)[order], size,
                   sorted(native_sizes), source)


def orl_records(archive):
    with zipfile.ZipFile(archive) as source:
        for entry in source.infolist():
            path = PurePosixPath(entry.filename)
            subject = re.fullmatch(r"s([1-9]\d?)", path.parent.name)
            image = re.fullmatch(r"([1-9]|10)\.pgm", path.name)
            if subject and image:
                label = f"s{int(subject[1]):02d}"
                yield f"{path.parent.name}/{path.name}", label, "all", source.read(entry)


def frontal_records(archive):
    with zipfile.ZipFile(archive) as source:
        for entry in source.infolist():
            path = PurePosixPath(entry.filename)
            subject = re.fullmatch(r"person(\d{2})_\d+\.png", path.name)
            if subject and re.fullmatch(r"subset[0-4]", path.parent.name):
                name = f"{path.parent.name}/{path.name}"
                yield name, f"person{subject[1]}", path.parent.name, source.read(entry)


def full_yale_records(directory):
    for archive_name in YALE_ARCHIVES:
        prefix = archive_name.removesuffix(".tar.gz")
        pattern = re.compile(
            rf"{prefix}(A[+-]\d{{3}}E[+-]\d{{2}}|[_-]?ambient)\.pgm", re.IGNORECASE
        )
        lighting = Counter()
        with tarfile.open(directory / archive_name, "r:gz") as archive:
            for entry in archive:
                if not entry.isfile():
                    continue
                name = PurePosixPath(entry.name).name
                match = pattern.fullmatch(name)
                if match:
                    group = "ambient" if "ambient" in match[1].lower() else "strobe"
                    lighting[group] += 1
                    with archive.extractfile(entry) as stream:
                        yield name, prefix[:7], f"{prefix[-3:]} {group}", stream.read()
        if lighting != {"strobe": 64, "ambient": 1}:
            raise ValueError(f"{archive_name}: expected 64 strobe and 1 ambient, saw {lighting}")


def datasets(cache, size, yale, yale_base_url):
    orl_path = cache / "orl.zip"
    yield load_images(
        orl_records(orl_path), "orl", "ORL / AT&T", size,
        {f"s{i:02d}": 10 for i in range(1, 41)},
        {"official": ORL_OFFICIAL, "download_url": ORL_URL,
         "sha256": file_digest(orl_path), "coverage": "full", "pose_count": None},
    )
    if yale == "skip":
        return
    yale_full = cache / "yale_b_full"
    have_all = all((yale_full / name).is_file() for name in YALE_ARCHIVES)
    if yale == "full" or (yale == "auto" and have_all):
        if not have_all:
            raise FileNotFoundError("Full Yale B requires all 90 archives. Run download_data.py.")
        yield load_images(
            full_yale_records(yale_full), "yale_b_full", "Yale B (full)", size,
            {f"yaleB{i:02d}": 585 for i in range(1, 11)},
            {"official": YALE_OFFICIAL, "download_url": yale_base_url,
             "archive_sha256": {name: file_digest(yale_full / name) for name in YALE_ARCHIVES},
             "coverage": "full", "pose_count": 9, "ambient_count": 90},
        )
    else:
        yale_p00 = cache / "yale_b_p00.zip"
        yield load_images(
            frontal_records(yale_p00), "yale_b_p00", "Yale B (P00 subset)", size,
            {f"person{i:02d}": 64 for i in range(1, 11)},
            {"official": YALE_OFFICIAL, "download_url": YALE_P00_URL,
             "sha256": file_digest(yale_p00), "coverage": "frontal_only",
             "pose_count": 1, "ambient_count": 0},
        )


def eigenfaces(x_train, x_test, threshold):
    """SVD of centered training rows gives the covariance eigenvectors and spectrum."""
    mean = x_train.mean(axis=0, dtype=np.float64)
    _, singular_values, basis = svd(x_train - mean, full_matrices=False)
    variances = singular_values ** 2 / (len(x_train) - 1)
    cumulative = np.cumsum(variances) / variances.sum()
    dimension = int(np.searchsorted(cumulative, threshold)) + 1
    return (mean, basis, variances, cumulative, dimension,
            (x_train - mean) @ basis.T, (x_test - mean) @ basis.T)


def classify(train, test, y_train, k):
    model = KNeighborsClassifier(n_neighbors=k, weights="distance",
                                 metric="euclidean", algorithm="brute")
    model.fit(train, y_train)
    prediction = model.predict(test)
    distances, neighbors = model.kneighbors(test)
    return prediction, distances, neighbors


def representative_errors(data, y_test, y_train, test_ids, train_ids, predictions,
                          distances, neighbors, train_features, test_features):
    bad = np.flatnonzero(y_test != predictions)
    ranked_pairs = Counter(zip(y_test[bad], predictions[bad])).most_common()
    chosen = []
    for (true_label, predicted_label), _ in ranked_pairs[:3]:
        candidates = bad[(y_test[bad] == true_label) & (predictions[bad] == predicted_label)]
        chosen.append(candidates[np.argmin(distances[candidates, 0])])
    chosen += [index for index in bad if index not in chosen][:3 - len(chosen)]
    cases = []
    for index in chosen:
        predicted_label = predictions[index]
        winner = np.flatnonzero(y_train[neighbors[index]] == predicted_label)[0]
        nearest_predicted = train_ids[neighbors[index, winner]]
        known = np.flatnonzero(y_train == y_test[index])
        true_distances = np.linalg.norm(train_features[known] - test_features[index], axis=1)
        nearest_true = train_ids[known[np.argmin(true_distances)]]
        cases.append({
            "sample": data.files[test_ids[index]],
            "group": str(data.groups[test_ids[index]]),
            "true": str(y_test[index]), "predicted": str(predicted_label),
            "predicted_neighbor": data.files[nearest_predicted],
            "true_neighbor": data.files[nearest_true],
            "distance_to_predicted_neighbor": float(distances[index, winner]),
            "distance_to_true_neighbor": float(true_distances.min()),
            "vote_neighbors": [
                {"sample": data.files[train_ids[neighbor]], "label": str(y_train[neighbor]),
                 "distance": float(distance)}
                for neighbor, distance in zip(neighbors[index], distances[index])
            ],
        })
    return cases


def score_predictions(data, labels, train_ids, test_ids, features, k):
    train, test = features
    y_train, y_test = data.labels[train_ids], data.labels[test_ids]
    pred, distances, neighbors = classify(train, test, y_train, k)
    matrix = confusion_matrix(y_test, pred, labels=labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, pred, labels=labels, zero_division=0
    )
    per_class = {
        label: {"train": int((y_train == label).sum()), "test": int(support[i]),
                "correct": int(matrix[i, i]), "precision": float(precision[i]),
                "recall": float(recall[i]), "f1": float(f1[i])}
        for i, label in enumerate(labels)
    }
    per_group = {}
    for group in np.unique(data.groups[test_ids]):
        selected = data.groups[test_ids] == group
        correct = int((y_test[selected] == pred[selected]).sum())
        per_group[group] = {"test": int(selected.sum()), "correct": correct,
                            "accuracy": float(correct / selected.sum())}
    return {
        "dimensions": int(train.shape[1]),
        "correct": int(matrix.trace()),
        "accuracy": float((pred == y_test).mean()),
        "macro_f1": float(f1.mean()),
        "per_class": per_class, "per_group": per_group,
        "confusion_matrix": matrix.tolist(),
        "errors": representative_errors(data, y_test, y_train, test_ids, train_ids,
                                        pred, distances, neighbors, train, test),
        "test_predictions": pred.tolist(),
    }


def save_figure(fig, path):
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_bases(data, mean, basis, variances, cumulative, retained, fisher_basis, output):
    fig, axes = plt.subplots(2, 4, figsize=(9.8, 5.1), layout="constrained")
    fig.suptitle(f"{data.title}  |  Training mean and leading eigenfaces",
                 fontsize=15, fontweight="bold")
    axes = axes.ravel()
    axes[0].imshow(mean.reshape(data.size, data.size), cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Training mean")
    for n, ax in enumerate(axes[1:]):
        face = basis[n].reshape(data.size, data.size)
        limit = np.max(np.abs(face))
        ax.imshow(face, cmap="gray", vmin=-limit, vmax=limit)
        ax.set_title(f"PC {n + 1}  ·  {variances[n] / variances.sum():.1%}")
    for ax in axes:
        ax.set_axis_off()
    save_figure(fig, output / f"{data.key}_eigenfaces.png")

    fig, ax = plt.subplots(figsize=(8.0, 4.4), layout="constrained")
    ax.plot(np.arange(1, len(cumulative) + 1), cumulative, color="#156b87", lw=2)
    ax.axvline(retained, color="#b75731", lw=1.5, ls="--",
               label=f"{retained} PCs retained ({cumulative[retained - 1]:.2%})")
    ax.legend(loc="lower right", frameon=False)
    ax.set(xlabel="Number of retained components", ylabel="Cumulative explained variance",
           title=f"{data.title}  |  PCA variance on the training split", ylim=(0, 1.025))
    ax.grid(alpha=0.22)
    save_figure(fig, output / f"{data.key}_variance.png")

    fig, axes = plt.subplots(1, 4, figsize=(9.6, 3.0), layout="constrained")
    fig.suptitle(f"{data.title}  |  Fisher directions in pixel coordinates",
                 fontsize=15, fontweight="bold")
    for i, ax in enumerate(axes):
        direction = fisher_basis[:, i].reshape(data.size, data.size)
        limit = np.max(np.abs(direction))
        ax.imshow(direction, cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.set_title(f"LD {i + 1}")
        ax.set_axis_off()
    save_figure(fig, output / f"{data.key}_fisherfaces.png")


def plot_projections(data, labels, y_test, scores, output):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.8), layout="constrained")
    fig.suptitle(f"{data.title}  |  First two feature coordinates on the test split",
                 fontsize=15, fontweight="bold")
    shown = labels if len(labels) <= 10 else labels[:8]
    for ax, (method, features, abbreviation) in zip(axes, scores):
        for i, label in enumerate(shown):
            subset = features[y_test == label, :2]
            ax.scatter(*subset.T, s=16, alpha=0.68, color=plt.cm.tab10(i), label=label,
                       linewidths=0)
        ax.set(xlabel=f"{abbreviation} 1", ylabel=f"{abbreviation} 2", title=method)
        ax.grid(alpha=0.18)
    axes[-1].legend(loc="best", fontsize=7, title="Identity", ncol=2, framealpha=0.9)
    if len(shown) < len(labels):
        fig.supxlabel(f"First {len(shown)} identities displayed", fontsize=8)
    save_figure(fig, output / f"{data.key}_projections.png")


def plot_confusions(data, labels, methods, output):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.7), layout="constrained")
    fig.suptitle(f"{data.title}  |  Test-set confusion matrices",
                 fontsize=16, fontweight="bold")
    vmax = max(stats["confusion_matrix"][i][i]
               for stats in methods.values() for i in range(len(labels)))
    tick_labels = [label[-2:] for label in labels]
    if len(labels) > 10:
        # Sparse ticks and color-only cells keep large matrices legible at report size.
        ticks = np.unique(np.concatenate(([0], np.arange(4, len(labels), 5), [len(labels) - 1])))
    else:
        ticks = np.arange(len(labels))
    shown_tick_labels = [tick_labels[index] for index in ticks]
    for i, (ax, (method, stats)) in enumerate(zip(axes, methods.items())):
        matrix = np.array(stats["confusion_matrix"])
        heat = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax, interpolation="nearest")
        if len(labels) <= 10:
            for row, col in zip(*np.nonzero(matrix)):
                count = matrix[row, col]
                ax.text(col, row, str(count), ha="center", va="center",
                        color="white" if count > vmax / 2 else "#19304d", fontsize=8)
        ax.set(xticks=ticks, yticks=ticks, xticklabels=shown_tick_labels, yticklabels=shown_tick_labels,
               title=f"{method}  ·  {stats['accuracy']:.1%}", xlabel="Predicted identity")
        ax.tick_params(axis="x", labelrotation=90, length=0, labelsize=8 if len(labels) > 10 else 6.5)
        ax.tick_params(axis="y", length=0, labelsize=8 if len(labels) > 10 else 6.5)
        if i == 0:
            ax.set_ylabel("True identity")
    fig.colorbar(heat, ax=axes, label="Test samples", shrink=0.76)
    save_figure(fig, output / f"{data.key}_confusions.png")


def plot_errors(data, methods, output):
    file_rows = {name: index for index, name in enumerate(data.files)}
    rows = [(method, stats["errors"][0]) for method, stats in methods.items() if stats["errors"]]
    if not rows:
        return
    fig, axes = plt.subplots(len(rows), 3, figsize=(9.3, 2.42 * len(rows)),
                             layout="constrained", squeeze=False)
    fig.suptitle(f"{data.title}  |  One misclassification per method",
                 fontsize=15, fontweight="bold")
    for row, (method, case) in zip(axes, rows):
        for ax, field, title in zip(
            row, ("sample", "true_neighbor", "predicted_neighbor"),
            (f"{method} test · {case['true']} → {case['predicted']}",
             f"Closest true class · d={case['distance_to_true_neighbor']:.2f}",
             f"Closest predicted class · d={case['distance_to_predicted_neighbor']:.2f}")
        ):
            image = data.pixels[file_rows[case[field]]].reshape(data.size, data.size)
            ax.imshow(image, cmap="gray", vmin=0, vmax=1)
            ax.set_title(title, fontsize=9)
            ax.set_xlabel(case[field], fontsize=8)
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
    save_figure(fig, output / f"{data.key}_errors.png")


def run_dataset(data, args, output):
    labels = np.unique(data.labels).tolist()
    indices = np.arange(len(data.files))
    train_ids, test_ids = train_test_split(
        indices, train_size=round(0.70 * len(indices)), random_state=args.seed,
        stratify=data.labels
    )
    print(f"{data.title}: {len(indices)} images, {len(train_ids)} train / {len(test_ids)} test",
          flush=True)
    x_train, x_test = data.pixels[train_ids], data.pixels[test_ids]
    mean, basis, variances, cumulative, dims, pca_train, pca_test = eigenfaces(
        x_train, x_test, args.pca_variance
    )
    # PCA caps LDA's input rank to stabilize within-class scatter for small training sets.
    rank = int((variances > variances[0] * 1e-12).sum())
    lda_input = min(args.lda_pca_cap, len(train_ids) - len(labels), rank)
    lda = LinearDiscriminantAnalysis(solver="svd", n_components=len(labels) - 1)
    lda_train = lda.fit_transform(pca_train[:, :lda_input], data.labels[train_ids])
    lda_test = lda.transform(pca_test[:, :lda_input])
    features = {
        "Raw pixels": (x_train, x_test),
        "PCA": (pca_train[:, :dims], pca_test[:, :dims]),
        "PCA + LDA": (lda_train, lda_test),
    }
    methods = {
        method: score_predictions(data, labels, train_ids, test_ids, vectors, args.neighbors)
        for method, vectors in features.items()
    }
    for method, stats in methods.items():
        print(f"  {method:12} {stats['dimensions']:4}D  "
              f"accuracy={stats['accuracy']:.6f}  macro-F1={stats['macro_f1']:.6f}", flush=True)

    fisher_basis = basis[:lda_input].T @ lda.scalings_[:, :lda_train.shape[1]]
    plot_bases(data, mean, basis, variances, cumulative, dims, fisher_basis, output)
    plot_projections(
        data, labels, data.labels[test_ids],
        [("PCA", pca_test, "PC"), ("PCA + LDA", lda_test, "LD")], output
    )
    plot_confusions(data, labels, methods, output)
    plot_errors(data, methods, output)

    return {
        "display_name": data.title, "source": data.source, "native_size_wh": data.source_sizes,
        "sample_count": len(indices), "train_count": len(train_ids), "test_count": len(test_ids),
        "class_labels": labels, "group_counts": dict(Counter(data.groups)),
        "pca_components": dims, "pca_retained_variance": float(cumulative[dims - 1]),
        "lda_input_pca_components": lda_input, "methods": methods,
        "split": {
            "train": [data.files[i] for i in train_ids],
            "test": [data.files[i] for i in test_ids],
            "test_true_labels": data.labels[test_ids].tolist(),
            "test_groups": data.groups[test_ids].tolist(),
        },
    }


def write_csv(path, data):
    columns = ["dataset", "method", "level", "label", "dimensions", "train", "test",
               "correct", "accuracy", "macro_f1", "precision", "recall", "f1"]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for dataset, result in data.items():
            for method, stats in result["methods"].items():
                base = {"dataset": dataset, "method": method, "dimensions": stats["dimensions"]}
                writer.writerow(dict(
                    base, level="overall", train=result["train_count"], test=result["test_count"],
                    correct=stats["correct"], accuracy=stats["accuracy"], macro_f1=stats["macro_f1"]
                ))
                for label, scores in stats["per_class"].items():
                    writer.writerow(dict(base, level="class", label=label, **scores))
                for group, scores in stats["per_group"].items():
                    writer.writerow(dict(base, level="group", label=group, **scores))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--yale", choices=["auto", "full", "frontal", "skip"], default="auto")
    parser.add_argument("--yale-full-base-url", default=YALE_FTP,
                        help="record the actual source URL if a mirror was used")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=48)
    parser.add_argument("--pca-variance", type=float, default=0.95)
    parser.add_argument("--lda-pca-cap", type=int, default=100)
    parser.add_argument("--neighbors", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.size < 48 or not 0 < args.pca_variance < 1 or not 40 <= args.lda_pca_cap:
        parser.error("Require --size >= 48, 0 < --pca-variance < 1 and --lda-pca-cap >= 40.")
    if not 1 <= args.neighbors <= 280 or args.threads < 1:
        parser.error("Require 1–280 neighbors and at least one thread.")

    figures = args.output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    configuration = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "command_argv": ["python", *sys.argv],
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {name: version(name) for name in
                     ("numpy", "scipy", "scikit-learn", "matplotlib", "Pillow", "threadpoolctl")},
        "seed": args.seed, "image_size": [args.size, args.size],
        "preprocessing": "L grayscale, Lanczos resize, /255, entire supplied frame",
        "split": "Identity-stratified 70/30; lexically sorted IDs; train size rounded globally",
        "knn": {"neighbors": args.neighbors, "weights": "distance", "metric": "euclidean"},
        "pca_variance_threshold": args.pca_variance, "lda_pca_cap": args.lda_pca_cap,
        "threads": args.threads, "yale_selection": args.yale,
    }
    with threadpool_limits(limits=args.threads):
        results = {
            data.key: run_dataset(data, args, figures)
            for data in datasets(args.cache_dir, args.size, args.yale, args.yale_full_base_url)
        }
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as stream:
        json.dump({"configuration": configuration, "datasets": results},
                  stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    write_csv(args.output_dir / "results.csv", results)


if __name__ == "__main__":
    main()

