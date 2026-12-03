"""Train three Fashion-MNIST classifiers and generate the experiment artifacts."""

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
import skimage
import torch
from skimage.feature import hog
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F
from torchvision import __version__ as torchvision_version
from torchvision.datasets import FashionMNIST
from torchvision.datasets.utils import check_integrity, extract_archive
from torchvision.models import mobilenet_v3_small, resnet18

ROOT = Path(__file__).resolve().parent
DATA_URL = "https://fashion-mnist.s3.eu-central-1.amazonaws.com/"
NAMES = ("T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal",
         "Shirt", "Sneaker", "Bag", "Ankle boot")
SEED = 42
MODEL_NAMES = {
    "fashion_cnn": "FashionCNN",
    "resnet18": "ResNet18",
    "mobilenet_v3_small": "MobileNetV3-Small",
}


class FashionCNN(nn.Module):
    """Six learned 3×3 convolutions with a spatially pooled feature vector."""

    def __init__(self):
        super().__init__()
        layers = []
        incoming = 1
        for index, outgoing in enumerate((24, 24, 40, 40, 64, 64)):
            layers.extend((
                nn.Conv2d(incoming, outgoing, 3, stride=2 if index == 0 else 1,
                          padding=1, bias=False),
                nn.BatchNorm2d(outgoing),
                nn.ReLU(inplace=True),
            ))
            if index in (1, 3):
                layers.append(nn.MaxPool2d(2))
            incoming = outgoing
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((2, 2))
        self.classifier = nn.Sequential(nn.Dropout(0.20), nn.Linear(256, 10))

    def embedding(self, images):
        return self.pool(self.features(images)).flatten(1)

    def forward(self, images):
        return self.classifier(self.embedding(images))


def build_model(architecture):
    if architecture == "fashion_cnn":
        return FashionCNN()
    if architecture == "resnet18":
        model = resnet18(weights=None, num_classes=10)
        model.conv1 = nn.Conv2d(1, 64, 3, stride=2, padding=1, bias=False)
        return model
    model = mobilenet_v3_small(weights=None, num_classes=10)
    model.features[0][0] = nn.Conv2d(1, 16, 3, stride=1, padding=1, bias=False)
    return model


def load_data(data_root):
    raw = data_root / "FashionMNIST" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for filename, md5 in FashionMNIST.resources:
        archive = raw / filename
        if not check_integrity(str(archive), md5):
            temporary = archive.with_suffix(".download")
            print(f"Downloading {filename} from Zalando", flush=True)
            with urllib.request.urlopen(DATA_URL + filename, timeout=180) as response:
                with temporary.open("wb") as handle:
                    while True:
                        chunk = response.read(1 << 20)
                        if not chunk:
                            break
                        handle.write(chunk)
            if not check_integrity(str(temporary), md5):
                raise ValueError(f"Incorrect checksum for {filename}")
            temporary.replace(archive)
        extract_archive(str(archive), str(raw))
    official_train = FashionMNIST(str(data_root), train=True)
    official_test = FashionMNIST(str(data_root), train=False)
    images = torch.cat((official_train.data, official_test.data))
    labels = torch.cat((official_train.targets, official_test.targets))
    train, test = train_test_split(np.arange(len(labels)), test_size=0.30,
                                   stratify=labels.numpy(), random_state=SEED)
    fit, validation = train_test_split(train, test_size=0.10,
                                      stratify=labels.numpy()[train], random_state=SEED)
    return images, labels, {"train": train, "test": test, "fit": fit, "validation": validation}


def augment(batch):
    # Random horizontal flip per image and a shared translation of up to two pixels.
    flipped = torch.rand((len(batch), 1, 1, 1)) < 0.5
    batch = torch.where(flipped, batch.flip(-1), batch)
    dy, dx = torch.randint(-2, 3, (2,)).tolist()
    padded = F.pad(batch, (2, 2, 2, 2), value=0)
    return padded[:, :, 2 + dy:30 + dy, 2 + dx:30 + dx]


def run_epoch(model, images, labels, indices, batch_size, normalization, optimizer=None):
    training = optimizer is not None
    model.train(training)
    order = torch.as_tensor(indices)
    if training:
        order = order[torch.randperm(len(order))]
    mean, std = normalization
    total_loss = 0.0
    predictions, targets = [], []
    with torch.set_grad_enabled(training):
        for batch_indices in order.split(batch_size):
            batch = images[batch_indices, None].float().div_(255)
            target = labels[batch_indices]
            if training:
                batch = augment(batch)
                optimizer.zero_grad(set_to_none=True)
            batch = batch.sub_(mean).div_(std).contiguous(memory_format=torch.channels_last)
            logits = model(batch)
            loss = F.cross_entropy(logits, target)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += float(loss.detach()) * len(target)
            predictions.append(logits.detach().argmax(1).numpy())
            targets.append(target.numpy())
    truth, predicted = np.concatenate(targets), np.concatenate(predictions)
    return total_loss / len(order), truth, predicted


def save_checkpoint(path, model, config, normalization, epoch, validation_f1, phase):
    temporary = path.with_suffix(".tmp")
    torch.save({
        "architecture": config["architecture"], "config": config,
        "normalization": normalization, "epoch": epoch,
        "validation_macro_f1": validation_f1, "phase": phase,
        "model_state_dict": model.state_dict(),
    }, temporary)
    temporary.replace(path)


def read_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def training_row(run, phase, epoch, lr, fit_result, validation_result, seconds):
    train_loss, train_true, train_pred = fit_result
    row = {
        "run": run, "phase": phase, "epoch": epoch, "lr": lr,
        "train_loss": train_loss, "train_accuracy": accuracy_score(train_true, train_pred),
        "validation_loss": "", "validation_accuracy": "", "validation_macro_f1": "",
        "elapsed_seconds": seconds,
    }
    if validation_result is not None:
        val_loss, val_true, val_pred = validation_result
        row.update(validation_loss=val_loss, validation_accuracy=accuracy_score(val_true, val_pred),
                   validation_macro_f1=f1_score(val_true, val_pred, average="macro"))
    return row


def append_history(path, row):
    new_file = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=row)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def fit_candidate(run, config, data, splits, normalization, args, output):
    torch.manual_seed(SEED)
    model = build_model(config["architecture"]).to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=0.0001,
                                  foreach=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=config["lr"] * 0.10)
    checkpoint = output / "checkpoints" / f"{run}_validation_best.pt"
    images, labels = data
    best = {"validation_macro_f1": -1.0}
    print(f"Starting {run} with lr={config['lr']} and {args.epochs} epochs", flush=True)
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        fit_result = run_epoch(model, images, labels, splits["fit"], args.batch_size,
                               normalization, optimizer)
        val_result = run_epoch(model, images, labels, splits["validation"], args.batch_size,
                               normalization)
        row = training_row(run, "validation", epoch, optimizer.param_groups[0]["lr"],
                           fit_result, val_result, time.perf_counter() - start)
        append_history(output / "history.csv", row)
        scheduler.step()
        print(f"{run} {epoch:02d}/{args.epochs:02d} "
              f"train={row['train_accuracy']:.4f} val={row['validation_accuracy']:.4f} "
              f"val_F1={row['validation_macro_f1']:.4f} {row['elapsed_seconds']:.1f}s",
              flush=True)
        if row["validation_macro_f1"] > best["validation_macro_f1"]:
            best = row
            save_checkpoint(checkpoint, model, config, normalization, epoch,
                            best["validation_macro_f1"], "validation")
    return {
        **config, "parameters": sum(p.numel() for p in model.parameters()),
        "validation_best": best, "validation_checkpoint": checkpoint.relative_to(output).as_posix(),
    }


def refit_and_evaluate(run, candidate, data, splits, normalization, args, output):
    state = read_checkpoint(output / candidate["validation_checkpoint"])
    config = state["config"]
    model = build_model(config["architecture"]).to(memory_format=torch.channels_last)
    model.load_state_dict(state["model_state_dict"])
    torch.manual_seed(SEED + 1)
    lr = config["lr"] * 0.10
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0001, foreach=True)
    images, labels = data
    start = time.perf_counter()
    fit_result = run_epoch(model, images, labels, splits["train"], args.batch_size,
                           normalization, optimizer)
    row = training_row(run, "full_train", state["epoch"] + 1, lr, fit_result, None,
                       time.perf_counter() - start)
    append_history(output / "history.csv", row)
    checkpoint = output / "checkpoints" / f"{config['architecture']}_final.pt"
    save_checkpoint(checkpoint, model, config, normalization, row["epoch"],
                    state["validation_macro_f1"], "full_train")
    loss, actual, predicted = run_epoch(
        model, images, labels, splits["test"], args.batch_size, normalization)
    result = {
        "run": run, "parameters": candidate["parameters"], "test_loss": loss,
        "accuracy": accuracy_score(actual, predicted),
        "classification_report": classification_report(
            actual, predicted, labels=np.arange(10), target_names=NAMES,
            output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=np.arange(10)).tolist(),
        "final_checkpoint": checkpoint.relative_to(output).as_posix(),
    }
    for average in ("macro", "weighted"):
        precision, recall, f1, _ = precision_recall_fscore_support(
            actual, predicted, average=average, zero_division=0)
        result[average] = {"precision": precision, "recall": recall, "f1": f1}
    print(f"TEST {config['architecture']} accuracy={result['accuracy']:.6f} "
          f"macro_F1={result['macro']['f1']:.6f}", flush=True)
    return result


def plot_history(output):
    with (output / "history.csv").open(encoding="utf-8", newline="") as handle:
        history = list(csv.DictReader(handle))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    panels = (
        ("train_loss", "Training cross-entropy"),
        ("validation_loss", "Validation cross-entropy"),
        ("train_accuracy", "Training accuracy"),
        ("validation_macro_f1", "Validation macro F1"),
    )
    runs = dict.fromkeys(row["run"] for row in history)
    for ax, (key, title) in zip(axes.flat, panels):
        for run in runs:
            rows = [row for row in history if row["run"] == run and row["phase"] == "validation"]
            ax.plot([int(row["epoch"]) for row in rows], [float(row[key]) for row in rows],
                    marker="o", markersize=4, label=run)
        ax.set(title=title, xlabel="Epoch")
        ax.grid(alpha=0.22)
    axes[0, 0].legend(fontsize=8)
    fig.savefig(output / "figures" / "training_curves.png", dpi=170)
    plt.close(fig)


def plot_confusion(results, output):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), layout="constrained")
    for ax, (name, result) in zip(axes, results.items()):
        counts = np.asarray(result["confusion_matrix"])
        rates = counts / counts.sum(axis=1, keepdims=True)
        image = ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
        for (i, j), rate in np.ndenumerate(rates):
            ax.text(j, i, f"{counts[i, j]}", ha="center", va="center", fontsize=6.7,
                    color="white" if rate > 0.58 else "#142b45")
        ax.set(title=MODEL_NAMES[name], xlabel="Predicted label", ylabel="True label",
               xticks=range(10), yticks=range(10), xticklabels=NAMES, yticklabels=NAMES)
        ax.tick_params(axis="x", labelrotation=56)
    fig.colorbar(image, ax=axes, label="Row proportion", shrink=0.72)
    fig.savefig(output / "figures" / "confusion_matrices.png", dpi=180)
    plt.close(fig)


def make_embeddings(data, splits, normalization, result, output):
    images, labels = data
    random = np.random.default_rng(SEED)
    test_indices = splits["test"]
    sampled = np.concatenate([
        random.choice(test_indices[labels.numpy()[test_indices] == label], 120, replace=False)
        for label in range(10)
    ])
    random.shuffle(sampled)
    sample_labels = labels[sampled].numpy()
    raw = images[sampled].numpy()
    hog_settings = {"orientations": 9, "pixels_per_cell": (4, 4), "cells_per_block": (2, 2),
                    "block_norm": "L2-Hys"}
    traditional = np.stack([hog(image, **hog_settings) for image in raw])
    model = FashionCNN().to(memory_format=torch.channels_last).eval()
    state = read_checkpoint(output / result["final_checkpoint"])
    model.load_state_dict(state["model_state_dict"])
    mean, std = normalization
    learned = []
    with torch.inference_mode():
        for batch in images[sampled, None].split(256):
            batch = batch.float().div_(255).sub_(mean).div_(std)
            learned.append(model.embedding(batch).numpy())
    learned = np.concatenate(learned)
    parameter_settings = {
        "n_components": 2, "perplexity": 30, "learning_rate": "auto", "max_iter": 1000,
        "init": "pca", "random_state": SEED, "n_jobs": 1,
    }
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2), layout="constrained")
    points = {}
    statistics = {}
    for ax, (name, representation) in zip(axes, (("HOG", traditional), ("FashionCNN", learned))):
        reduced = PCA(n_components=50, random_state=SEED).fit_transform(representation)
        embedded = TSNE(**parameter_settings).fit_transform(reduced)
        points[name] = embedded
        statistics[name] = {
            "original_dimensions": representation.shape[1],
            "feature_silhouette": float(silhouette_score(representation, sample_labels)),
            "tsne_silhouette": float(silhouette_score(embedded, sample_labels)),
        }
        for label, label_name in enumerate(NAMES):
            subset = embedded[sample_labels == label]
            ax.scatter(subset[:, 0], subset[:, 1], s=11, alpha=0.78,
                       color=plt.get_cmap("tab10")(label), linewidths=0, label=label_name)
        ax.set(title=f"{name} features ({representation.shape[1]} dimensions)", xticks=[], yticks=[],
               xlabel="t-SNE 1", ylabel="t-SNE 2")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=9)
    fig.savefig(output / "figures" / "tsne_features.png", dpi=180)
    plt.close(fig)
    table = np.column_stack((sampled, sample_labels, points["HOG"], points["FashionCNN"]))
    np.savetxt(output / "figures" / "tsne_coordinates.csv", table, delimiter=",",
               fmt=["%d", "%d", "%.8f", "%.8f", "%.8f", "%.8f"],
               header="merged_index,label,hog_x,hog_y,cnn_x,cnn_y", comments="")
    return {
        "sample_size": len(sampled), "samples_per_class": 120,
        "sample_seed": SEED, "hog": hog_settings, "pca_dimensions": 50,
        "cnn_layer": "FashionCNN.pool output, before Dropout and Linear",
        "tsne": parameter_settings, "comparison": statistics,
    }


def environment(args):
    gpu = ""
    try:
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            text=True, timeout=10).strip()
    except (OSError, subprocess.SubprocessError):
        gpu = "nvidia-smi unavailable"
    return {
        "python": platform.python_version(), "torch": torch.__version__,
        "torchvision": torchvision_version, "sklearn": sklearn.__version__,
        "scikit_image": skimage.__version__, "numpy": np.__version__,
        "matplotlib": matplotlib.__version__, "platform": platform.platform(),
        "cpu": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
        "logical_cpus": os.cpu_count(), "torch_threads": args.threads,
        "cuda_available": torch.cuda.is_available(), "torch_cuda_build": torch.version.cuda,
        "device": "cpu", "gpu_host": gpu,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 2 or args.threads < 1:
        parser.error("Require epochs >= 1, batch-size >= 2, and threads >= 1.")
    if 44100 % args.batch_size == 1 or 49000 % args.batch_size == 1:
        parser.error("Choose a batch size that avoids a singleton training batch.")
    start = time.perf_counter()
    output = args.output.resolve()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    (output / "figures").mkdir(parents=True, exist_ok=True)
    (output / "checkpoints").mkdir(parents=True, exist_ok=True)
    (output / "history.csv").unlink(missing_ok=True)
    images, labels, splits = load_data(output / "data")
    print("Data loaded:", {name: len(indices) for name, indices in splits.items()}, flush=True)
    training = images[splits["fit"]].float().div_(255)
    normalization = (float(training.mean()), float(training.std(unbiased=False)))
    del training
    np.savez_compressed(output / "split_indices.npz", **splits)
    data = (images, labels)
    configurations = {
        "FashionCNN lr=0.001": {"architecture": "fashion_cnn", "lr": 0.001},
        "FashionCNN lr=0.003": {"architecture": "fashion_cnn", "lr": 0.003},
        "ResNet18": {"architecture": "resnet18", "lr": 0.001},
        "MobileNetV3-Small": {"architecture": "mobilenet_v3_small", "lr": 0.001},
    }
    candidates = {
        run: fit_candidate(run, config, data, splits, normalization, args, output)
        for run, config in configurations.items()
    }
    selected_fashion_run = max(
        (run for run in candidates if run.startswith("FashionCNN")),
        key=lambda run: candidates[run]["validation_best"]["validation_macro_f1"])
    selected = (selected_fashion_run, "ResNet18", "MobileNetV3-Small")
    results = {
        candidates[run]["architecture"]: refit_and_evaluate(
            run, candidates[run], data, splits, normalization, args, output)
        for run in selected
    }
    plot_history(output)
    plot_confusion(results, output)
    tsne = make_embeddings(data, splits, normalization, results["fashion_cnn"], output)
    metadata = {
        "dataset": "Zalando Research Fashion-MNIST",
        "source": "https://github.com/zalandoresearch/fashion-mnist",
        "class_names": NAMES, "official_split": [60000, 10000], "split_seed": SEED,
        "split_file": "split_indices.npz",
        "split_index_sha256": {
            name: hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest()
            for name, indices in splits.items()},
        "split_counts": {
            name: np.bincount(labels.numpy()[indices], minlength=10).tolist()
            for name, indices in splits.items()},
        "normalization_mean": normalization[0], "normalization_std": normalization[1],
        "epochs": args.epochs, "full_train_finetune_epochs": 1,
        "batch_size": args.batch_size, "optimizer": "AdamW", "weight_decay": 0.0001,
        "scheduler": "CosineAnnealingLR, minimum 10% of initial learning rate",
        "augmentation": "independent random horizontal flip, shared translation up to 2 pixels",
        "selection_metric": "inner validation macro F1",
        "hyperparameter_runs": candidates, "selected_fashion_run": selected_fashion_run,
        "test": results, "tsne": tsne, "environment": environment(args),
        "command": subprocess.list2cmdline(["python", *sys.argv]),
        "elapsed_seconds": time.perf_counter() - start,
    }
    (output / "metrics.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    print(f"Completed in {metadata['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

