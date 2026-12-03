from __future__ import annotations

import argparse
import csv
import io
import os
import random
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DEFAULT_OUTPUT_DIR = BASE_DIR / "输出"


class MNISTCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.dropout = nn.Dropout(0.25)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.flatten(start_dim=1)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用 PyTorch CNN 训练 MNIST 手写数字识别")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--student-id", default="请替换成你的学号", help="签名输出中的学号")
    parser.add_argument("--student-name", default="请替换成你的姓名", help="签名输出中的姓名")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--no-signature",
        action="store_true",
        help="仅用于基准运行；默认写入输出/基准运行，不生成签名汇总",
    )
    return parser.parse_args()


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    sample_count = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        batch_count = labels.size(0)
        total_loss += loss.item() * batch_count
        sample_count += batch_count
    return total_loss / sample_count


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, torch.Tensor, torch.Tensor]:
    model.eval()
    correct = 0
    sample_count = 0
    first_images = None
    first_labels = None
    for images, labels in loader:
        if first_images is None:
            first_images = images[:1].clone()
            first_labels = labels[:1].clone()
        images = images.to(device)
        labels = labels.to(device)
        predictions = model(images).argmax(dim=1)
        correct += (predictions == labels).sum().item()
        sample_count += labels.size(0)
    accuracy = correct / sample_count
    assert first_images is not None and first_labels is not None
    return accuracy, first_images, first_labels


def use_chinese_font() -> None:
    font_path = Path(r"C:\Windows\Fonts\msyh.ttc")
    if font_path.exists():
        from matplotlib.font_manager import FontProperties

        plt.rcParams["font.family"] = FontProperties(fname=str(font_path)).get_name()
    plt.rcParams["axes.unicode_minus"] = False


def save_loss_curve(losses: list[float], output_dir: Path) -> None:
    use_chinese_font()
    fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    epochs = list(range(1, len(losses) + 1))
    ax.plot(epochs, losses, marker="o", linewidth=2.5, color="#2367a8")
    ax.set_title("MNIST 各 Epoch 训练 Loss", fontsize=16)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("平均交叉熵 Loss")
    ax.set_xticks(epochs)
    ax.grid(True, alpha=0.3)
    for epoch, loss in zip(epochs, losses):
        ax.annotate(f"{loss:.4f}", (epoch, loss), xytext=(0, 9), textcoords="offset points", ha="center")
    fig.savefig(output_dir / "各Epoch_loss.png", dpi=180)
    plt.close(fig)


def save_feature_maps(
    model: MNISTCNN,
    image: torch.Tensor,
    label: int,
    raw_image: torch.Tensor,
    output_dir: Path,
    device: torch.device,
) -> None:
    model.eval()
    with torch.inference_mode():
        activations = F.relu(model.conv1(image.to(device))).squeeze(0).cpu()
        prediction = model(image.to(device)).argmax(dim=1).item()

    use_chinese_font()
    fig, axes = plt.subplots(3, 6, figsize=(14, 7), constrained_layout=True)
    axes = axes.flatten()
    axes[0].imshow(raw_image.squeeze().cpu().numpy(), cmap="gray", vmin=0, vmax=255)
    axes[0].set_title(f"输入图像\n真实标签: {label}")
    axes[0].axis("off")
    for index in range(16):
        ax = axes[index + 1]
        ax.imshow(activations[index].numpy(), cmap="viridis")
        ax.set_title(f"Conv1 通道 {index + 1}")
        ax.axis("off")
    axes[17].text(
        0.5,
        0.5,
        f"预测类别\n{prediction}",
        ha="center",
        va="center",
        fontsize=18,
        color="#204060",
    )
    axes[17].axis("off")
    fig.suptitle("第一层卷积（Conv1）ReLU 特征图", fontsize=18)
    fig.savefig(output_dir / "卷积特征图.png", dpi=180)
    plt.close(fig)


def save_summary(
    losses: list[float],
    accuracy: float,
    signature_output: str,
    output_dir: Path,
) -> None:
    use_chinese_font()
    fig = plt.figure(figsize=(15, 9), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.15, 1])
    loss_ax = fig.add_subplot(grid[0, :])
    epochs = list(range(1, len(losses) + 1))
    loss_ax.plot(epochs, losses, marker="o", linewidth=2.8, color="#2367a8")
    loss_ax.set_title("MNIST 各 Epoch 训练 Loss", fontsize=17, pad=12)
    loss_ax.set_xlabel("Epoch")
    loss_ax.set_ylabel("平均交叉熵 Loss")
    loss_ax.set_xticks(epochs)
    loss_ax.grid(True, alpha=0.3)
    for epoch, loss in zip(epochs, losses):
        loss_ax.annotate(f"{loss:.4f}", (epoch, loss), xytext=(0, 9), textcoords="offset points", ha="center")

    detail_ax = fig.add_subplot(grid[1, 0])
    detail_ax.axis("off")
    loss_rows = "\n".join(f"Epoch {i}: {loss:.4f}" for i, loss in enumerate(losses, start=1))
    detail_text = (
        "训练结果\n\n"
        f"训练轮数：{len(losses)}\n"
        f"测试准确率：{accuracy:.4f} ({accuracy * 100:.2f}%)\n\n"
        "各轮 Loss：\n"
        f"{loss_rows}"
    )
    detail_ax.text(
        0.06,
        0.92,
        detail_text,
        va="top",
        fontsize=15,
        linespacing=1.5,
        bbox={"boxstyle": "round,pad=0.8", "facecolor": "#f3f7fb", "edgecolor": "#b7c8d8"},
    )

    signature_ax = fig.add_subplot(grid[1, 1])
    signature_ax.axis("off")
    signature_ax.text(
        0.04,
        0.92,
        signature_output.rstrip(),
        va="top",
        fontsize=13,
        linespacing=1.65,
        bbox={"boxstyle": "round,pad=0.8", "facecolor": "#f8f8f8", "edgecolor": "#888888"},
    )
    fig.suptitle("MNIST 手写数字识别训练结果", fontsize=20)
    fig.savefig(output_dir / "训练准确率与签名.png", dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.epochs < 1:
        raise ValueError("--epochs 必须大于 0")
    if args.output_dir is None:
        args.output_dir = DEFAULT_OUTPUT_DIR / "基准运行" if args.no_signature else DEFAULT_OUTPUT_DIR
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_seed()
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")
    print(f"torch版本: {torch.__version__}")

    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )
    train_data = datasets.MNIST(root=str(DATA_DIR), train=True, download=True, transform=transform)
    test_data = datasets.MNIST(root=str(DATA_DIR), train=False, download=True, transform=transform)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_data, batch_size=512, shuffle=False, num_workers=0)

    model = MNISTCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    losses: list[float] = []
    for epoch in range(1, args.epochs + 1):
        start_time = time.perf_counter()
        loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        losses.append(loss)
        elapsed = time.perf_counter() - start_time
        print(f"Epoch {epoch}/{args.epochs} - loss: {loss:.4f} - 用时: {elapsed:.1f}s", flush=True)

    acc, sample_image, sample_label = evaluate(model, test_loader, device)
    print(f"测试准确率: {acc:.4f}")
    torch.save(model.state_dict(), args.output_dir / "mnist_cnn.pth")
    with (args.output_dir / "loss_history.csv").open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["epoch", "train_loss"])
        writer.writerows((i, loss) for i, loss in enumerate(losses, start=1))
    save_loss_curve(losses, args.output_dir)

    raw_image = test_data.data[0]
    save_feature_maps(model, sample_image, int(sample_label.item()), raw_image, args.output_dir, device)

    if not args.no_signature:
        signature_buffer = io.StringIO()
        with redirect_stdout(signature_buffer):
            # 作业要求的签名代码：同一份输出同时写入汇总图和终端。
            print("=" * 40)
            print("学号:", args.student_id)
            print("姓名:", args.student_name)
            print("时间:", __import__("time").strftime("%Y-%m-%d %H:%M:%S"))
            print("torch版本:", __import__("torch").__version__)
            print("测试准确率:", f"{acc:.4f}")
            print("=" * 40)
        signature_output = signature_buffer.getvalue()
        save_summary(losses, acc, signature_output, args.output_dir)
        (args.output_dir / "签名代码输出.txt").write_text(signature_output, encoding="utf-8")
        sys.stdout.write(signature_output)
        sys.stdout.flush()
    else:
        # 同目录重复做基准运行时，避免误留上一轮的签名产物。
        for stale_name in ("训练准确率与签名.png", "签名代码输出.txt"):
            stale_file = args.output_dir / stale_name
            if stale_file.exists():
                stale_file.unlink()


if __name__ == "__main__":
    main()

