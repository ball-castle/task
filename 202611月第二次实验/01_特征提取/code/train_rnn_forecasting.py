from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "ETTh1.csv"
FIGURES = ROOT / "figures"
CHECKPOINTS = ROOT / "checkpoints"
SEED = 42
NUMERIC_COLUMNS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
TARGET_COLUMN = "OT"
TARGET_INDEX = NUMERIC_COLUMNS.index(TARGET_COLUMN)
MODELS = [("SimpleRNN", "rnn"), ("LSTM", "lstm"), ("GRU", "gru")]
RECORD_URL = "https://zenodo.org/records/21193753"
EXPECTED_MD5 = "c794c167bea93073db833e28e90411be"
LOOKBACK = 96
HORIZON = 24


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Expected assignment-linked data file at {DATA_PATH}")
    md5 = hashlib.md5(DATA_PATH.read_bytes()).hexdigest()
    if md5.lower() != EXPECTED_MD5:
        raise ValueError(f"ETTh1.csv MD5 mismatch: expected {EXPECTED_MD5}, got {md5}")
    frame = pd.read_csv(DATA_PATH, encoding="gbk")
    required = {"date", *NUMERIC_COLUMNS, "text"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required CSV columns: {sorted(missing)}")
    frame["date"] = pd.to_datetime(frame["date"], format="%Y/%m/%d %H:%M", errors="raise")
    frame = frame.sort_values("date", kind="stable").reset_index(drop=True)
    if len(frame) != 17420:
        raise ValueError(f"Expected 17,420 rows, got {len(frame)}")
    if frame[NUMERIC_COLUMNS].isna().any().any():
        raise ValueError("Numeric series contain missing values; refusing implicit imputation")
    elapsed = frame["date"].diff().dropna()
    if not (elapsed == pd.Timedelta(hours=1)).all():
        raise ValueError("ETTh1 dates are not a continuous hourly series")
    values = frame[NUMERIC_COLUMNS].to_numpy(dtype=np.float64)
    dates = frame["date"].to_numpy()
    return frame, dates, values, md5


def calendar_features(dates: np.ndarray) -> tuple[np.ndarray, list[str]]:
    dt = pd.DatetimeIndex(dates)
    hour = dt.hour.to_numpy(dtype=np.float64) + dt.minute.to_numpy(dtype=np.float64) / 60.0
    dow = dt.dayofweek.to_numpy(dtype=np.float64)
    doy = dt.dayofyear.to_numpy(dtype=np.float64) - 1.0 + hour / 24.0
    cycles = [
        (hour, 24.0, "hour"),
        (dow, 7.0, "weekday"),
        (doy, 365.2425, "year_day"),
    ]
    columns, names = [], []
    for values, period, label in cycles:
        angle = 2.0 * np.pi * values / period
        columns.extend([np.sin(angle), np.cos(angle)])
        names.extend([f"{label}_sin", f"{label}_cos"])
    return np.column_stack(columns).astype(np.float32), names


def scaler_and_features(values: np.ndarray, dates: np.ndarray, fit_end: int):
    # All scale parameters are fitted on rows strictly before fit_end.
    means = values[:fit_end].mean(axis=0, dtype=np.float64)
    stds = values[:fit_end].std(axis=0, dtype=np.float64)
    stds = np.where(stds < 1e-8, 1.0, stds)
    scaled = ((values - means) / stds).astype(np.float32)
    calendar, calendar_names = calendar_features(dates)
    features = np.concatenate((scaled, calendar), axis=1).astype(np.float32)
    return features, scaled[:, TARGET_INDEX].copy(), means, stds, calendar_names


def window_views(features: np.ndarray, target: np.ndarray):
    x = torch.from_numpy(features)
    y = torch.from_numpy(target)
    x_windows = x.unfold(0, LOOKBACK, 1).permute(0, 2, 1).contiguous()
    y_windows = y.unfold(0, HORIZON, 1).contiguous()
    return x_windows, y_windows


def window_starts(start_target: int, end_target_exclusive: int) -> np.ndarray:
    # Forecast targets are [origin + 96, origin + 120); full horizon must fit
    # within the stated target interval. The input history may precede it.
    first_origin = max(0, start_target - LOOKBACK)
    last_origin = end_target_exclusive - LOOKBACK - HORIZON
    if last_origin < first_origin:
        raise ValueError("Time segment is too short for the selected input and output windows")
    return np.arange(first_origin, last_origin + 1, dtype=np.int64)


class ForecastRNN(nn.Module):
    def __init__(self, cell: str, input_size: int, hidden_size: int, layers: int = 3,
                 dropout: float = 0.10):
        super().__init__()
        common = dict(input_size=input_size, hidden_size=hidden_size, num_layers=layers,
                      batch_first=True, dropout=dropout if layers > 1 else 0.0)
        if cell == "rnn":
            self.recurrent = nn.RNN(**common, nonlinearity="tanh")
        elif cell == "lstm":
            self.recurrent = nn.LSTM(**common)
        elif cell == "gru":
            self.recurrent = nn.GRU(**common)
        else:
            raise ValueError(f"Unknown recurrent cell: {cell}")
        self.cell = cell
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, HORIZON),
        )

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        _, state = self.recurrent(sequence)
        if self.cell == "lstm":
            last_state = state[0][-1]
        else:
            last_state = state[-1]
        residual = self.head(last_state)
        # Residual forecasts are anchored to the last observed OT value.
        last_ot = sequence[:, -1, TARGET_INDEX].unsqueeze(1)
        return last_ot + residual


def make_model(cell: str, input_size: int, hidden_size: int) -> ForecastRNN:
    return ForecastRNN(cell, input_size, hidden_size, layers=3, dropout=0.10)


def batch_indices(length: int, batch_size: int, shuffle: bool) -> torch.Tensor:
    order = torch.randperm(length) if shuffle else torch.arange(length)
    return order


def train_epoch(model, x_windows, y_windows, origins, optimizer, batch_size, target_offset,
                target_scale):
    model.train()
    order = batch_indices(len(origins), batch_size, True)
    total_loss = 0.0
    total_count = 0
    for pos in range(0, len(origins), batch_size):
        batch_origins = torch.as_tensor(origins[order[pos:pos + batch_size].numpy()])
        xb = x_windows.index_select(0, batch_origins)
        yb = y_windows.index_select(0, batch_origins + LOOKBACK)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(xb)
        loss = nn.functional.mse_loss(prediction, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        count = len(batch_origins)
        total_loss += float(loss.detach()) * count
        total_count += count
    return total_loss / max(total_count, 1)


@torch.inference_mode()
def predict_scaled(model, x_windows, y_windows, origins, batch_size):
    model.eval()
    predictions, targets = [], []
    for pos in range(0, len(origins), batch_size):
        batch_origins = torch.as_tensor(origins[pos:pos + batch_size])
        xb = x_windows.index_select(0, batch_origins)
        yb = y_windows.index_select(0, batch_origins + LOOKBACK)
        predictions.append(model(xb).cpu().numpy())
        targets.append(yb.cpu().numpy())
    return np.concatenate(predictions), np.concatenate(targets)


def original_metrics(pred_scaled: np.ndarray, actual_scaled: np.ndarray,
                     target_mean: float, target_std: float):
    pred = pred_scaled * target_std + target_mean
    actual = actual_scaled * target_std + target_mean
    error = pred - actual
    return {
        "mse": float(np.mean(np.square(error))),
        "mae": float(np.mean(np.abs(error))),
    }, pred.astype(np.float32), actual.astype(np.float32), error.astype(np.float32)


def save_checkpoint(path: Path, model: ForecastRNN, config: dict, selection: dict | None,
                    scaler: dict, phase: str, seed: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "cell": config["cell"], "hidden_size": config["hidden_size"],
        "layers": 3, "dropout": 0.10,
        "input_size": config["input_size"], "lookback": LOOKBACK, "horizon": HORIZON,
        "target_index": TARGET_INDEX, "scaler": scaler,
        "selection": selection, "phase": phase, "seed": seed,
    }, path)


def candidate_sweep(model_name, cell, hidden_size, x_windows, y_windows, train_origins,
                    validation_origins, scaler, args, output):
    run_name = f"{model_name}_h{hidden_size}"
    seed_everything(SEED)
    config = {"cell": cell, "hidden_size": hidden_size,
              "input_size": int(x_windows.shape[-1])}
    model = make_model(cell, config["input_size"], hidden_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.sweep_epochs, eta_min=args.learning_rate * 0.1)
    best = {"mse": float("inf"), "mae": float("inf"), "epoch": 0}
    best_state = None
    rows = []
    start = time.perf_counter()
    for epoch in range(1, args.sweep_epochs + 1):
        train_loss = train_epoch(model, x_windows, y_windows, train_origins, optimizer,
                                 args.batch_size, scaler["target_mean"], scaler["target_std"])
        pred, actual = predict_scaled(model, x_windows, y_windows, validation_origins,
                                      args.batch_size)
        val_metrics, _, _, _ = original_metrics(pred, actual,
                                                scaler["target_mean"], scaler["target_std"])
        row = {"stage": "sweep", "run": run_name, "model": model_name,
               "hidden_size": hidden_size, "epoch": epoch,
               "learning_rate": optimizer.param_groups[0]["lr"],
               "train_mse_scaled": train_loss,
               "validation_mse_ot": val_metrics["mse"],
               "validation_mae_ot": val_metrics["mae"],
               "elapsed_seconds": time.perf_counter() - start}
        rows.append(row)
        scheduler.step()
        print(f"SWEEP {run_name} {epoch:02d}/{args.sweep_epochs:02d} "
              f"train_mse={train_loss:.6f} val_mse={val_metrics['mse']:.4f} "
              f"val_mae={val_metrics['mae']:.4f}", flush=True)
        if val_metrics["mse"] < best["mse"]:
            best = {**val_metrics, "epoch": epoch}
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError(f"No validation checkpoint produced for {run_name}")
    model.load_state_dict(best_state)
    save_checkpoint(CHECKPOINTS / "tuning" / f"{run_name}_best.pt", model, config, best,
                    scaler, "inner_validation", SEED)
    return {"model": model_name, "cell": cell, "hidden_size": hidden_size,
            "parameters": sum(p.numel() for p in model.parameters()),
            "best_epoch": best["epoch"], "validation_mse_ot": best["mse"],
            "validation_mae_ot": best["mae"],
            "checkpoint": f"checkpoints/tuning/{run_name}_best.pt"}, rows


def fit_final(model_name, cell, hidden_size, x_windows, y_windows, train_origins,
              scaler, args, output):
    seed = SEED + 100
    seed_everything(seed)
    config = {"cell": cell, "hidden_size": hidden_size,
              "input_size": int(x_windows.shape[-1])}
    model = make_model(cell, config["input_size"], hidden_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.final_epochs, eta_min=args.learning_rate * 0.1)
    rows = []
    start = time.perf_counter()
    for epoch in range(1, args.final_epochs + 1):
        train_loss = train_epoch(model, x_windows, y_windows, train_origins, optimizer,
                                 args.batch_size, scaler["target_mean"], scaler["target_std"])
        row = {"stage": "final", "run": model_name, "model": model_name,
               "hidden_size": hidden_size, "epoch": epoch,
               "learning_rate": optimizer.param_groups[0]["lr"],
               "train_mse_scaled": train_loss,
               "validation_mse_ot": "", "validation_mae_ot": "",
               "elapsed_seconds": time.perf_counter() - start}
        rows.append(row)
        scheduler.step()
        print(f"FINAL {model_name} {epoch:02d}/{args.final_epochs:02d} "
              f"train_mse={train_loss:.6f}", flush=True)
    path = CHECKPOINTS / f"{model_name.lower()}_final.pt"
    save_checkpoint(path, model, config, None, scaler, "final_outer_train", seed)
    return model, path, rows, time.perf_counter() - start


def evaluate_origins(model, x_windows, y_windows, origins, batch_size,
                     target_mean, target_std):
    pred_scaled, actual_scaled = predict_scaled(model, x_windows, y_windows, origins, batch_size)
    metrics, pred, actual, error = original_metrics(pred_scaled, actual_scaled,
                                                    target_mean, target_std)
    return metrics, pred, actual, error


def plot_tuning(history: list[dict], path: Path):
    fig, ax = plt.subplots(figsize=(9.2, 5.2), layout="constrained")
    for run in sorted({row["run"] for row in history if row["stage"] == "sweep"}):
        rows = [row for row in history if row["run"] == run and row["stage"] == "sweep"]
        ax.plot([r["epoch"] for r in rows], [r["validation_mse_ot"] for r in rows],
                marker="o", linewidth=1.7, label=run)
    ax.set(title="Inner chronological validation: hyperparameter sweep",
           xlabel="Epoch", ylabel="Validation MSE (OT units)")
    ax.grid(alpha=0.24)
    ax.legend(ncol=2, fontsize=8)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_training(history: list[dict], path: Path):
    fig, ax = plt.subplots(figsize=(9.2, 5.2), layout="constrained")
    for model_name in [name for name, _ in MODELS]:
        rows = [row for row in history if row["stage"] == "final" and row["model"] == model_name]
        if rows:
            ax.plot([r["epoch"] for r in rows], [r["train_mse_scaled"] for r in rows],
                    marker="o", linewidth=1.7, label=model_name)
    ax.set(title="Final fit on the complete first 70%", xlabel="Epoch",
           ylabel="Training MSE (standardized OT)")
    ax.grid(alpha=0.24)
    ax.legend()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_forecasts(dates, starts, predictions, actual, path: Path):
    # Horizon 1 gives one rolling one-hour-ahead forecast for every eligible target time.
    count = min(240, len(starts))
    selection = np.arange(len(starts) - count, len(starts))
    target_indices = starts[selection] + LOOKBACK
    fig, ax = plt.subplots(figsize=(11.5, 5.2), layout="constrained")
    ax.plot(pd.to_datetime(dates[target_indices]), actual[selection, 0],
            color="#142D4E", linewidth=1.8, label="Actual OT")
    palette = {"SimpleRNN": "#CB6D3F", "LSTM": "#2C7A71", "GRU": "#7B5AA6",
               "Persistence": "#848B93"}
    for name, values in predictions.items():
        ax.plot(pd.to_datetime(dates[target_indices]), values[selection, 0],
                linewidth=1.1, alpha=0.9, label=name, color=palette.get(name))
    ax.set(title="Rolling one-hour-ahead predictions (last 240 validation points)",
           xlabel="Time", ylabel="OT")
    ax.grid(alpha=0.20)
    ax.legend(ncol=3, fontsize=8)
    fig.autofmt_xdate()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_horizon_errors(metrics_by_horizon: dict, path: Path):
    horizons = np.arange(1, HORIZON + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), layout="constrained")
    for name, vals in metrics_by_horizon.items():
        axes[0].plot(horizons, vals["mae"], marker="o", markersize=3.2, label=name)
        axes[1].plot(horizons, vals["mse"], marker="o", markersize=3.2, label=name)
    axes[0].set(title="MAE by forecast horizon", xlabel="Hours ahead", ylabel="MAE (OT units)")
    axes[1].set(title="MSE by forecast horizon", xlabel="Hours ahead", ylabel="MSE (OT units²)")
    for ax in axes:
        ax.grid(alpha=0.22)
        ax.legend(fontsize=8)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_residuals(errors: dict[str, np.ndarray], path: Path):
    fig, ax = plt.subplots(figsize=(9.5, 5.1), layout="constrained")
    for name, values in errors.items():
        ax.hist(values.reshape(-1), bins=70, density=True, histtype="step", linewidth=1.4,
                label=name)
    ax.set(title="Forecast error distributions on the outer chronological holdout",
           xlabel="Prediction − actual OT", ylabel="Density")
    ax.grid(alpha=0.18)
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def environment(args):
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__, "device": "cpu",
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_cuda_build": torch.version.cuda, "logical_cpus": os.cpu_count(),
        "torch_threads": args.threads,
    }


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Chronological ETTh1 24-hour forecasting with 3-layer RNNs")
    parser.add_argument("--sweep-epochs", type=int, default=5)
    # Inner-validation history favors a common one-epoch final refit budget.
    parser.add_argument("--final-epochs", type=int, default=1,
                        help="Final refit epochs selected from inner-validation curves.")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=[32, 64])
    args = parser.parse_args()
    if args.sweep_epochs < 1 or args.final_epochs < 1 or args.batch_size < 2 or args.threads < 1:
        parser.error("Epoch counts, batch size and thread count must be positive.")
    if any(size < 8 for size in args.hidden_sizes):
        parser.error("Choose hidden sizes of at least 8.")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    seed_everything(SEED)
    FIGURES.mkdir(exist_ok=True)
    CHECKPOINTS.mkdir(exist_ok=True)
    total_start = time.perf_counter()

    frame, dates, raw_values, md5 = load_data()
    row_count = len(frame)
    train_end = int(row_count * 0.70)
    inner_fit_end = int(train_end * 0.80)
    inner_features, inner_target, inner_means, inner_stds, time_names = scaler_and_features(
        raw_values, dates, inner_fit_end)
    inner_x_windows, inner_y_windows = window_views(inner_features, inner_target)
    sweep_train = window_starts(0, inner_fit_end)
    sweep_val = window_starts(inner_fit_end, train_end)
    print(f"Data rows={row_count}, outer train={train_end}, outer validation={row_count-train_end}, "
          f"inner train={inner_fit_end}, inner validation={train_end-inner_fit_end}", flush=True)
    print(f"ETTh1 md5={md5}; window={LOOKBACK}->{HORIZON}; input features={inner_features.shape[1]}",
          flush=True)

    sweep_results = []
    history = []
    for model_name, cell in MODELS:
        for hidden_size in args.hidden_sizes:
            result, rows = candidate_sweep(
                model_name, cell, hidden_size, inner_x_windows, inner_y_windows,
                sweep_train, sweep_val,
                {"target_mean": float(inner_means[TARGET_INDEX]),
                 "target_std": float(inner_stds[TARGET_INDEX])},
                args, ROOT)
            sweep_results.append(result)
            history.extend(rows)
    chosen = {}
    for model_name, _ in MODELS:
        options = [row for row in sweep_results if row["model"] == model_name]
        chosen[model_name] = min(options, key=lambda item: item["validation_mse_ot"])
    print("Selected inner-validation configurations:",
          {name: item["hidden_size"] for name, item in chosen.items()}, flush=True)

    # Refit scalers on the entire first 70%; the final 30% stays untouched until evaluation.
    final_features, final_target, means, stds, time_names = scaler_and_features(
        raw_values, dates, train_end)
    final_scaler = {
        "numeric_columns": NUMERIC_COLUMNS,
        "numeric_means": means.tolist(), "numeric_stds": stds.tolist(),
        "target_column": TARGET_COLUMN,
        "target_mean": float(means[TARGET_INDEX]),
        "target_std": float(stds[TARGET_INDEX]),
        "time_features": time_names,
        "fit_rows": train_end,
    }
    final_x_windows, final_y_windows = window_views(final_features, final_target)
    final_train = window_starts(0, train_end)
    outer_val = window_starts(train_end, row_count)
    print(f"Window counts: sweep train={len(sweep_train)}, sweep validation={len(sweep_val)}, "
          f"final train={len(final_train)}, outer validation={len(outer_val)}", flush=True)

    models = {}
    final_paths = {}
    final_times = {}
    for model_name, cell in MODELS:
        hidden_size = chosen[model_name]["hidden_size"]
        model, path, rows, seconds = fit_final(
            model_name, cell, hidden_size, final_x_windows, final_y_windows,
            final_train, final_scaler, args, ROOT)
        models[model_name] = model
        final_paths[model_name] = path
        final_times[model_name] = seconds
        history.extend(rows)

    # Evaluate every possible rolling forecast origin whose 24-step target remains inside
    # the final chronological 30%. Histories may use preceding observations, never future rows.
    outer_results = {}
    predictions = {}
    actual_ref = None
    errors = {}
    per_horizon = {}
    all_origins = outer_val
    for model_name, _ in MODELS:
        metrics, pred, actual, error = evaluate_origins(
            models[model_name], final_x_windows, final_y_windows, all_origins,
            args.batch_size, final_scaler["target_mean"], final_scaler["target_std"])
        outer_results[model_name] = metrics
        predictions[model_name] = pred
        actual_ref = actual
        errors[model_name] = error
        per_horizon[model_name] = {
            "mse": [float(np.mean(np.square(error[:, horizon]))) for horizon in range(HORIZON)],
            "mae": [float(np.mean(np.abs(error[:, horizon]))) for horizon in range(HORIZON)],
        }
        print(f"OUTER_VALIDATION {model_name} MSE={metrics['mse']:.6f} "
              f"MAE={metrics['mae']:.6f}", flush=True)

    # Last-value persistence is included as a transparent, parameter-free reference.
    origin_tensor = torch.as_tensor(all_origins)
    persistence_scaled = final_x_windows.index_select(0, origin_tensor)[:, -1, TARGET_INDEX]
    persistence_scaled = persistence_scaled.unsqueeze(1).repeat(1, HORIZON).numpy()
    persistence_metrics, persistence_pred, _, persistence_error = original_metrics(
        persistence_scaled, final_y_windows.index_select(0, origin_tensor + LOOKBACK).numpy(),
        final_scaler["target_mean"], final_scaler["target_std"])
    outer_results["Persistence"] = persistence_metrics
    predictions["Persistence"] = persistence_pred
    errors["Persistence"] = persistence_error
    per_horizon["Persistence"] = {
        "mse": [float(np.mean(np.square(persistence_error[:, h]))) for h in range(HORIZON)],
        "mae": [float(np.mean(np.abs(persistence_error[:, h]))) for h in range(HORIZON)],
    }
    print(f"OUTER_VALIDATION Persistence MSE={persistence_metrics['mse']:.6f} "
          f"MAE={persistence_metrics['mae']:.6f}", flush=True)

    prediction_rows = []
    dates_index = pd.DatetimeIndex(dates)
    for origin_pos, origin in enumerate(all_origins):
        forecast_origin = dates_index[origin + LOOKBACK - 1]
        for h in range(HORIZON):
            target_idx = origin + LOOKBACK + h
            row = {"forecast_origin": forecast_origin.strftime("%Y-%m-%d %H:%M:%S"),
                   "target_time": dates_index[target_idx].strftime("%Y-%m-%d %H:%M:%S"),
                   "horizon_hours": h + 1,
                   "actual_OT": float(actual_ref[origin_pos, h])}
            for name in predictions:
                row[f"pred_{name}"] = float(predictions[name][origin_pos, h])
            prediction_rows.append(row)
    write_csv(ROOT / "predictions.csv", prediction_rows)

    per_horizon_rows = []
    for name, vals in per_horizon.items():
        for h in range(HORIZON):
            per_horizon_rows.append({"model": name, "horizon_hours": h + 1,
                                     "mse": vals["mse"][h], "mae": vals["mae"][h]})
    write_csv(ROOT / "per_horizon_metrics.csv", per_horizon_rows)
    write_csv(ROOT / "history.csv", history)
    write_csv(ROOT / "tuning_results.csv", sweep_results)

    plot_tuning(history, FIGURES / "inner_validation_tuning.png")
    plot_training(history, FIGURES / "final_training_loss.png")
    plot_forecasts(dates, all_origins, predictions, actual_ref,
                   FIGURES / "rolling_forecast_last_240h.png")
    plot_horizon_errors(per_horizon, FIGURES / "error_by_horizon.png")
    plot_residuals(errors, FIGURES / "residual_distributions.png")

    metrics = {
        "dataset": {
            "name": "ETTh1.csv from the assignment-linked Zenodo record MVFMV-dataset",
            "record_url": RECORD_URL, "doi": "10.5281/zenodo.21193753", "license": "MIT",
            "encoding": "GBK", "rows": row_count, "columns": list(frame.columns),
            "file_bytes": DATA_PATH.stat().st_size, "md5": md5,
            "sha256": hashlib.sha256(DATA_PATH.read_bytes()).hexdigest(),
            "date_start": dates_index[0].isoformat(), "date_end": dates_index[-1].isoformat(),
            "text_column_dropped": True,
        },
        "task": {"target": TARGET_COLUMN, "numeric_inputs": NUMERIC_COLUMNS,
                 "time_features": time_names, "lookback_hours": LOOKBACK,
                 "horizon_hours": HORIZON, "forecast_stride_hours": 1,
                 "outer_split": "chronological 70/30", "train_rows": train_end,
                 "outer_validation_rows": row_count - train_end,
                 "inner_split": "chronological 80/20 within first 70%",
                 "inner_fit_rows": inner_fit_end,
                 "inner_validation_rows": train_end - inner_fit_end,
                 "inner_train_window_count": int(len(sweep_train)),
                 "inner_validation_window_count": int(len(sweep_val)),
                 "final_train_window_count": int(len(final_train)),
                 "outer_validation_window_count": int(len(all_origins)),
                 "normalization_fit_rows": train_end,
                 "metrics_units": "original OT units",
                 "random_seed": SEED},
        "training": {"model_layers": 3, "candidate_hidden_sizes": args.hidden_sizes,
                     "selected_configurations": {name: chosen[name] for name, _ in MODELS},
                     "sweep_epochs_per_candidate": args.sweep_epochs,
                     "final_epochs_per_model": args.final_epochs,
                     "batch_size": args.batch_size, "learning_rate": args.learning_rate,
                     "weight_decay": args.weight_decay, "optimizer": "AdamW",
                     "loss": "MSE in standardized OT space",
                     "scheduler": "CosineAnnealingLR to 10% of initial learning rate",
                     "gradient_clip_norm": 1.0,
                     "dropout": 0.10,
                     "training_seconds_by_model": final_times},
        "outer_validation": outer_results,
        "per_horizon": per_horizon,
        "environment": environment(args),
        "command": subprocess.list2cmdline([sys.executable, *sys.argv]),
        "working_directory": str(ROOT),
        "total_elapsed_seconds": float(time.perf_counter() - total_start),
    }
    with (ROOT / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)
    print(f"Completed in {metrics['total_elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
