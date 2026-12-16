#!/usr/bin/env python
"""Render hasil eksperimen full-dataset (v2) untuk Task 1 dan Task 2.

Sumber data (opsional, diberikan lewat --source atau environment
MSMD_FULL_SOURCE):
    .../training_outputs/reports/experiments_full

Script ini:
1. menyalin history, config, dan confusion matrix (CSV) ke reports/experiments_full/
2. membuat kurva training, grafik perbandingan, confusion matrix, dan ringkasan
3. menulis README.md dan V2_RESULTS.md

Contoh:
    python scripts/plot_v2_results.py --source "<path>/experiments_full"
    python scripts/plot_v2_results.py --out reports/experiments_full   # replot saja
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "reports" / "experiments_full"
DEFAULT_SOURCE = Path(os.environ["MSMD_FULL_SOURCE"]) if os.environ.get("MSMD_FULL_SOURCE") else None

VARIANTS = ["C1", "C2", "C3", "C4"]
COLORS = {
    "C1": "#2E4A8F",
    "C2": "#7A6BF0",
    "C3": "#E56B93",
    "C4": "#14203F",
}
NAVY = "#15224A"
PINK = "#E56B93"
PURPLE = "#7A6BF0"
GRAY = "#6B7280"
LIGHT = "#C9CFE2"
GRID = "#EEF0F5"
CLASSES = ["clean", "wrong_pitch", "delete", "insert"]

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.edgecolor": LIGHT,
        "axes.linewidth": 0.8,
        "axes.labelcolor": "#4B5260",
        "axes.titlecolor": NAVY,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)


def fnum(value: float, dec: int = 0) -> str:
    """Format angka gaya Indonesia: 12.345,67."""
    text = f"{value:,.{dec}f}"
    return text.replace(",", "X").replace(".", ",").replace("X", ".")


def fnum_axis(dec: int = 0) -> FuncFormatter:
    return FuncFormatter(lambda value, _pos: fnum(value, dec))


def style_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid_axis, alpha=0.9)
    ax.set_axisbelow(True)


def read_csv_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_history(path: Path) -> dict[str, list[float]]:
    rows = read_csv_rows(path)
    columns: dict[str, list[float]] = {}
    for key in rows[0]:
        try:
            columns[key] = [float(row[key]) for row in rows]
        except (TypeError, ValueError):
            # Kolom seperti auc_ovr berisi dict bersarang; tidak dipakai untuk plot.
            continue
    return columns


def read_confusion(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    labels = [cell.strip() for cell in rows[0][1:]]
    matrix = np.array([[int(float(cell)) for cell in row[1:]] for row in rows[1:]], dtype=float)
    return labels, matrix


def read_config(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("config", data)


def copy_inputs(source: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name in [
        "comparison_task1.csv",
        "comparison_task1.md",
        "comparison_task2_full.csv",
        "comparison_task2_full.md",
        "best_task2_config.md",
        "best_task2_config.json",
    ]:
        src = source / name
        if src.exists():
            shutil.copy2(src, out / name)

    for variant in VARIANTS:
        for prefix in ("T1", "T2"):
            run = f"{prefix}-{variant}_seed42-full"
            src_dir = source / run
            dst_dir = out / run
            if not src_dir.exists():
                continue
            dst_dir.mkdir(parents=True, exist_ok=True)
            for name in ["history.csv", "config.json"]:
                if (src_dir / name).exists():
                    shutil.copy2(src_dir / name, dst_dir / name)
            if prefix == "T2":
                for name in ["confusion_test_full.csv", "confusion_test_pitch.csv"]:
                    if (src_dir / name).exists():
                        shutil.copy2(src_dir / name, dst_dir / name)


def load_all(out: Path) -> dict:
    t1_rows = {row["variant"]: row for row in read_csv_rows(out / "comparison_task1.csv")}
    t2_rows = {row["config"]: row for row in read_csv_rows(out / "comparison_task2_full.csv")}

    t1 = {}
    t2 = {}
    for variant in VARIANTS:
        run1 = out / f"T1-{variant}_seed42-full"
        t1[variant] = {
            "run": f"T1-{variant}_seed42-full",
            "history": read_history(run1 / "history.csv"),
            "config": read_config(run1 / "config.json"),
            "row": t1_rows[variant],
        }
        run2 = out / f"T2-{variant}_seed42-full"
        t2[variant] = {
            "run": f"T2-{variant}_seed42-full",
            "history": read_history(run2 / "history.csv"),
            "config": read_config(run2 / "config.json"),
            "row": t2_rows[variant],
            "confusion_full": read_confusion(run2 / "confusion_test_full.csv"),
            "confusion_pitch": read_confusion(run2 / "confusion_test_pitch.csv"),
        }
    return {"t1": t1, "t2": t2, "t1_rows": t1_rows, "t2_rows": t2_rows}


# ---------------------------------------------------------------- Task 1 plots


def plot_t1_curve(data: dict, out: Path) -> None:
    variant = data["row"]["variant"]
    history = data["history"]
    config = data["config"]
    epochs = np.array(history["epoch"], dtype=int)
    loss = np.array(history["train_loss"])
    mrr_a2s = np.array(history["mrr_a2s"]) * 100
    mrr_s2a = np.array(history["mrr_s2a"]) * 100
    mrr_mean = np.array(history["mrr_mean"]) * 100
    best_epoch = int(float(data["row"]["best_epoch"]))

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4))
    ax = axes[0]
    ax.plot(epochs, loss, color=COLORS[variant], marker="o", lw=2, ms=5)
    if config.get("mining") == "hard":
        warmup = int(config.get("mining_warmup_epochs", 1))
        ax.axvspan(warmup + 0.5, epochs.max() + 0.5, color=PINK, alpha=0.09, lw=0)
        ax.axvline(warmup + 0.5, color=PINK, ls="--", lw=1)
        ax.text(
            warmup + 1.6,
            0.95,
            "mining keras aktif\n(top-10 hard negatives)",
            transform=ax.get_xaxis_transform(),
            color="#B84A71",
            fontsize=8.5,
            va="top",
        )
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss ranking")
    ax.set_title("Loss pelatihan")
    ax.set_xticks(epochs)
    style_axes(ax)
    if config.get("mining") == "hard":
        ax.text(
            0.02,
            0.04,
            "Skala loss berubah setelah warmup;\ntidak sebanding dengan C1/C2/C4.",
            transform=ax.transAxes,
            fontsize=8,
            color=GRAY,
            va="bottom",
        )

    ax = axes[1]
    ax.plot(epochs, mrr_a2s, color=NAVY, marker="o", lw=1.8, ms=4, label="audio→sheet")
    ax.plot(epochs, mrr_s2a, color=PURPLE, marker="o", lw=1.8, ms=4, label="sheet→audio")
    ax.plot(epochs, mrr_mean, color=PINK, marker="o", lw=2.4, ms=4, label="rata-rata")
    best_value = mrr_mean[best_epoch - 1]
    ax.plot(best_epoch, best_value, marker="*", ms=15, color=PINK, zorder=5)
    ax.annotate(
        f"best ep {best_epoch}",
        (best_epoch, best_value),
        textcoords="offset points",
        xytext=(8, 8),
        fontsize=8.5,
        color=NAVY,
    )
    ax.set_xlabel("epoch")
    ax.set_ylabel("MRR (%)")
    ax.set_title("MRR validasi")
    ax.set_xticks(epochs)
    ax.set_ylim(0, max(mrr_mean.max(), mrr_a2s.max(), mrr_s2a.max()) * 1.18)
    ax.yaxis.set_major_formatter(fnum_axis(1))
    ax.legend(loc="upper left")
    style_axes(ax)

    fig.suptitle(
        f"{data['run']} · full 586 piece · batch {config.get('batch_size', '?')}",
        color=NAVY,
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.savefig(out / data["run"] / "figures" / "training_curves.png", dpi=150)
    plt.close(fig)


def plot_t1_grid(t1: dict, out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8), sharex=True, sharey=True)
    for ax, variant in zip(axes.ravel(), VARIANTS):
        data = t1[variant]
        history = data["history"]
        epochs = np.array(history["epoch"], dtype=int)
        mrr = np.array(history["mrr_mean"]) * 100
        best_epoch = int(float(data["row"]["best_epoch"]))
        ax.plot(epochs, mrr, color=COLORS[variant], marker="o", lw=2)
        ax.plot(best_epoch, mrr[best_epoch - 1], marker="*", ms=13, color=PINK)
        ax.set_title(f"{variant} · best ep {best_epoch}")
        ax.set_xticks(epochs)
        ax.set_ylim(0, 27)
        ax.yaxis.set_major_formatter(fnum_axis(0))
        style_axes(ax)
        ax.annotate(
            f"{fnum(mrr[best_epoch - 1], 2)}%",
            (best_epoch, mrr[best_epoch - 1]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.5,
            color=NAVY,
        )
    for ax in axes[:, 0]:
        ax.set_ylabel("MRR validasi (%)")
    for ax in axes[-1, :]:
        ax.set_xlabel("epoch")
    fig.suptitle(
        "Task 1 · MRR validasi per konfigurasi (full dataset, skala sama)",
        color=NAVY,
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.01,
        "C4 hanya mencapai 0,81%; skala 0–27% dipakai agar C3 dan C4 terlihat jujur.",
        ha="center",
        fontsize=8.5,
        color=GRAY,
    )
    fig.savefig(out / "figures" / "task1_val_mrr_grid.png", dpi=150)
    plt.close(fig)


def plot_t1_zoom(t1: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.4, 4.4))
    for variant in ["C1", "C2", "C4"]:
        history = t1[variant]["history"]
        epochs = np.array(history["epoch"], dtype=int)
        mrr = np.array(history["mrr_mean"]) * 100
        ax.plot(epochs, mrr, color=COLORS[variant], marker="o", lw=2, label=variant)
    ax.set_xlabel("epoch")
    ax.set_ylabel("MRR validasi (%)")
    ax.set_title("Task 1 · zoom C1/C2/C4 (C3 = 24,49%), skala 0–12%")
    ax.set_xticks(range(1, 9))
    ax.set_ylim(0, 12)
    ax.yaxis.set_major_formatter(fnum_axis(0))
    ax.legend(loc="upper left")
    style_axes(ax)
    fig.savefig(out / "figures" / "task1_val_mrr_zoom.png", dpi=150)
    plt.close(fig)


def plot_t1_metrics(t1_rows: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.65, 1]})
    metrics = [("Page R@1", "page_R1"), ("Full R@1", "full_R1"), ("5-cand R@1", "five_R1")]
    width = 0.19
    x = np.arange(len(metrics))
    for index, variant in enumerate(VARIANTS):
        values = [float(t1_rows[variant][key]) for _, key in metrics]
        bars = axes[0].bar(x + (index - 1.5) * width, values, width, color=COLORS[variant], label=variant)
        for bar, value in zip(bars, values):
            axes[0].annotate(
                fnum(value, 1),
                (bar.get_x() + bar.get_width() / 2, value),
                textcoords="offset points",
                xytext=(0, 3),
                ha="center",
                fontsize=7,
                color=NAVY,
            )
    axes[0].set_xticks(x, [name for name, _ in metrics])
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("persen (%)")
    axes[0].set_title("Metrik sistem")
    axes[0].yaxis.set_major_formatter(fnum_axis(0))
    axes[0].legend(loc="upper left", ncol=4)
    style_axes(axes[0])

    snippet = [float(t1_rows[variant]["snippet_R1"]) for variant in VARIANTS]
    bars = axes[1].bar(VARIANTS, snippet, width=0.6, color=[COLORS[v] for v in VARIANTS])
    for bar, value in zip(bars, snippet):
        axes[1].annotate(
            fnum(value, 2),
            (bar.get_x() + bar.get_width() / 2, value),
            textcoords="offset points",
            xytext=(0, 4),
            ha="center",
            fontsize=8.5,
            color=NAVY,
        )
    axes[1].set_ylim(0, 12)
    axes[1].set_ylabel("persen (%)")
    axes[1].set_title("Snippet A→S R@1")
    axes[1].yaxis.set_major_formatter(fnum_axis(0))
    style_axes(axes[1])

    fig.suptitle("Task 1 · perbandingan metrik test set full", color=NAVY, fontsize=13, fontweight="bold")
    fig.savefig(out / "figures" / "task1_metrics_comparison.png", dpi=150)
    plt.close(fig)


def plot_t1_ci(t1_rows: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    values = [float(t1_rows[v]["full_MRR"]) for v in VARIANTS]
    lo = [float(t1_rows[v]["full_MRR_lo"]) for v in VARIANTS]
    hi = [float(t1_rows[v]["full_MRR_hi"]) for v in VARIANTS]
    yerr = [np.array(values) - np.array(lo), np.array(hi) - np.array(values)]
    bars = ax.bar(
        VARIANTS,
        values,
        width=0.58,
        color=[COLORS[v] for v in VARIANTS],
        yerr=yerr,
        capsize=6,
        error_kw={"ecolor": GRAY, "elinewidth": 1.2},
    )
    for bar, value, low, high in zip(bars, values, lo, hi):
        ax.annotate(
            f"{fnum(value, 2)}%\n[{fnum(low, 2)}–{fnum(high, 2)}]",
            (bar.get_x() + bar.get_width() / 2, high),
            textcoords="offset points",
            xytext=(0, 6),
            ha="center",
            fontsize=8,
            color=NAVY,
        )
    ax.set_ylabel("Full MRR (%)")
    ax.set_title("Task 1 · Full MRR dengan 95% bootstrap CI")
    ax.set_ylim(0, 65)
    ax.yaxis.set_major_formatter(fnum_axis(0))
    style_axes(ax)
    fig.savefig(out / "figures" / "task1_full_mrr_ci.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- Task 2 plots


def plot_t2_curve(data: dict, out: Path) -> None:
    variant = data["row"]["config"]
    history = data["history"]
    epochs = np.array(history["epoch"], dtype=int)
    loss = np.array(history["train_loss"])
    macro_f1 = np.array(history["macro_f1"]) * 100
    best_epoch = int(float(data["row"]["best_epoch"]))
    row = data["row"]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4))
    ax = axes[0]
    ax.plot(epochs, loss, color=COLORS[variant], marker="o", lw=2, ms=5)
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss pelatihan")
    ax.set_title("Loss pelatihan")
    ax.set_xticks(epochs)
    style_axes(ax)
    if variant == "C2":
        ax.text(
            0.02,
            0.04,
            "C2 dibekukan (frozen encoder) sehingga loss tetap tinggi.",
            transform=ax.transAxes,
            fontsize=8,
            color=GRAY,
            va="bottom",
        )

    ax = axes[1]
    ax.plot(epochs, macro_f1, color=COLORS[variant], marker="o", lw=2.2, ms=5)
    ax.plot(best_epoch, macro_f1[best_epoch - 1], marker="*", ms=15, color=PINK, zorder=5)
    ax.annotate(
        f"best ep {best_epoch}",
        (best_epoch, macro_f1[best_epoch - 1]),
        textcoords="offset points",
        xytext=(8, 8),
        fontsize=8.5,
        color=NAVY,
    )
    ax.set_xlabel("epoch")
    ax.set_ylabel("Macro-F1 validasi (%)")
    ax.set_title("Macro-F1 validasi")
    ax.set_xticks(epochs)
    ax.set_ylim(0, 105)
    ax.yaxis.set_major_formatter(fnum_axis(0))
    style_axes(ax)
    ax.text(
        0.03,
        0.08,
        f"full test: {fnum(float(row['full_macro_f1']), 3)}%\n"
        f"pitch test: {fnum(float(row['pitch_macro_f1']), 3)}%",
        transform=ax.transAxes,
        fontsize=8.5,
        color=NAVY,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FAFAFC", "edgecolor": GRID},
    )

    fig.suptitle(
        f"{data['run']} · full 586 piece · batch {data['config'].get('batch_size', '?')}",
        color=NAVY,
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.savefig(out / data["run"] / "figures" / "training_curves.png", dpi=150)
    plt.close(fig)


def plot_t2_grid(t2: dict, out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8), sharex=True, sharey=True)
    for ax, variant in zip(axes.ravel(), VARIANTS):
        data = t2[variant]
        history = data["history"]
        epochs = np.array(history["epoch"], dtype=int)
        macro_f1 = np.array(history["macro_f1"]) * 100
        best_epoch = int(float(data["row"]["best_epoch"]))
        ax.plot(epochs, macro_f1, color=COLORS[variant], marker="o", lw=2)
        ax.plot(best_epoch, macro_f1[best_epoch - 1], marker="*", ms=13, color=PINK)
        ax.set_title(f"{variant} · best ep {best_epoch}")
        ax.set_xticks(epochs)
        ax.set_ylim(0, 100)
        ax.yaxis.set_major_formatter(fnum_axis(0))
        style_axes(ax)
        ax.annotate(
            f"{fnum(macro_f1[best_epoch - 1], 2)}%",
            (best_epoch, macro_f1[best_epoch - 1]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.5,
            color=NAVY,
        )
    for ax in axes[:, 0]:
        ax.set_ylabel("Macro-F1 validasi (%)")
    for ax in axes[-1, :]:
        ax.set_xlabel("epoch")
    fig.suptitle(
        "Task 2 · Macro-F1 validasi per konfigurasi (full dataset, skala sama)",
        color=NAVY,
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.01,
        "C1, C3, dan C4 menempel di plafon; C2 jauh di bawah karena encoder dibekukan.",
        ha="center",
        fontsize=8.5,
        color=GRAY,
    )
    fig.savefig(out / "figures" / "task2_val_macro_f1_grid.png", dpi=150)
    plt.close(fig)


def plot_t2_metrics(t2_rows: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.5))
    width = 0.36
    x = np.arange(2)

    full = [float(t2_rows[v]["full_macro_f1"]) for v in VARIANTS]
    pitch = [float(t2_rows[v]["pitch_macro_f1"]) for v in VARIANTS]
    for index, variant in enumerate(VARIANTS):
        axes[0].bar(x + (index - 1.5) * width, [full[index], pitch[index]], width, color=COLORS[variant], label=variant)
        axes[0].annotate(fnum(full[index], 2), (x[0] + (index - 1.5) * width, full[index]), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7.5, color=NAVY)
        axes[0].annotate(fnum(pitch[index], 2), (x[1] + (index - 1.5) * width, pitch[index]), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7.5, color=NAVY)
    axes[0].set_xticks(x, ["full test", "pitch-holdout"])
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Macro-F1 (%)")
    axes[0].set_title("Macro-F1")
    axes[0].yaxis.set_major_formatter(fnum_axis(0))
    axes[0].legend(loc="lower right", ncol=2)
    style_axes(axes[0])

    ece = [float(t2_rows[v]["full_ece"]) for v in VARIANTS]
    bars = axes[1].bar(VARIANTS, ece, width=0.58, color=[COLORS[v] for v in VARIANTS])
    axes[1].set_yscale("log")
    for bar, value in zip(bars, ece):
        axes[1].annotate(
            f"{value:.1e}".replace(".", ","),
            (bar.get_x() + bar.get_width() / 2, value),
            textcoords="offset points",
            xytext=(0, 4),
            ha="center",
            fontsize=8,
            color=NAVY,
        )
    axes[1].set_ylabel("ECE (log)")
    axes[1].set_title("Kalibrasi (lebih kecil = lebih baik)")
    style_axes(axes[1])

    auc = [float(t2_rows[v]["full_auc"]) for v in VARIANTS]
    bars = axes[2].bar(VARIANTS, auc, width=0.58, color=[COLORS[v] for v in VARIANTS])
    for bar, value in zip(bars, auc):
        axes[2].annotate(
            fnum(value, 4),
            (bar.get_x() + bar.get_width() / 2, value),
            textcoords="offset points",
            xytext=(0, 4),
            ha="center",
            fontsize=8,
            color=NAVY,
        )
    axes[2].set_ylim(0.65, 1.01)
    axes[2].set_ylabel("Macro AUC (OvR)")
    axes[2].set_title("Diskriminasi")
    axes[2].yaxis.set_major_formatter(fnum_axis(2))
    style_axes(axes[2])

    fig.suptitle("Task 2 · perbandingan metrik test set full", color=NAVY, fontsize=13, fontweight="bold")
    fig.savefig(out / "figures" / "task2_metrics_comparison.png", dpi=150)
    plt.close(fig)


def per_class_f1(matrix: np.ndarray) -> np.ndarray:
    tp = np.diag(matrix)
    predicted = matrix.sum(axis=0)
    actual = matrix.sum(axis=1)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0)
    return np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) > 0) * 100


def plot_t2_per_class(t2: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.0), gridspec_kw={"width_ratios": [1.25, 1]})
    x = np.arange(len(CLASSES))
    width = 0.2
    f1 = {v: per_class_f1(t2[v]["confusion_full"][1]) for v in VARIANTS}

    handles = []
    for index, variant in enumerate(VARIANTS):
        bars = axes[0].bar(x + (index - 1.5) * width, f1[variant], width, color=COLORS[variant], label=variant)
        handles.append(bars[0])
        if variant == "C2":
            for bar, value in zip(bars, f1[variant]):
                axes[0].annotate(
                    fnum(value, 1),
                    (bar.get_x() + bar.get_width() / 2, value),
                    textcoords="offset points",
                    xytext=(0, 3),
                    ha="center",
                    fontsize=7,
                    color=NAVY,
                )
    axes[0].set_xticks(x, CLASSES, rotation=15)
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("F1 (%)")
    axes[0].set_title("Semua konfigurasi (label hanya C2)")
    axes[0].yaxis.set_major_formatter(fnum_axis(0))
    style_axes(axes[0])

    zoom = np.vstack([f1[v] for v in ["C1", "C3", "C4"]])
    image = axes[1].imshow(zoom, cmap="Blues", vmin=99.90, vmax=100.0, aspect="auto")
    for row in range(zoom.shape[0]):
        for col in range(zoom.shape[1]):
            value = zoom[row, col]
            color = "white" if value > 99.96 else NAVY
            axes[1].text(col, row, fnum(value, 3), ha="center", va="center", fontsize=8.5, color=color)
    axes[1].set_xticks(range(len(CLASSES)), CLASSES, rotation=15)
    axes[1].set_yticks(range(3), ["C1", "C3", "C4"])
    axes[1].set_ylabel("config")
    axes[1].set_title("Zoom C1/C3/C4 (heatmap, %)")
    axes[1].grid(False)

    fig.legend(handles, VARIANTS, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0), fontsize=8.5)
    fig.suptitle(
        "Task 2 · per-class F1 pada full test (dihitung dari confusion matrix)",
        color=NAVY,
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    fig.savefig(out / "figures" / "task2_per_class_f1.png", dpi=150)
    plt.close(fig)


def plot_confusion(
    labels: list[str],
    matrix: np.ndarray,
    title: str,
    macro_f1: float,
    out_path: Path,
    colorbar_label: str = "jumlah window",
) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    vmax = matrix.max() if matrix.max() > 0 else 1
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax)
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = matrix[row, col]
            color = "white" if value > 0.55 * vmax else NAVY
            text = fnum(value, 0) if colorbar_label == "jumlah window" else f"{fnum(value, 2)}%"
            ax.text(col, row, text, ha="center", va="center", fontsize=8.5, color=color)
    ax.set_xticks(range(len(labels)), labels, rotation=25, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"{title}\nMacro-F1 {fnum(macro_f1, 3)}% · n={fnum(matrix.sum(), 0)}", fontsize=10.5)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.045, pad=0.03)
    colorbar.set_label(colorbar_label, fontsize=8.5)
    colorbar.ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion_grid(t2: dict, split: str, out: Path, normalized: bool = False) -> None:
    key = "confusion_full" if split == "full" else "confusion_pitch"
    matrices = {v: t2[v][key][1] for v in VARIANTS}
    labels = t2["C1"][key][0]
    display = {}
    for variant, matrix in matrices.items():
        if normalized:
            row_sum = matrix.sum(axis=1, keepdims=True)
            display[variant] = np.divide(matrix, row_sum, out=np.zeros_like(matrix), where=row_sum > 0) * 100
        else:
            display[variant] = matrix
    vmax = 100 if normalized else max(matrix.max() for matrix in matrices.values())

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 10.6), constrained_layout=True)
    image = None
    for ax, variant in zip(axes.ravel(), VARIANTS):
        matrix = display[variant]
        image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax)
        for row in range(4):
            for col in range(4):
                value = matrix[row, col]
                color = "white" if value > 0.55 * vmax else NAVY
                text = f"{fnum(value, 2)}%" if normalized else fnum(value, 0)
                ax.text(col, row, text, ha="center", va="center", fontsize=8.2, color=color)
        ax.set_xticks(range(4), labels, rotation=25, ha="right")
        ax.set_yticks(range(4), labels)
        f1 = float(t2[variant]["row"]["full_macro_f1"] if split == "full" else t2[variant]["row"]["pitch_macro_f1"])
        ax.set_title(f"{variant} · Macro-F1 {fnum(f1, 3)}%")
    for ax in axes[-1, :]:
        ax.set_xlabel("predicted")
    for ax in axes[:, 0]:
        ax.set_ylabel("true")
    colorbar = fig.colorbar(image, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
    colorbar.set_label("persen per kelas (%)" if normalized else "jumlah window", fontsize=9)
    colorbar.ax.tick_params(labelsize=8)
    split_label = "full test" if split == "full" else "pitch-holdout (|Δpitch| 9–12)"
    suffix = " (row-normalized)" if normalized else ""
    fig.suptitle(f"Confusion matrix v2 · {split_label}{suffix}", color=NAVY, fontsize=14, fontweight="bold")
    name = f"task2_confusion_{split}{'_normalized' if normalized else ''}_grid.png"
    fig.savefig(out / "figures" / name, dpi=150)
    plt.close(fig)


def plot_summary(t1_rows: dict, t2_rows: dict, out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    variants = VARIANTS

    ax = axes[0, 0]
    values = [float(t1_rows[v]["full_MRR"]) for v in variants]
    lo = [float(t1_rows[v]["full_MRR_lo"]) for v in variants]
    hi = [float(t1_rows[v]["full_MRR_hi"]) for v in variants]
    yerr = [np.array(values) - np.array(lo), np.array(hi) - np.array(values)]
    bars = ax.bar(variants, values, color=[COLORS[v] for v in variants], width=0.6, yerr=yerr, capsize=5, error_kw={"ecolor": GRAY})
    for bar, value, high in zip(bars, values, hi):
        ax.annotate(fnum(value, 2), (bar.get_x() + bar.get_width() / 2, high), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=9, color=NAVY)
    ax.set_ylim(0, 62)
    ax.set_ylabel("Full MRR (%)")
    ax.set_title("Task 1 · Full MRR (95% CI)")
    ax.yaxis.set_major_formatter(fnum_axis(0))
    style_axes(ax)

    ax = axes[0, 1]
    values = [float(t1_rows[v]["full_R1"]) for v in variants]
    bars = ax.bar(variants, values, color=[COLORS[v] for v in variants], width=0.6)
    for bar, value in zip(bars, values):
        ax.annotate(fnum(value, 2), (bar.get_x() + bar.get_width() / 2, value), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=9, color=NAVY)
    ax.set_ylim(0, 45)
    ax.set_ylabel("Full R@1 (%)")
    ax.set_title("Task 1 · Full R@1")
    ax.yaxis.set_major_formatter(fnum_axis(0))
    style_axes(ax)

    ax = axes[1, 0]
    values = [float(t2_rows[v]["full_macro_f1"]) for v in variants]
    bars = ax.bar(variants, values, color=[COLORS[v] for v in variants], width=0.6)
    for bar, value in zip(bars, values):
        ax.annotate(fnum(value, 3), (bar.get_x() + bar.get_width() / 2, value), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=9, color=NAVY)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Macro-F1 (%)")
    ax.set_title("Task 2 · Macro-F1 full test")
    ax.yaxis.set_major_formatter(fnum_axis(0))
    style_axes(ax)

    ax = axes[1, 1]
    values = [float(t2_rows[v]["full_ece"]) for v in variants]
    bars = ax.bar(variants, values, color=[COLORS[v] for v in variants], width=0.6)
    ax.set_yscale("log")
    for bar, value in zip(bars, values):
        ax.annotate(f"{value:.1e}".replace(".", ","), (bar.get_x() + bar.get_width() / 2, value), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=9, color=NAVY)
    ax.set_ylabel("ECE (log)")
    ax.set_title("Task 2 · kalibrasi (lower is better)")
    style_axes(ax)

    fig.suptitle("Ringkasan hasil v2 · 586 piece, test split penuh", color=NAVY, fontsize=14, fontweight="bold")
    fig.text(0.5, 0.005, "Sumber: reports/experiments_full (history + comparison + confusion CSV).", ha="center", fontsize=8.5, color=GRAY)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(out / "figures" / "v2_summary.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- markdown


def write_results_md(data: dict, out: Path) -> None:
    t1_rows = data["t1_rows"]
    t2_rows = data["t2_rows"]
    t2 = data["t2"]

    lines = [
        "# Hasil v2 (full dataset) — Task 1 dan Task 2",
        "",
        "Dokumen ini dihasilkan oleh `scripts/plot_v2_results.py` dari run full dataset",
        "(586 piece, dataset revision `0368689`).",
        "",
        "> Catatan: seluruh angka di dokumen ini berasal dari run **full dataset**",
        "> (586 piece, dataset revision `0368689`) yang artefaknya ada di folder ini.",
        "",
        "## Task 1 — alignment",
        "",
        "| Config | Best epoch | Val MRR | Snippet R@1 | Page R@1 | Full R@1 | Full MRR | 5-cand R@1 | Full MRR 95% CI |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for variant in VARIANTS:
        row = t1_rows[variant]
        lines.append(
            f"| {variant} | {row['best_epoch']} | {fnum(float(row['val_mrr']), 3)} | "
            f"{fnum(float(row['snippet_R1']), 3)} | {fnum(float(row['page_R1']), 3)} | "
            f"{fnum(float(row['full_R1']), 3)} | {fnum(float(row['full_MRR']), 3)} | "
            f"{fnum(float(row['five_R1']), 3)} | {fnum(float(row['full_MRR_lo']), 3)}–{fnum(float(row['full_MRR_hi']), 3)} |"
        )

    lines += [
        "",
        "## Task 2 — error detection",
        "",
        "| Config | Best epoch | Val macro-F1 | Full acc | Full macro-F1 | Top-2 | Pitch macro-F1 | ECE | AUC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for variant in VARIANTS:
        row = t2_rows[variant]
        lines.append(
            f"| {variant} | {row['best_epoch']} | {fnum(float(row['val_macro_f1']), 3)} | "
            f"{fnum(float(row['full_acc']), 3)} | {fnum(float(row['full_macro_f1']), 3)} | "
            f"{fnum(float(row['full_top2']), 3)} | {fnum(float(row['pitch_macro_f1']), 3)} | "
            f"{float(row['full_ece']):.2e} | {fnum(float(row['full_auc']), 4)} |"
        )

    lines += [
        "",
        "## Confusion matrix — full test (n = 470.608)",
        "",
    ]
    for variant in VARIANTS:
        labels, matrix = t2[variant]["confusion_full"]
        lines += [f"**{variant}**", "", "| true \\ pred | " + " | ".join(labels) + " |", "|---|" + "---:|" * len(labels)]
        for label, row in zip(labels, matrix.astype(int)):
            lines.append(f"| {label} | " + " | ".join(fnum(value, 0) for value in row) + " |")
        lines.append("")

    lines += [
        "## Confusion matrix — pitch-holdout (n = 391.764)",
        "",
    ]
    for variant in VARIANTS:
        labels, matrix = t2[variant]["confusion_pitch"]
        lines += [f"**{variant}**", "", "| true \\ pred | " + " | ".join(labels) + " |", "|---|" + "---:|" * len(labels)]
        for label, row in zip(labels, matrix.astype(int)):
            lines.append(f"| {label} | " + " | ".join(fnum(value, 0) for value in row) + " |")
        lines.append("")

    lines += [
        "## Catatan penting",
        "",
        "- C3: `mining_warmup_epochs=1`, sehingga loss epoch 1 memakai semua negatif valid dan",
        "  epoch 2+ memakai 10 hard negative tersulit. Lonjakan loss di epoch 2 **bukan divergence**;",
        "  skala loss C3 tidak sebanding dengan C1/C2/C4.",
        "- C4 berhenti di epoch 5 karena early stopping (best epoch 2).",
        "- Full run memakai **batch size 128**, bukan 100 seperti pada config sample.",
        "- Semua angka Task 2 berasal dari label sintetis; 99,9% adalah plafon benchmark, bukan",
        "  klaim performa pada permainan manusia.",
        "- C1/C3/C4 Task 2 praktis setara (selisih 0,001–0,012 poin persentase).",
        "",
        "## Daftar figure",
        "",
        "| File | Isi |",
        "|---|---|",
        "| `figures/v2_summary.png` | Ringkasan empat metrik utama |",
        "| `figures/task1_val_mrr_grid.png` | MRR validasi 4 konfigurasi (skala sama) |",
        "| `figures/task1_val_mrr_zoom.png` | Zoom C1/C2/C4 |",
        "| `figures/task1_metrics_comparison.png` | Page/Full/5-cand/Snippet R@1 |",
        "| `figures/task1_full_mrr_ci.png` | Full MRR dengan 95% bootstrap CI |",
        "| `figures/task2_val_macro_f1_grid.png` | Macro-F1 validasi 4 konfigurasi |",
        "| `figures/task2_metrics_comparison.png` | Macro-F1, ECE, AUC |",
        "| `figures/task2_per_class_f1.png` | F1 per kelas (semua + zoom) |",
        "| `figures/task2_confusion_full_grid.png` | Confusion matrix full test |",
        "| `figures/task2_confusion_pitch_grid.png` | Confusion matrix pitch-holdout |",
        "| `figures/task2_confusion_full_normalized_grid.png` | Confusion matrix full, row-normalized |",
        "| `T1-C*/figures/training_curves.png` | Loss + MRR validasi per konfigurasi |",
        "| `T2-C*/figures/training_curves.png` | Loss + Macro-F1 validasi per konfigurasi |",
        "| `T2-C*/figures/confusion_full.png` | Confusion matrix full test per konfigurasi |",
        "| `T2-C*/figures/confusion_pitch.png` | Confusion matrix pitch per konfigurasi |",
        "",
        "## Regenerate",
        "",
        "```powershell",
        'python scripts\\plot_v2_results.py --source "<path>\\experiments_full"',
        "```",
        "",
    ]
    (out / "V2_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def write_readme(out: Path) -> None:
    text = """# Hasil eksperimen full dataset (v2)

Folder ini berisi artefak ringkas dan figure dari run **full dataset** (586 piece,
dataset revision `0368689`, model v2).

## Skala

| Run | Skala | Contoh C3 val MRR |
|---|---|---:|
| full (folder ini) | full 586 piece | 24,492% |
| sample (arsip terpisah, tidak disertakan) | 25 piece (24 usable) | 2,264% |

Angka pada folder ini adalah hasil full dataset; jangan mencampur dengan hasil
sample 25 piece.

## Isi

- `T1-C*_seed42-full/`: `history.csv`, `config.json`, `figures/training_curves.png`
- `T2-C*_seed42-full/`: `history.csv`, `config.json`, `confusion_test_full.csv`,
  `confusion_test_pitch.csv`, `figures/training_curves.png`, `figures/confusion_*.png`
- `comparison_task1.csv` / `.md`, `comparison_task2_full.csv` / `.md`,
  `best_task2_config.md` / `.json`
- `V2_RESULTS.md`: tabel hasil + confusion matrix + catatan
- `figures/`: ringkasan, perbandingan, grid confusion

## Catatan

- Full run memakai **batch size 128** (config sample memakai 100).
- C3 memakai hard-negative mining setelah 1 epoch warmup. Loss epoch 2 melonjak
  karena objektifnya berubah, bukan karena divergensi.
- C4 Task 1 berhenti di epoch 5 (best epoch 2); C4 Task 2 best epoch 7.
- Label Task 2 sintetis, sehingga angka ~99,96% adalah plafon benchmark.

## Regenerate

```powershell
python scripts\\plot_v2_results.py --source "<path>\\experiments_full"
```

`--source` hanya diperlukan saat pertama kali menyalin data. Setelah folder ini
lengkap, cukup `python scripts\\plot_v2_results.py`. Alternatif: set environment
`MSMD_FULL_SOURCE` ke folder sumber.
"""
    (out / "README.md").write_text(text, encoding="utf-8")


# ---------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=None, help="Folder experiments_full sumber (opsional)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Folder tujuan")
    args = parser.parse_args()

    out = args.out
    source = args.source
    if source is None and not (out / "comparison_task1.csv").exists():
        source = DEFAULT_SOURCE
    if source is None and not (out / "comparison_task1.csv").exists():
        parser.error(
            "Folder sumber belum diberikan. Jalankan dengan --source <experiments_full> "
            "atau set environment MSMD_FULL_SOURCE."
        )
    if source is not None:
        copy_inputs(source, out)
        for variant in VARIANTS:
            (out / f"T1-{variant}_seed42-full" / "figures").mkdir(parents=True, exist_ok=True)
            (out / f"T2-{variant}_seed42-full" / "figures").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    data = load_all(out)

    for variant in VARIANTS:
        plot_t1_curve(data["t1"][variant], out)
        plot_t2_curve(data["t2"][variant], out)
        labels, matrix = data["t2"][variant]["confusion_full"]
        plot_confusion(
            labels,
            matrix,
            f"{data['t2'][variant]['run']} · full test",
            float(data["t2_rows"][variant]["full_macro_f1"]),
            out / f"T2-{variant}_seed42-full" / "figures" / "confusion_full.png",
        )
        labels, matrix = data["t2"][variant]["confusion_pitch"]
        plot_confusion(
            labels,
            matrix,
            f"{data['t2'][variant]['run']} · pitch-holdout",
            float(data["t2_rows"][variant]["pitch_macro_f1"]),
            out / f"T2-{variant}_seed42-full" / "figures" / "confusion_pitch.png",
        )

    plot_t1_grid(data["t1"], out)
    plot_t1_zoom(data["t1"], out)
    plot_t1_metrics(data["t1_rows"], out)
    plot_t1_ci(data["t1_rows"], out)
    plot_t2_grid(data["t2"], out)
    plot_t2_metrics(data["t2_rows"], out)
    plot_t2_per_class(data["t2"], out)
    plot_confusion_grid(data["t2"], "full", out)
    plot_confusion_grid(data["t2"], "pitch", out)
    plot_confusion_grid(data["t2"], "full", out, normalized=True)
    plot_summary(data["t1_rows"], data["t2_rows"], out)

    write_results_md(data, out)
    write_readme(out)
    print(f"Selesai: {out}")


if __name__ == "__main__":
    main()
