"""Accuracy, support, and swap-gain plots for HiBaCaML experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from hibacaml.reporting.logger import log_progress  # noqa: E402


def _save_fig(fig, path: Path, dpi: int = 150, bbox_inches: str | None = "tight") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches=bbox_inches)
    plt.close(fig)


def plot_accuracy_forgetting(
    mean_seen_accuracy: Sequence[float],
    mean_forgetting: Sequence[float],
    output_path: Path,
    *,
    title: str = "Accuracy And Forgetting",
) -> None:
    """Plot mean seen accuracy and mean forgetting curves across task boundaries."""

    if not mean_seen_accuracy and not mean_forgetting:
        return

    count = max(len(mean_seen_accuracy), len(mean_forgetting))
    xs = list(range(count))

    fig, axes = plt.subplots(2, 1, figsize=(max(6, count + 2), 7), sharex=True)

    if mean_seen_accuracy:
        axes[0].plot(
            range(len(mean_seen_accuracy)),
            mean_seen_accuracy,
            marker="o",
            color="#1f77b4",
            linewidth=2,
        )
        axes[0].set_ylim(0.0, 1.05)
    axes[0].set_ylabel("Mean Seen Accuracy")
    axes[0].set_title(title)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    if mean_forgetting:
        axes[1].plot(
            range(len(mean_forgetting)),
            mean_forgetting,
            marker="s",
            color="#d62728",
            linewidth=2,
        )
        axes[1].set_ylim(bottom=min(-0.02, min(mean_forgetting) - 0.02))
    axes[1].set_ylabel("Mean Forgetting")
    axes[1].set_xlabel("Task Boundary")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels([f"T{idx}" for idx in xs])

    fig.tight_layout()
    _save_fig(fig, output_path)


def plot_support_table(
    support_sequence: Mapping[int, Sequence[int]],
    output_path: Path,
    *,
    title: str = "Chosen Support Sequence",
) -> None:
    """Render the chosen full-support sequence as a compact table."""

    if not support_sequence:
        return

    task_ids = sorted(support_sequence)
    rows = [
        [f"T{task_id}", ", ".join(str(col) for col in support_sequence[task_id])]
        for task_id in task_ids
    ]

    fig_height = max(2.5, 0.55 * len(rows) + 1.5)
    fig, ax = plt.subplots(figsize=(10, fig_height))
    ax.axis("off")
    ax.set_title(title, pad=12)
    table = ax.table(
        cellText=rows,
        colLabels=["Task", "Full Support"],
        cellLoc="left",
        colLoc="left",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.4)
    for (row, col), cell in table.get_celld().items():
        cell.set_linewidth(0.6)
        if row == 0:
            cell.set_facecolor("#e8eef8")
            cell.set_text_props(weight="bold")

    fig.tight_layout()
    _save_fig(fig, output_path)


def plot_swap_gains(
    best_swap_gains: Mapping[int, float],
    output_path: Path,
    *,
    title: str = "Best One-Swap Gain By Task",
) -> None:
    """Plot the best accepted one-swap gain per task."""

    if not best_swap_gains:
        return

    task_ids = sorted(best_swap_gains)
    values = [best_swap_gains[task_id] for task_id in task_ids]
    colors = ["#2ca02c" if value > 0.0 else "#b0b0b0" for value in values]

    fig, ax = plt.subplots(figsize=(max(6, len(task_ids) * 1.4), 4.5))
    bars = ax.bar([f"T{task_id}" for task_id in task_ids], values, color=colors, edgecolor="black", linewidth=0.6)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.8)
    ax.set_ylabel("Best Gain")
    ax.set_title(title)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            value + 0.005,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    _save_fig(fig, output_path)


def _epoch_series(records: Sequence[Mapping], split: str, metric: str):
    return [record[f"{split}_metrics"].get(metric, np.nan) for record in records]


def plot_learning_curve(epoch_records: Sequence[Mapping], output_path: Path) -> None:
    """Plot fit/validation cross-entropy and accuracy against epoch."""
    epochs = [record["epoch"] for record in epoch_records]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, metric, label in (
        (axes[0], "cross_entropy", "Target-free CE"),
        (axes[1], "accuracy", "Target-free accuracy"),
    ):
        axis.plot(epochs, _epoch_series(epoch_records, "train", metric),
                  marker="o", label="fit")
        axis.plot(epochs, _epoch_series(epoch_records, "validation", metric),
                  marker="o", label="validation")
        axis.set(xlabel="epoch", ylabel=metric.replace("_", "-"), title=label)
        axis.legend()
    fig.tight_layout()
    _save_fig(fig, output_path, dpi=160, bbox_inches=None)


def plot_confusion_matrix(
    confusion_matrix,
    output_path: Path,
    *,
    title: str = "Official-test confusion",
) -> None:
    """Plot one target-by-prediction confusion matrix."""

    confusion = np.asarray(confusion_matrix)
    fig, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(confusion, cmap="Blues")
    axis.set(xlabel="predicted", ylabel="target", title=title)
    axis.set_xticks(range(confusion.shape[0]))
    axis.set_yticks(range(confusion.shape[0]))
    fig.colorbar(image, ax=axis)
    fig.tight_layout()
    _save_fig(fig, output_path, dpi=160, bbox_inches=None)


def plot_composer_usage(
    column_gate_mean,
    column_selection_fraction,
    output_path: Path,
) -> None:
    """Plot mean composer gate mass and selected fraction per column."""

    gate_mean = np.asarray(column_gate_mean)
    selection = np.asarray(column_selection_fraction)
    columns = np.arange(gate_mean.shape[0])
    fig, axis = plt.subplots(figsize=(11, 4))
    axis.bar(columns - 0.2, gate_mean, width=0.4, label="mean gate")
    axis.bar(columns + 0.2, selection, width=0.4, label="selected fraction")
    axis.set(xlabel="column", ylabel="fraction / mass", title="Composer use")
    axis.set_xticks(columns)
    axis.legend()
    fig.tight_layout()
    _save_fig(fig, output_path, dpi=160, bbox_inches=None)


def plot_static_run(epoch_records, test_metrics, plots_dir: Path) -> None:
    """Write the three figures of a static (one-task) run."""

    plot_learning_curve(epoch_records, plots_dir / "learning_curve.png")
    plot_confusion_matrix(
        test_metrics["confusion_matrix"],
        plots_dir / "test_confusion_matrix.png",
    )
    plot_composer_usage(
        test_metrics["column_gate_mean"],
        test_metrics["column_selection_fraction"],
        plots_dir / "composer_usage.png",
    )


def plot_sequential_run(results: Mapping, plots_dir: Path) -> None:
    """Generate accuracy, support, and swap-gain figures."""
    
    plots_dir.mkdir(parents=True, exist_ok=True)
    plot_accuracy_forgetting(
        results["mean_seen_accuracy"],
        results["mean_forgetting"],
        plots_dir / "accuracy_forgetting.png",
    )
    plot_support_table(
        results["support_sequence"],
        plots_dir / "chosen_support_table.png",
    )
    plot_swap_gains(
        results["best_swap_gains"],
        plots_dir / "one_swap_gains.png",
    )
    log_progress(f"plots saved to {plots_dir}", component="runner")
