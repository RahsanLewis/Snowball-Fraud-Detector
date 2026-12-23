"""Plots shared by the model notebooks."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_recall_curve

from fraud_detector.evaluation import PRECISION_FLOOR
from fraud_detector.features import PERSONAL_FEATURES

LEGIT_COLOR, FRAUD_COLOR = "#4c72b0", "#c44e52"
WITH_HOUR_COLOR, DATE_ONLY_COLOR = "#4c72b0", "#dd8452"
PERSONAL_COLOR, BASE_COLOR = "#55a868", "#8c8c8c"


def precision_recall_curves(y_test, test_scores: dict, results: pd.DataFrame, thresholds: dict, colors: dict,
                            linestyles: dict | None = None, floor_linestyle: str = "--") -> None:
    """One test precision-recall curve per model, with a dot at each model's chosen threshold."""
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for name in test_scores:
        precision, recall, _ = precision_recall_curve(y_test, test_scores[name])
        ax.plot(recall, precision, color=colors[name], linewidth=2,
                linestyle=linestyles[name] if linestyles else "-",
                label=f"{name} (PR AUC {results.loc[name, 'PR AUC']:.3f})")
        if thresholds[name] is not None:
            ax.scatter(results.loc[name, "recall @ floor"], results.loc[name, "precision @ floor"],
                       color=colors[name], edgecolor="black", zorder=3, s=70)
    ax.axhline(PRECISION_FLOOR, color="grey", linestyle=floor_linestyle, linewidth=1, label="90% precision floor")
    ax.set(xlabel="recall", ylabel="precision", xlim=(0, 1), ylim=(0, 1.02),
           title="Precision-recall on the test file (dots: chosen thresholds)")
    ax.legend(loc="lower left")
    plt.show()


def confusion_matrices(y_test, test_scores: dict, thresholds: dict, names: list[str]) -> None:
    """Test confusion matrix of each named model at its chosen threshold."""
    fig, axes = plt.subplots(1, len(names), figsize=(11, 4))
    for ax, name in zip(axes, names):
        if thresholds[name] is None:
            ax.set_title(f"{name}: no threshold reaches the floor")
            ax.axis("off")
            continue
        matrix = confusion_matrix(y_test, test_scores[name] >= thresholds[name])
        sns.heatmap(matrix, annot=True, fmt=",d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["not flagged", "flagged"], yticklabels=["legitimate", "fraud"])
        ax.set(title=f"{name} (threshold {thresholds[name]:.3f})", xlabel="model", ylabel="actual")
    plt.tight_layout()
    plt.show()


def gain_shares(gains: dict, titles: dict, figsize: tuple, colors: dict | None = None) -> None:
    """One bar chart of gain share per model, smallest bar first.

    Without ``colors`` (model name to colour), personal layer features are green and base model features grey.
    """
    fig, axes = plt.subplots(1, len(gains), figsize=figsize)
    for ax, name in zip(axes, gains):
        ordered = gains[name].sort_values()
        by_layer = [PERSONAL_COLOR if feature in PERSONAL_FEATURES else BASE_COLOR for feature in ordered.index]
        ax.barh(ordered.index, ordered.values, color=colors[name] if colors else by_layer)
        ax.set(title=titles[name], xlabel="share of total gain")
    plt.tight_layout()
    plt.show()
