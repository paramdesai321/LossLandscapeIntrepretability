#!/usr/bin/env python3
"""Plot center accuracy and Hessian-perturbation prediction stability.

This script reads the CSV produced by run_prediction_stability.py and creates
a clean plot containing only:

1. Center accuracy of the unperturbed checkpoint model.
2. Local prediction stability under +/- top-Hessian weight perturbations.

No plot title is added so the figure can be placed directly into a paper.

Example:
    python3 plot_center_and_hessian_prediction_stability.py \
        --csv results/prediction_stability/adam/prediction_stability_epoch_summary.csv \
        --output results/prediction_stability/adam/prediction_stability_center_local.png
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot center accuracy and prediction stability under "
            "top-Hessian weight perturbations."
        )
    )
    parser.add_argument(
        "--csv",
        type=Path,
        required=True,
        help="prediction_stability_epoch_summary.csv produced by the experiment.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output PNG path. Defaults to the input CSV directory.",
    )
    parser.add_argument(
        "--label",
        default=None,
        help="Optional optimizer label shown in the legend, e.g. Adam.",
    )
    return parser.parse_args()


def load_summary(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"CSV file does not exist: {path}")

    with path.open("r", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")

        required = {
            "epoch",
            "center_accuracy",
            "local_prediction_stability",
        }
        missing = required.difference(reader.fieldnames)
        if missing:
            raise ValueError(
                f"CSV is missing required columns: {sorted(missing)}. "
                f"Found: {reader.fieldnames}"
            )

        rows = list(reader)

    if not rows:
        raise ValueError(f"CSV contains no data rows: {path}")

    epochs = np.asarray([int(row["epoch"]) for row in rows], dtype=float)
    center_accuracy = np.asarray(
        [float(row["center_accuracy"]) for row in rows], dtype=float
    )
    local_stability = np.asarray(
        [float(row["local_prediction_stability"]) for row in rows], dtype=float
    )

    order = np.argsort(epochs)
    return epochs[order], center_accuracy[order], local_stability[order]


def main() -> None:
    args = parse_args()
    epochs, center_accuracy, local_stability = load_summary(args.csv)

    output = args.output
    if output is None:
        output = args.csv.with_name("prediction_stability_center_local.png")
    output.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(7.0, 4.2))

    center_label = "Center accuracy"
    stability_label = "Local stability under $\\pm$ top-Hessian perturbations"
    if args.label:
        center_label += f" ({args.label})"
        stability_label += f" ({args.label})"

    axis.plot(
        epochs,
        center_accuracy,
        color="#6f6f6f",
        marker="o",
        linewidth=2.0,
        markersize=6,
        label=center_label,
    )
    axis.plot(
        epochs,
        local_stability,
        color="#2ca02c",
        marker="^",
        linewidth=2.0,
        markersize=7,
        label=stability_label,
    )

    axis.set_xlabel("Epoch")
    axis.set_ylabel("Fraction of unchanged/agreement predictions")
    axis.set_ylim(0.0, 1.05)
    axis.set_xticks(epochs)
    axis.grid(True, alpha=0.25)
    axis.legend(loc="lower left", frameon=True)

    # Deliberately no title: the paper caption identifies the optimizer and plot.
    figure.tight_layout()
    figure.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(figure)

    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
