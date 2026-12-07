#!/usr/bin/env python3
"""Regenerate paper-sized Hessian/attribution plots from an existing CSV.

This script does not rerun the Hessian or attribution experiment.  It reads
the ``epoch_summary.csv`` written by
``run_hessian_top_eigenvector_sensitivity.py`` and regenerates the plots used
inside the compact 3x3 LaTeX figure.

The plots are deliberately generated near their final physical size.  This
prevents LaTeX from shrinking a large source figure and making its axes and
legend unreadable.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


METHOD_LABELS = {
    "ig": "IG",
    "gradcam": "Grad-CAM",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Regenerate compact publication plots from epoch_summary.csv."
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        required=True,
        help="epoch_summary.csv from run_hessian_top_eigenvector_sensitivity.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where the regenerated PNG files will be saved.",
    )
    parser.add_argument(
        "--method",
        choices=("ig", "gradcam", "both"),
        default="both",
        help="Which attribution plot(s) to regenerate.",
    )
    return parser.parse_args()


def load_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No rows found in {path}")

    required = {
        "method",
        "epoch",
        "lambda_max",
        "mean_sensitivity",
        "std_sensitivity",
    }
    missing = required.difference(rows[0])
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"{path} is missing columns: {missing_text}")
    return rows


def plot_method(
    output_dir: Path,
    rows: Sequence[Dict[str, str]],
    method: str,
) -> Path:
    method_rows = sorted(
        [row for row in rows if row["method"].lower() == method],
        key=lambda row: int(row["epoch"]),
    )
    if not method_rows:
        raise ValueError(f"No rows for method '{method}' were found in the CSV.")

    epochs = np.asarray([int(row["epoch"]) for row in method_rows])
    lambda_max = np.asarray(
        [float(row["lambda_max"]) for row in method_rows], dtype=float
    )
    sensitivity = np.asarray(
        [float(row["mean_sensitivity"]) for row in method_rows], dtype=float
    )
    sensitivity_std = np.asarray(
        [float(row["std_sensitivity"]) for row in method_rows], dtype=float
    )

    display_name = METHOD_LABELS.get(method, method.upper())

    # This is approximately the final width of one cell in the paper's
    # figure.  The larger fonts therefore survive LaTeX's minimal scaling.
    figure, left_axis = plt.subplots(figsize=(2.45, 1.95))
    right_axis = left_axis.twinx()

    right_axis.set_zorder(1)
    left_axis.set_zorder(2)
    left_axis.patch.set_visible(False)

    right_axis.errorbar(
        epochs,
        sensitivity,
        yerr=sensitivity_std,
        marker="s",
        linewidth=1.6,
        markersize=4.0,
        capsize=2.5,
        color="tab:orange",
        label=f"{display_name} sensitivity",
        zorder=3,
    )
    left_axis.plot(
        epochs,
        lambda_max,
        marker="o",
        linewidth=1.6,
        markersize=4.0,
        color="tab:blue",
        markeredgecolor="white",
        markeredgewidth=0.7,
        zorder=5,
        label=r"Hessian $lambda_{max}$",
    )

    # The surrounding composite figure already identifies the method and
    # optimizer.  Short axis labels preserve readability at two-column size.
    left_axis.set_xlabel("Epoch", fontsize=10.0, labelpad=1.5)
    left_axis.set_ylabel(r"$lambda_{max}$", fontsize=10.0, labelpad=1.5)
    right_axis.set_ylabel("Sensitivity", fontsize=10.0, labelpad=1.5)
    left_axis.set_xticks(epochs)
    left_axis.tick_params(
        axis="both", which="major", labelsize=8.5, length=2.5, width=0.75
    )
    right_axis.tick_params(
        axis="y", which="major", labelsize=8.5, length=2.5, width=0.75
    )
    left_axis.yaxis.label.set_color("tab:blue")
    right_axis.yaxis.label.set_color("tab:orange")
    left_axis.tick_params(axis="y", colors="tab:blue")
    right_axis.tick_params(axis="y", colors="tab:orange")
    left_axis.grid(True, alpha=0.25, linewidth=0.7)

    left_handles, left_labels = left_axis.get_legend_handles_labels()
    right_handles, right_labels = right_axis.get_legend_handles_labels()
    left_axis.legend(
        left_handles + right_handles,
        left_labels + right_labels,
        loc="upper left",
        fontsize=7.8,
        frameon=True,
        framealpha=0.9,
        borderpad=0.25,
        labelspacing=0.2,
        handlelength=1.2,
        handletextpad=0.35,
        markerscale=0.85,
    )

    figure.subplots_adjust(left=0.18, right=0.82, bottom=0.24, top=0.97)
    output = output_dir / f"lambda_max_vs_{method}_sensitivity_unnormalized.png"
    figure.savefig(output, dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)
    return output


def main() -> None:
    args = parse_args()
    rows = load_rows(args.summary_csv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    methods = ["ig", "gradcam"] if args.method == "both" else [args.method]
    for method in methods:
        output = plot_method(args.output_dir, rows, method)
        print(f"Saved: {output}")


if __name__ == "__main__":
    main()
