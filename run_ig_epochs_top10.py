"""Visualize IG across training for the most perturbation-sensitive images.

The top images are selected from the completed multi-plane weight-sensitivity
run.  By default, an image's score is its mean magnitude-map IG sensitivity
averaged across all requested epochs and planes.  The same fixed images are
then visualized at every checkpoint.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from integrated_gradients import visualize_ig
from resnet56_ll import setup


DEFAULT_EPOCHS = [50, 100, 150, 200, 250, 300]
DEFAULT_TOP_K = 10
DEFAULT_N_STEPS = 50


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Save center-checkpoint IG visualizations for the top images "
            "from a multi-plane perturbation experiment."
        )
    )
    parser.add_argument(
        "--experiment",
        default="adam",
        help="Experiment name used in output folder names.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        default=None,
        help=(
            "Checkpoint directory. Defaults to "
            "training/checkpoints/<experiment>."
        ),
    )
    parser.add_argument(
        "--sensitivity-dir",
        default=None,
        help=(
            "Completed perturbation-result directory. Defaults to "
            "results/ig_weight_sensitivity/<experiment>_full."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="PNG output directory. Defaults to plots/integrated_gradients/<experiment>_top10.",
    )
    parser.add_argument(
        "--result-dir",
        default=None,
        help="Raw IG output directory. Defaults to results/integrated_gradients/<experiment>_top10.",
    )
    parser.add_argument(
        "--epochs",
        nargs="+",
        type=int,
        default=DEFAULT_EPOCHS,
        help="Checkpoints to visualize.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Number of perturbation-sensitive images to visualize.",
    )
    parser.add_argument(
        "--n-steps",
        type=int,
        default=DEFAULT_N_STEPS,
        help="Integrated Gradients integration steps.",
    )
    return parser.parse_args()


def _read_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Could not find sensitivity summary: {path}")
    with path.open("r", newline="") as handle:
        return list(csv.DictReader(handle))


def select_top_images(
    sensitivity_dir: Path,
    epochs: List[int],
    top_k: int,
) -> List[Tuple[int, float, int]]:
    """Return (image_index, mean_sensitivity, number_of_records).

    The preferred summary is per_image_summary.csv, where each row already
    averages the four perturbations for one image and plane.  A fallback to
    per_perturbation_metrics.csv is included for older experiment outputs.
    """

    summary_path = sensitivity_dir / "per_image_summary.csv"
    value_field = "mean_magnitude_cosine_distance"
    rows: List[Dict[str, str]]

    if summary_path.exists():
        rows = _read_rows(summary_path)
    else:
        summary_path = sensitivity_dir / "per_perturbation_metrics.csv"
        value_field = "magnitude_cosine_distance"
        rows = _read_rows(summary_path)

    allowed_epochs = set(epochs)
    scores: Dict[int, List[float]] = defaultdict(list)

    for row in rows:
        try:
            epoch = int(row["epoch"])
            image_index = int(row["image_index"])
            value = float(row[value_field])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"Malformed row in {summary_path}: {row}"
            ) from error

        if epoch in allowed_epochs and np.isfinite(value):
            scores[image_index].append(value)

    if not scores:
        raise RuntimeError(
            f"No usable image sensitivity rows found in {summary_path} "
            f"for epochs {epochs}."
        )

    ranked = sorted(
        (
            image_index,
            float(np.mean(values)),
            len(values),
        )
        for image_index, values in scores.items()
    )
    ranked.sort(key=lambda item: (-item[1], item[0]))
    return ranked[:top_k]


def save_selection(
    result_dir: Path,
    output_dir: Path,
    selected: List[Tuple[int, float, int]],
    epochs: List[int],
) -> None:
    rows = [
        {
            "rank": rank,
            "image_index": image_index,
            "mean_ig_sensitivity": score,
            "num_summary_records": count,
        }
        for rank, (image_index, score, count) in enumerate(selected, start=1)
    ]

    for directory in (result_dir, output_dir):
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "selected_top10_images.json").open("w") as handle:
            json.dump(
                {
                    "epochs_used_for_ranking": epochs,
                    "selection_metric": "mean_magnitude_cosine_distance",
                    "images": rows,
                },
                handle,
                indent=2,
            )

    with (result_dir / "selected_top10_images.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    epochs = list(args.epochs)

    checkpoint_dir = Path(args.checkpoint_dir or f"training/checkpoints/{args.experiment}")
    sensitivity_dir = Path(
        args.sensitivity_dir
        or f"results/ig_weight_sensitivity/{args.experiment}_full"
    )
    output_dir = Path(
        args.output_dir
        or f"plots/integrated_gradients/{args.experiment}_top10"
    )
    result_dir = Path(
        args.result_dir
        or f"results/integrated_gradients/{args.experiment}_top10"
    )

    selected = select_top_images(
        sensitivity_dir=sensitivity_dir,
        epochs=epochs,
        top_k=args.top_k,
    )
    selected_indices = [item[0] for item in selected]

    output_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    save_selection(result_dir, output_dir, selected, epochs)

    print("=" * 72)
    print("IG TRAINING-JOURNEY VISUALIZATION")
    print("=" * 72)
    print(f"Experiment:              {args.experiment}")
    print(f"Epochs:                  {epochs}")
    print(f"Selection source:        {sensitivity_dir}")
    print("Selection metric:        mean magnitude-map IG sensitivity")
    print(f"Selected image indices:  {selected_indices}")
    print(f"PNG output:              {output_dir}")
    print(f"Raw IG output:           {result_dir}")

    for rank, (image_index, score, count) in enumerate(selected, start=1):
        print(
            f"  rank {rank:02d}: image={image_index} | "
            f"mean_sensitivity={score:.8f} | records={count}"
        )

    for epoch in epochs:
        print("\n" + "=" * 60)
        print(f"INTEGRATED GRADIENTS — EPOCH {epoch}")
        print("=" * 60)

        checkpoint_path = checkpoint_dir / f"resnet56_epoch_{epoch}.pth"
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

        (
            model,
            trainset,
            testset,
            trainloader,
            testloader,
            device,
        ) = setup(str(checkpoint_path))

        epoch_output_dir = output_dir / f"epoch_{epoch:03d}"
        epoch_output_dir.mkdir(parents=True, exist_ok=True)

        for image_index in selected_indices:
            image, label = testset[image_index]
            label_int = int(label)

            print(
                f"Epoch {epoch} | image={image_index} | "
                f"target={label_int}"
            )

            save_path = epoch_output_dir / f"image_{image_index:05d}_ig.png"

            result = visualize_ig(
                model=model,
                image=image,
                label=label,
                device=device,
                n_steps=args.n_steps,
                use_abs=True,
                save_path=str(save_path),
                title=(
                    f"Integrated Gradients — Epoch {epoch}\n"
                    f"Image {image_index} | Sensitivity rank "
                    f"{selected_indices.index(image_index) + 1}"
                ),
            )

            result_path = (
                result_dir
                / f"epoch_{epoch:03d}_image_{image_index:05d}.npz"
            )
            np.savez(
                result_path,
                heatmap=result["heatmap"],
                attributions=result["attributions"].numpy(),
                delta=result["delta"].numpy(),
                target=result["target"],
                prediction=result["prediction"],
                confidence=result["confidence"],
                epoch=epoch,
                image_index=image_index,
                selection_rank=selected_indices.index(image_index) + 1,
            )

            print(f"  Saved plot: {save_path}")
            print(f"  Saved data: {result_path}")

    print("\n" + "=" * 60)
    print("INTEGRATED GRADIENTS COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
