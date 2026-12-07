"""Visualize Grad-CAM across training for the top sensitivity images.

By default, the images are selected from the completed IG weight-sensitivity
run using the same ranking as ``run_ig_epochs_top10.py``.  This lets the
Grad-CAM panels follow the exact same ten images across epochs 50--300.

The Grad-CAM computation is imported from
``run_grad_cam_weight_sensitivity_full.py`` so the target layer, normalization,
and hook-based implementation remain identical to the full sensitivity run.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from resnet56_ll import setup
from run_grad_cam_weight_sensitivity_full import (
    compute_grad_cam,
    prediction_info,
    resolve_gradcam_target_layer,
    unnormalize_cifar_image,
)


DEFAULT_EPOCHS = [50, 100, 150, 200, 250, 300]
DEFAULT_TOP_K = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Save center-checkpoint Grad-CAM visualizations for the top "
            "perturbation-sensitive images."
        )
    )
    parser.add_argument(
        "--experiment",
        default="adam",
        help="Experiment name used in checkpoint and output folder names.",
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
            "Sensitivity-result directory used to rank images. If omitted, "
            "the script searches the IG full-run directories."
        ),
    )
    parser.add_argument(
        "--selection-source",
        choices=["ig", "grad_cam"],
        default="ig",
        help=(
            "Method whose perturbation sensitivity ranks the images. The "
            "default IG selection keeps this directly comparable to the IG "
            "top-10 visualizations."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "PNG output directory. Defaults to "
            "plots/grad_cam/<experiment>_top10."
        ),
    )
    parser.add_argument(
        "--result-dir",
        default=None,
        help=(
            "Raw Grad-CAM output directory. Defaults to "
            "results/grad_cam/<experiment>_top10."
        ),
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
        help="Number of sensitivity-ranked images to visualize.",
    )
    return parser.parse_args()


def _read_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Could not find sensitivity summary: {path}")

    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def default_sensitivity_dir(
    experiment: str,
    selection_source: str,
) -> Path:
    """Find the most likely completed full-run directory."""

    if selection_source == "ig":
        candidates = [
            Path("results/ig_weight_sensitivity") / f"{experiment}_full",
            Path("results/ig_weight_sensitivity") / experiment,
        ]
    else:
        candidates = [
            Path("results/grad_cam_weight_sensitivity") / f"{experiment}_full",
            Path("results/grad_cam_weight_sensitivity") / experiment,
        ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    # Return the conventional path so the eventual error names the expected
    # location clearly.
    return candidates[0]


def selection_fields(selection_source: str) -> Tuple[str, str, str]:
    """Return summary field, fallback field, and human-readable label."""

    if selection_source == "ig":
        return (
            "mean_magnitude_cosine_distance",
            "magnitude_cosine_distance",
            "mean magnitude-map IG sensitivity",
        )

    return (
        "mean_grad_cam_sensitivity",
        "cosine_distance",
        "mean Grad-CAM sensitivity",
    )


def select_top_images(
    sensitivity_dir: Path,
    epochs: List[int],
    top_k: int,
    selection_source: str,
) -> List[Tuple[int, float, int]]:
    """Return ``(image_index, mean_sensitivity, record_count)`` tuples.

    ``per_image_summary.csv`` is preferred because it already averages the
    four perturbations for each image and plane.  The per-perturbation file is
    supported as a fallback for older runs.
    """

    summary_path = sensitivity_dir / "per_image_summary.csv"
    preferred_field, fallback_field, metric_label = selection_fields(
        selection_source
    )

    if summary_path.exists():
        value_field = preferred_field
        rows = _read_rows(summary_path)
    else:
        summary_path = sensitivity_dir / "per_perturbation_metrics.csv"
        value_field = fallback_field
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
            f"No usable {metric_label} rows found in {summary_path} "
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
    selection_source: str,
) -> None:
    if not selected:
        raise RuntimeError("No images were selected for Grad-CAM visualization.")

    rows = []
    for rank, (image_index, score, count) in enumerate(selected, start=1):
        rows.append(
            {
                "rank": rank,
                "image_index": image_index,
                "mean_selection_sensitivity": score,
                "num_summary_records": count,
            }
        )

    payload = {
        "epochs_used_for_ranking": epochs,
        "selection_source": selection_source,
        "selection_metric": selection_fields(selection_source)[0],
        "images": rows,
    }

    for directory in (result_dir, output_dir):
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "selected_top10_images.json").open(
            "w", encoding="utf-8"
        ) as handle:
            json.dump(payload, handle, indent=2)

    with (result_dir / "selected_top10_images.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_grad_cam_figure(
    image: torch.Tensor,
    heatmap: np.ndarray,
    epoch: int,
    image_index: int,
    selection_rank: int,
    target: int,
    prediction: int,
    confidence: float,
    target_layer_name: str,
    save_path: Path,
) -> None:
    display_image = unnormalize_cifar_image(image)

    figure, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(display_image)
    axes[0].set_title(
        f"Input\nGT={target}, Pred={prediction}"
    )
    axes[0].axis("off")

    heatmap_image = axes[1].imshow(
        heatmap,
        cmap="jet",
        vmin=0.0,
        vmax=1.0,
    )
    axes[1].set_title("Grad-CAM heatmap")
    axes[1].axis("off")

    axes[2].imshow(display_image)
    axes[2].imshow(
        heatmap,
        cmap="jet",
        alpha=0.55,
        vmin=0.0,
        vmax=1.0,
    )
    axes[2].set_title("Grad-CAM overlay")
    axes[2].axis("off")

    figure.colorbar(
        heatmap_image,
        ax=axes.tolist(),
        shrink=0.8,
        label="Normalized Grad-CAM",
    )
    figure.suptitle(
        f"Grad-CAM — Epoch {epoch}\n"
        f"Image {image_index} | Sensitivity rank {selection_rank} | "
        f"Confidence {confidence:.3f}\n"
        f"Target layer: {target_layer_name}"
    )
    figure.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()

    if args.top_k <= 0:
        raise ValueError("--top-k must be positive.")

    epochs = list(args.epochs)
    checkpoint_dir = Path(
        args.checkpoint_dir or f"training/checkpoints/{args.experiment}"
    )
    sensitivity_dir = Path(
        args.sensitivity_dir
        or default_sensitivity_dir(args.experiment, args.selection_source)
    )
    output_dir = Path(
        args.output_dir
        or f"plots/grad_cam/{args.experiment}_top10"
    )
    result_dir = Path(
        args.result_dir
        or f"results/grad_cam/{args.experiment}_top10"
    )

    selected = select_top_images(
        sensitivity_dir=sensitivity_dir,
        epochs=epochs,
        top_k=args.top_k,
        selection_source=args.selection_source,
    )
    selected_indices = [item[0] for item in selected]
    selection_ranks = {
        image_index: rank
        for rank, (image_index, _score, _count) in enumerate(selected, start=1)
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    save_selection(
        result_dir,
        output_dir,
        selected,
        epochs,
        args.selection_source,
    )

    print("=" * 72)
    print("GRAD-CAM TRAINING-JOURNEY TOP-10 VISUALIZATION")
    print("=" * 72)
    print(f"Experiment:              {args.experiment}")
    print(f"Epochs:                  {epochs}")
    print(f"Selection source:        {args.selection_source}")
    print(f"Selection directory:     {sensitivity_dir}")
    print(f"Selection metric:        {selection_fields(args.selection_source)[2]}")
    print(f"Selected image indices:  {selected_indices}")
    print(f"PNG output:              {output_dir}")
    print(f"Raw Grad-CAM output:     {result_dir}")

    for rank, (image_index, score, count) in enumerate(selected, start=1):
        print(
            f"  rank {rank:02d}: image={image_index} | "
            f"mean_sensitivity={score:.8f} | records={count}"
        )

    fixed_target_layer_name: str | None = None

    for epoch in epochs:
        print("\n" + "=" * 60)
        print(f"GRAD-CAM — EPOCH {epoch}")
        print("=" * 60)

        checkpoint_path = checkpoint_dir / f"resnet56_epoch_{epoch}.pth"
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

        (
            model,
            _trainset,
            testset,
            _trainloader,
            _testloader,
            device,
        ) = setup(str(checkpoint_path))

        target_layer, target_layer_name = resolve_gradcam_target_layer(model)
        if fixed_target_layer_name is None:
            fixed_target_layer_name = target_layer_name
        elif target_layer_name != fixed_target_layer_name:
            raise RuntimeError(
                "Grad-CAM target layer changed across checkpoints: "
                f"{fixed_target_layer_name} -> {target_layer_name}"
            )

        epoch_output_dir = output_dir / f"epoch_{epoch:03d}"
        epoch_output_dir.mkdir(parents=True, exist_ok=True)

        for image_index in selected_indices:
            image, label = testset[image_index]
            target = int(label.item()) if isinstance(label, torch.Tensor) else int(label)

            heatmap = compute_grad_cam(
                model=model,
                target_layer=target_layer,
                image=image,
                target=target,
                device=device,
            )
            prediction_data = prediction_info(
                model=model,
                image=image,
                target=target,
                device=device,
            )

            selection_rank = selection_ranks[image_index]
            save_path = (
                epoch_output_dir
                / f"image_{image_index:05d}_grad_cam.png"
            )
            save_grad_cam_figure(
                image=image,
                heatmap=heatmap,
                epoch=epoch,
                image_index=image_index,
                selection_rank=selection_rank,
                target=target,
                prediction=int(prediction_data["prediction"]),
                confidence=float(prediction_data["confidence"]),
                target_layer_name=target_layer_name,
                save_path=save_path,
            )

            result_path = (
                result_dir
                / f"epoch_{epoch:03d}_image_{image_index:05d}.npz"
            )
            np.savez_compressed(
                result_path,
                heatmap=heatmap,
                target=target,
                prediction=prediction_data["prediction"],
                confidence=prediction_data["confidence"],
                target_probability=prediction_data["target_probability"],
                epoch=epoch,
                image_index=image_index,
                selection_rank=selection_rank,
                target_layer=target_layer_name,
                selection_source=args.selection_source,
            )

            print(
                f"  image={image_index} | rank={selection_rank} | "
                f"target={target} | pred={prediction_data['prediction']} | "
                f"saved={save_path}"
            )

    print("\n" + "=" * 60)
    print("GRAD-CAM TOP-10 VISUALIZATION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
