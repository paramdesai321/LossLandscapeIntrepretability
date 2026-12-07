#!/usr/bin/env python3
"""
Measure prediction stability during training and under weight perturbations.

This script is deliberately separate from the Hessian/attribution script.
The existing ``run_hessian_top_eigenvector_sensitivity.py`` already measures
whether a prediction survives a perturbation at one checkpoint.  This script
adds the other comparison needed for the proposed story:

    Do the predictions stop changing across checkpoints while the center
    explanations continue to drift across checkpoints?

For every requested checkpoint, the script computes:

1. Center predictions from the unperturbed checkpoint.
2. Predictions after the same +/- epsilon * ||theta|| * v_1 perturbations
   used by the full-Hessian experiment.  The top Hessian eigenvectors are
   loaded from a previous run; the Hessian is not recomputed here.
3. Agreement of center predictions with the previous checkpoint, the first
   checkpoint, and a reference checkpoint (the final requested epoch by
   default).
4. Optional center-attribution drift between consecutive checkpoints and
   from the first checkpoint, for IG, Grad-CAM, or both.

The two kinds of prediction stability must not be mixed:

    local_prediction_stability
        P(pred(theta +/- delta*v_1) == pred(theta)) at one checkpoint.

    epoch_to_epoch_prediction_agreement
        P(pred(theta_e) == pred(theta_{e-1})) across checkpoints.

The first is a weight-perturbation experiment.  The second is a training-
trajectory experiment.  Attribution drift is also a training-trajectory
quantity: it compares the unperturbed explanation at two checkpoints.

The script assumes the same project conventions as the Hessian script:

  - CIFAR-10 normalized with the project's fixed mean and standard deviation;
  - ResNet-56 with ``ResNet(num_classes=10, n=9)``;
  - fixed test images and ground-truth targets;
  - model.eval(), so BatchNorm uses checkpoint running statistics;
  - top Hessian eigenvectors saved by
    ``run_hessian_top_eigenvector_sensitivity.py``.

Example: prediction stability plus Grad-CAM drift for Adam

    python3 run_prediction_stability.py \
        --checkpoint-dir training/checkpoints/adam \
        --hessian-results-dir \
            results/hessian_attribution_sensitivity/adam_gradcam_full \
        --output-dir results/prediction_stability/adam_gradcam \
        --epochs 100 150 200 250 300 \
        --method gradcam \
        --images-per-class 10 \
        --epsilon 0.04 \
        --device mps

Run ``--method ig`` separately for Integrated Gradients.  Use
``--method both`` if you want both methods in one run.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms

from resnet56 import ResNet


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


# =============================================================================
# Configuration and reproducibility
# =============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Measure local weight-perturbation prediction stability and "
            "epoch-to-epoch prediction/explanation drift."
        )
    )

    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("training/checkpoints/adam"),
        help="Directory containing the ResNet-56 checkpoints.",
    )
    parser.add_argument(
        "--hessian-results-dir",
        type=Path,
        required=False,
        default=None,
        help=(
            "Output directory from run_hessian_top_eigenvector_sensitivity.py. "
            "It must contain top_hessian_eigenvectors.npy and "
            "top_hessian_eigenvector_epochs.npy unless "
            "--skip-local-perturbations is used."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/prediction_stability"),
        help="Directory for CSV, JSON, and PNG outputs.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("./data"),
        help="Directory containing or receiving CIFAR-10.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        nargs="+",
        default=[100, 150, 200, 250, 300],
        help="Checkpoint epochs to analyze in chronological order.",
    )
    parser.add_argument(
        "--reference-epoch",
        type=int,
        default=None,
        help=(
            "Epoch used for reference-agreement curves. Defaults to the "
            "largest requested epoch."
        ),
    )

    parser.add_argument(
        "--attribution-indices-file",
        type=Path,
        default=None,
        help=(
            "JSON or NPY file with fixed CIFAR-10 test indices. If omitted, "
            "the script reuses attribution_indices.json from the Hessian "
            "results directory when available."
        ),
    )
    parser.add_argument(
        "--images-per-class",
        type=int,
        default=10,
        help="Fallback number of balanced test images per class.",
    )

    parser.add_argument(
        "--method",
        choices=("none", "ig", "gradcam", "both"),
        default="none",
        help=(
            "Compute center-attribution drift with this method. Use none "
            "for prediction-only analysis."
        ),
    )
    parser.add_argument(
        "--ig-steps",
        type=int,
        default=50,
        help="Integrated Gradients integration steps.",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.04,
        help=(
            "Relative radius for top-eigenvector perturbations: "
            "delta = epsilon * ||theta||_2 * v_1."
        ),
    )
    parser.add_argument(
        "--skip-local-perturbations",
        action="store_true",
        help=(
            "Only run center-prediction/attribution trajectory analysis. "
            "This does not test weight-perturbation stability."
        ),
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="cpu",
        help="Computation device.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed used for deterministic fallback choices.",
    )

    return parser.parse_args()


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is unavailable.")
    if requested == "mps":
        if not hasattr(torch.backends, "mps") or not torch.backends.mps.is_available():
            raise RuntimeError("--device mps was requested, but MPS is unavailable.")
    return torch.device(requested)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# =============================================================================
# Data and checkpoints
# =============================================================================


def make_cifar10_test_set(args: argparse.Namespace):
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    return torchvision.datasets.CIFAR10(
        root=str(args.data_root),
        train=False,
        download=True,
        transform=transform,
    )


def load_indices_file(path: Path) -> List[int]:
    if not path.is_file():
        raise FileNotFoundError(f"Index file does not exist: {path}")

    if path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as handle:
            values = json.load(handle)
    else:
        values = np.load(path, allow_pickle=False).tolist()

    indices = [int(value) for value in values]
    if not indices:
        raise ValueError(f"Index file is empty: {path}")
    return indices


def select_balanced_test_indices(test_set, images_per_class: int) -> List[int]:
    if images_per_class <= 0:
        raise ValueError("--images-per-class must be positive.")

    selected: List[int] = []
    counts = {class_id: 0 for class_id in range(10)}
    for index in range(len(test_set)):
        _, label = test_set[index]
        label = int(label)
        if counts[label] < images_per_class:
            selected.append(index)
            counts[label] += 1
        if all(count == images_per_class for count in counts.values()):
            break

    if not all(count == images_per_class for count in counts.values()):
        raise RuntimeError(f"Could not build a balanced subset: {counts}")
    return selected


def choose_attribution_indices(
    args: argparse.Namespace,
    test_set,
) -> Tuple[List[int], str]:
    if args.attribution_indices_file is not None:
        indices = load_indices_file(args.attribution_indices_file)
        source = str(args.attribution_indices_file)
    else:
        candidates: List[Path] = []
        if args.hessian_results_dir is not None:
            candidates.append(args.hessian_results_dir / "attribution_indices.json")
        candidates.append(args.output_dir / "attribution_indices.json")

        existing = next((path for path in candidates if path.is_file()), None)
        if existing is not None:
            indices = load_indices_file(existing)
            source = str(existing)
        else:
            indices = select_balanced_test_indices(test_set, args.images_per_class)
            source = "deterministic first examples per class"

    if min(indices) < 0 or max(indices) >= len(test_set):
        raise IndexError("An attribution index is outside the CIFAR-10 test set.")
    return indices, source


def checkpoint_path(checkpoint_dir: Path, epoch: int) -> Path:
    candidates = [
        checkpoint_dir / f"resnet56_epoch_{epoch}.pth",
        checkpoint_dir / f"epoch_{epoch}.pth",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not find checkpoint for epoch {epoch}. Tried: "
        + ", ".join(str(path) for path in candidates)
    )


def load_checkpoint(
    model: torch.nn.Module,
    path: Path,
    device: torch.device,
) -> None:
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    if state_dict and all(key.startswith("module.") for key in state_dict):
        state_dict = {
            key[len("module."):]: value for key, value in state_dict.items()
        }

    model.load_state_dict(state_dict, strict=True)
    model.eval()


def clone_state_dict(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {
        key: value.detach().clone() for key, value in model.state_dict().items()
    }


def model_parameter_vector(
    parameters: Sequence[torch.nn.Parameter],
) -> torch.Tensor:
    return torch.cat([parameter.detach().reshape(-1) for parameter in parameters])


@torch.no_grad()
def set_parameter_vector(
    parameters: Sequence[torch.nn.Parameter],
    vector: torch.Tensor,
) -> None:
    offset = 0
    for parameter in parameters:
        count = parameter.numel()
        parameter.copy_(vector[offset:offset + count].view_as(parameter))
        offset += count
    if offset != vector.numel():
        raise ValueError("Parameter vector length does not match the model.")


def restore_state(
    model: torch.nn.Module,
    state: Mapping[str, torch.Tensor],
) -> None:
    model.load_state_dict(state, strict=True)
    model.eval()


# =============================================================================
# Hessian eigenvectors and prediction calculations
# =============================================================================


def load_top_eigenvectors(
    results_dir: Path,
    requested_epochs: Sequence[int],
) -> Dict[int, np.ndarray]:
    if not results_dir.is_dir():
        raise FileNotFoundError(f"Hessian results directory does not exist: {results_dir}")

    vector_path = results_dir / "top_hessian_eigenvectors.npy"
    epoch_path = results_dir / "top_hessian_eigenvector_epochs.npy"
    if not vector_path.is_file() or not epoch_path.is_file():
        raise FileNotFoundError(
            "The Hessian results directory must contain:\n"
            f"  {vector_path}\n"
            f"  {epoch_path}"
        )

    vectors = np.asarray(np.load(vector_path), dtype=np.float32)
    epochs = np.asarray(np.load(epoch_path), dtype=np.int64).reshape(-1)
    if vectors.ndim != 2 or vectors.shape[0] != epochs.size:
        raise ValueError(
            "Hessian eigenvector array and epoch array have incompatible shapes: "
            f"{vectors.shape} versus {epochs.shape}"
        )

    available = {int(epoch): vectors[row] for row, epoch in enumerate(epochs)}
    missing = sorted(set(int(epoch) for epoch in requested_epochs) - set(available))
    if missing:
        raise KeyError(
            f"Hessian results do not contain top eigenvectors for epochs: {missing}. "
            f"Available epochs: {sorted(available)}"
        )
    return {int(epoch): available[int(epoch)] for epoch in requested_epochs}


def load_hessian_epoch_metadata(
    results_dir: Path | None,
    requested_epochs: Sequence[int],
) -> Dict[int, Dict[str, float]]:
    """Load lambda_max metadata when the previous run wrote epoch_summary.csv.

    The prediction experiment does not recompute the Hessian.  These values
    are copied only as provenance fields so the prediction rows can be joined
    directly with the sharpness results.  If the file is absent, the
    prediction experiment still runs and the fields remain NaN.
    """

    empty = {
        int(epoch): {
            "lambda_max": float("nan"),
            "rayleigh_quotient": float("nan"),
            "eigenvector_relative_residual": float("nan"),
        }
        for epoch in requested_epochs
    }
    if results_dir is None:
        return empty

    summary_path = results_dir / "epoch_summary.csv"
    if not summary_path.is_file():
        return empty

    metadata = dict(empty)
    with summary_path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                epoch = int(row["epoch"])
            except (KeyError, TypeError, ValueError):
                continue
            if epoch not in metadata:
                continue

            # With --method both, epoch_summary.csv can contain two rows for
            # one epoch.  The Hessian values are shared, so the first valid
            # row is sufficient.
            for key in (
                "lambda_max",
                "rayleigh_quotient",
                "eigenvector_relative_residual",
            ):
                try:
                    value = float(row[key])
                except (KeyError, TypeError, ValueError):
                    value = float("nan")
                if not np.isfinite(metadata[epoch][key]):
                    metadata[epoch][key] = value

    return metadata


@torch.no_grad()
def predict_batch(
    model: torch.nn.Module,
    images: torch.Tensor,
    targets: torch.Tensor,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    model.eval()
    logits = model(images.to(device))
    probabilities = torch.softmax(logits, dim=1)
    predictions = logits.argmax(dim=1)
    confidence = probabilities.gather(1, predictions[:, None]).squeeze(1)
    target_probability = probabilities.gather(1, targets.to(device)[:, None]).squeeze(1)

    return {
        "prediction": predictions.detach().cpu().numpy().astype(np.int64),
        "confidence": confidence.detach().cpu().numpy().astype(np.float64),
        "target_probability": target_probability.detach().cpu().numpy().astype(np.float64),
    }


def build_fixed_test_batch(
    test_set,
    indices: Sequence[int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    images: List[torch.Tensor] = []
    labels: List[int] = []
    for index in indices:
        image, label = test_set[int(index)]
        images.append(image)
        labels.append(int(label))
    return torch.stack(images), torch.tensor(labels, dtype=torch.long)


# =============================================================================
# Optional attribution drift
# =============================================================================


def safe_cosine(a: np.ndarray, b: np.ndarray) -> float:
    a_flat = np.asarray(a, dtype=np.float64).reshape(-1)
    b_flat = np.asarray(b, dtype=np.float64).reshape(-1)
    denominator = np.linalg.norm(a_flat) * np.linalg.norm(b_flat)
    if denominator <= 1e-15:
        return float("nan")
    return float(np.dot(a_flat, b_flat) / denominator)


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    a_flat = np.asarray(a, dtype=np.float64).reshape(-1)
    b_flat = np.asarray(b, dtype=np.float64).reshape(-1)
    if np.std(a_flat) <= 1e-15 or np.std(b_flat) <= 1e-15:
        return float("nan")
    return float(np.corrcoef(a_flat, b_flat)[0, 1])


def attribution_arrays(attribution: torch.Tensor) -> np.ndarray:
    signed = attribution.detach().cpu().float().squeeze(0).numpy()
    if signed.ndim != 3:
        raise ValueError(f"Expected [C,H,W] IG attribution, got {signed.shape}.")
    return np.abs(signed).sum(axis=0).astype(np.float32)


def compute_ig_map(
    model: torch.nn.Module,
    image: torch.Tensor,
    target: int,
    device: torch.device,
    steps: int,
) -> np.ndarray:
    try:
        from integrated_gradients import compute_integrated_gradients
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "IG was requested, but integrated_gradients.py could not be imported. "
            "Run this script from the project directory containing that helper."
        ) from exc

    attribution, _convergence_delta = compute_integrated_gradients(
        model=model,
        image=image,
        label=int(target),
        device=device,
        n_steps=steps,
    )
    return attribution_arrays(attribution)


def resolve_gradcam_layer(model: torch.nn.Module) -> torch.nn.Module:
    if hasattr(model, "stage3"):
        return model.stage3[-1].conv2
    if hasattr(model, "layer3"):
        return model.layer3[-1].conv2
    raise AttributeError(
        "Could not find the final convolution. Expected stage3[-1].conv2 "
        "or layer3[-1].conv2."
    )


def normalize_gradcam_map(array: np.ndarray) -> np.ndarray:
    result = np.maximum(np.asarray(array, dtype=np.float32), 0.0)
    maximum = float(np.max(result)) if result.size else 0.0
    return result / maximum if maximum > 1e-12 else np.zeros_like(result)


def compute_gradcam_map(
    model: torch.nn.Module,
    target_layer: torch.nn.Module,
    image: torch.Tensor,
    target: int,
    device: torch.device,
) -> np.ndarray:
    activations: Dict[str, torch.Tensor] = {}
    gradients: Dict[str, torch.Tensor] = {}

    def save_activations(_module, _inputs, output) -> None:
        activations["value"] = output[0] if isinstance(output, tuple) else output

    def save_gradients(_module, _grad_input, grad_output) -> None:
        if grad_output[0] is not None:
            gradients["value"] = grad_output[0]

    forward_handle = target_layer.register_forward_hook(save_activations)
    backward_handle = target_layer.register_full_backward_hook(save_gradients)
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        logits = model(image.unsqueeze(0).to(device))
        logits[0, int(target)].backward()

        if "value" not in activations or "value" not in gradients:
            raise RuntimeError("Grad-CAM hooks did not capture activation and gradient.")

        activation = activations["value"]
        gradient = gradients["value"]
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activation).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=image.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return normalize_gradcam_map(cam.detach().cpu().numpy()[0, 0])
    finally:
        forward_handle.remove()
        backward_handle.remove()
        model.zero_grad(set_to_none=True)


def compute_center_attributions(
    method: str,
    model: torch.nn.Module,
    target_layer: torch.nn.Module | None,
    images: torch.Tensor,
    targets: torch.Tensor,
    device: torch.device,
    ig_steps: int,
) -> np.ndarray:
    maps: List[np.ndarray] = []
    for image, target in zip(images, targets):
        if method == "ig":
            maps.append(compute_ig_map(model, image, int(target.item()), device, ig_steps))
        elif method == "gradcam":
            if target_layer is None:
                raise RuntimeError("Grad-CAM target layer was not initialized.")
            maps.append(
                compute_gradcam_map(
                    model,
                    target_layer,
                    image,
                    int(target.item()),
                    device,
                )
            )
        else:
            raise ValueError(f"Unknown attribution method: {method}")
    return np.stack(maps).astype(np.float32)


def nanmean(values: Sequence[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    valid = array[np.isfinite(array)]
    return float(np.mean(valid)) if valid.size else float("nan")


def nanstd(values: Sequence[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    valid = array[np.isfinite(array)]
    return float(np.std(valid, ddof=1)) if valid.size > 1 else float("nan")


def nanpercentile(values: Sequence[float], percentile: float) -> float:
    array = np.asarray(values, dtype=np.float64)
    valid = array[np.isfinite(array)]
    return float(np.percentile(valid, percentile)) if valid.size else float("nan")


def make_attribution_drift_rows(
    method: str,
    epochs: Sequence[int],
    indices: Sequence[int],
    targets: np.ndarray,
    maps_by_epoch: Mapping[int, np.ndarray],
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    per_image_rows: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []
    first_epoch = int(epochs[0])
    first_maps = maps_by_epoch[first_epoch]

    for position, epoch in enumerate(epochs):
        epoch = int(epoch)
        current_maps = maps_by_epoch[epoch]
        previous_maps = maps_by_epoch[int(epochs[position - 1])] if position > 0 else None

        drift_previous: List[float] = []
        drift_first: List[float] = []
        pearson_previous: List[float] = []

        for image_position, image_index in enumerate(indices):
            if previous_maps is None:
                current_to_previous = float("nan")
                previous_pearson = float("nan")
            else:
                current_to_previous = 1.0 - safe_cosine(
                    previous_maps[image_position], current_maps[image_position]
                )
                previous_pearson = safe_pearson(
                    previous_maps[image_position], current_maps[image_position]
                )

            current_to_first = 1.0 - safe_cosine(
                first_maps[image_position], current_maps[image_position]
            )
            drift_previous.append(current_to_previous)
            drift_first.append(current_to_first)
            pearson_previous.append(previous_pearson)
            per_image_rows.append(
                {
                    "method": method,
                    "epoch": epoch,
                    "image_index": int(image_index),
                    "target": int(targets[image_position]),
                    "drift_from_previous": current_to_previous,
                    "pearson_with_previous": previous_pearson,
                    "drift_from_first": current_to_first,
                }
            )

        summary_rows.append(
            {
                "method": method,
                "epoch": epoch,
                "num_images": len(indices),
                "mean_drift_from_previous": nanmean(drift_previous),
                "std_drift_from_previous": nanstd(drift_previous),
                "median_drift_from_previous": nanpercentile(drift_previous, 50),
                "p25_drift_from_previous": nanpercentile(drift_previous, 25),
                "p75_drift_from_previous": nanpercentile(drift_previous, 75),
                "mean_pearson_with_previous": nanmean(pearson_previous),
                "mean_drift_from_first": nanmean(drift_first),
                "std_drift_from_first": nanstd(drift_first),
                "median_drift_from_first": nanpercentile(drift_first, 50),
                "p25_drift_from_first": nanpercentile(drift_first, 25),
                "p75_drift_from_first": nanpercentile(drift_first, 75),
            }
        )

    return per_image_rows, summary_rows


# =============================================================================
# CSV and plot outputs
# =============================================================================


def write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        return
    fieldnames: List[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_prediction_plot(
    output_dir: Path,
    epochs: Sequence[int],
    summary_rows: Sequence[Mapping[str, object]],
    reference_epoch: int,
    local_enabled: bool,
) -> None:
    x = np.asarray(epochs, dtype=np.int64)
    by_epoch = {int(row["epoch"]): row for row in summary_rows}

    def values(key: str) -> np.ndarray:
        return np.asarray(
            [float(by_epoch[int(epoch)].get(key, np.nan)) for epoch in epochs],
            dtype=np.float64,
        )

    fig, axis = plt.subplots(figsize=(9, 5.5))
    axis.plot(
        x,
        values("center_accuracy"),
        marker="o",
        linewidth=2,
        color="tab:gray",
        label="Center accuracy",
    )
    axis.plot(
        x,
        values("agreement_to_previous"),
        marker="s",
        linewidth=2,
        color="tab:blue",
        label="Center agreement with previous epoch",
    )
    axis.plot(
        x,
        values("agreement_to_reference"),
        marker="D",
        linewidth=2,
        color="tab:purple",
        label=f"Center agreement with epoch {reference_epoch}",
    )
    if local_enabled:
        axis.plot(
            x,
            values("local_prediction_stability"),
            marker="^",
            linewidth=2,
            color="tab:green",
            label="Local stability under +/- top-Hessian perturbations",
        )

    axis.set_xlabel("Epoch")
    axis.set_ylabel("Fraction of unchanged/agreement predictions")
    axis.set_ylim(0.0, 1.02)
    axis.set_title("Prediction stability during training")
    axis.grid(True, alpha=0.3)
    axis.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "prediction_stability_summary.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_drift_plots(
    output_dir: Path,
    epochs: Sequence[int],
    prediction_summary: Sequence[Mapping[str, object]],
    drift_summary: Sequence[Mapping[str, object]],
    method: str,
) -> None:
    prediction_by_epoch = {int(row["epoch"]): row for row in prediction_summary}
    drift_by_epoch = {int(row["epoch"]): row for row in drift_summary}
    usable_epochs = [int(epoch) for epoch in epochs if int(epoch) != int(epochs[0])]

    if not usable_epochs:
        return

    x = np.asarray(usable_epochs, dtype=np.int64)
    prediction_flip = np.asarray(
        [
            1.0 - float(prediction_by_epoch[epoch]["agreement_to_previous"])
            for epoch in usable_epochs
        ],
        dtype=np.float64,
    )
    drift_mean = np.asarray(
        [float(drift_by_epoch[epoch]["mean_drift_from_previous"]) for epoch in usable_epochs],
        dtype=np.float64,
    )
    drift_std = np.asarray(
        [float(drift_by_epoch[epoch]["std_drift_from_previous"]) for epoch in usable_epochs],
        dtype=np.float64,
    )

    fig, axis = plt.subplots(figsize=(9, 5.5))
    axis.plot(
        x,
        prediction_flip,
        marker="o",
        linewidth=2,
        color="tab:blue",
        label="Prediction flip rate from previous epoch",
    )
    axis.errorbar(
        x,
        drift_mean,
        yerr=drift_std,
        marker="s",
        linewidth=2,
        capsize=4,
        color="tab:orange",
        label=f"{method.upper()} drift from previous epoch",
    )
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Change / disagreement")
    axis.set_ylim(bottom=0.0)
    axis.set_title(
        f"Prediction changes versus {method.upper()} explanation drift"
    )
    axis.grid(True, alpha=0.3)
    axis.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(
        output_dir / f"prediction_vs_{method}_epoch_drift.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    first_drift_mean = np.asarray(
        [float(drift_by_epoch[epoch]["mean_drift_from_first"]) for epoch in epochs],
        dtype=np.float64,
    )
    first_drift_std = np.asarray(
        [float(drift_by_epoch[epoch]["std_drift_from_first"]) for epoch in epochs],
        dtype=np.float64,
    )

    fig, axis = plt.subplots(figsize=(9, 5.5))
    axis.errorbar(
        np.asarray(epochs),
        first_drift_mean,
        yerr=first_drift_std,
        marker="s",
        linewidth=2,
        capsize=4,
        color="tab:orange",
        label=f"{method.upper()} drift from epoch {epochs[0]}",
    )
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Attribution cosine distance")
    axis.set_ylim(bottom=0.0)
    axis.set_title(f"{method.upper()} center-explanation drift during training")
    axis.grid(True, alpha=0.3)
    axis.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(
        output_dir / f"{method}_center_drift_from_first.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


# =============================================================================
# Main experiment
# =============================================================================


def main() -> None:
    args = parse_args()

    epochs = sorted(set(int(epoch) for epoch in args.epochs))
    if not epochs:
        raise ValueError("At least one epoch is required.")
    if args.reference_epoch is None:
        reference_epoch = epochs[-1]
    else:
        reference_epoch = int(args.reference_epoch)
        if reference_epoch not in epochs:
            raise ValueError("--reference-epoch must be one of --epochs.")

    if args.epsilon <= 0.0:
        raise ValueError("--epsilon must be positive.")
    if args.ig_steps <= 0:
        raise ValueError("--ig-steps must be positive.")

    local_enabled = not args.skip_local_perturbations
    if local_enabled and args.hessian_results_dir is None:
        raise ValueError(
            "--hessian-results-dir is required for local weight perturbations. "
            "Use --skip-local-perturbations only for center-trajectory analysis."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    device = choose_device(args.device)
    methods = [] if args.method == "none" else (
        ["ig", "gradcam"] if args.method == "both" else [args.method]
    )

    test_set = make_cifar10_test_set(args)
    indices, index_source = choose_attribution_indices(args, test_set)
    images, targets = build_fixed_test_batch(test_set, indices)

    eigenvectors: Dict[int, np.ndarray] = {}
    if local_enabled:
        eigenvectors = load_top_eigenvectors(args.hessian_results_dir, epochs)
    hessian_metadata = load_hessian_epoch_metadata(args.hessian_results_dir, epochs)

    model = ResNet(num_classes=10, n=9).to(device)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    target_layer = resolve_gradcam_layer(model) if "gradcam" in methods else None

    print(f"Using device: {device}")
    print(f"Checkpoints: {epochs}")
    print(f"Fixed test images: {len(indices)}")
    print(f"Attribution index source: {index_source}")
    print(f"Local weight perturbations: {local_enabled}")
    if local_enabled:
        print(f"Top-eigenvector source: {args.hessian_results_dir}")
        print(f"Relative perturbation radius: {args.epsilon}")
    print(f"Center attribution methods: {methods or ['none']}")

    center_predictions_by_epoch: Dict[int, np.ndarray] = {}
    center_prediction_rows: List[Dict[str, object]] = []
    local_prediction_rows: List[Dict[str, object]] = []
    attribution_maps: Dict[str, Dict[int, np.ndarray]] = {
        method: {} for method in methods
    }

    for epoch in epochs:
        path = checkpoint_path(args.checkpoint_dir, epoch)
        print(f"\nEpoch {epoch}: loading {path}")
        load_checkpoint(model, path, device)
        checkpoint_state = clone_state_dict(model)
        center_vector = model_parameter_vector(parameters)

        center_output = predict_batch(model, images, targets, device)
        center_predictions = center_output["prediction"]
        center_predictions_by_epoch[epoch] = center_predictions.copy()

        for position, image_index in enumerate(indices):
            center_prediction_rows.append(
                {
                    "epoch": int(epoch),
                    "image_index": int(image_index),
                    "target": int(targets[position].item()),
                    "center_prediction": int(center_predictions[position]),
                    "center_correct": int(
                        center_predictions[position] == targets[position].item()
                    ),
                    "center_confidence": float(center_output["confidence"][position]),
                    "center_target_probability": float(
                        center_output["target_probability"][position]
                    ),
                }
            )

        if local_enabled:
            raw_vector = torch.as_tensor(
                eigenvectors[epoch],
                device=device,
                dtype=center_vector.dtype,
            )
            if raw_vector.numel() != center_vector.numel():
                raise ValueError(
                    f"Top eigenvector for epoch {epoch} has {raw_vector.numel()} "
                    f"entries, but the model has {center_vector.numel()} parameters."
                )
            top_vector = raw_vector / torch.linalg.vector_norm(raw_vector)
            displacement_norm = args.epsilon * float(
                torch.linalg.vector_norm(center_vector).item()
            )
            displacement = displacement_norm * top_vector

            perturbation_outputs: Dict[str, Dict[str, np.ndarray]] = {}
            for direction, sign in (
                ("plus_top_eigenvector", 1.0),
                ("minus_top_eigenvector", -1.0),
            ):
                restore_state(model, checkpoint_state)
                set_parameter_vector(parameters, center_vector + sign * displacement)
                perturbation_outputs[direction] = predict_batch(
                    model,
                    images,
                    targets,
                    device,
                )

            restore_state(model, checkpoint_state)

            for direction, output in perturbation_outputs.items():
                for position, image_index in enumerate(indices):
                    perturbed_prediction = int(output["prediction"][position])
                    center_prediction = int(center_predictions[position])
                    local_prediction_rows.append(
                        {
                            "epoch": int(epoch),
                            "image_index": int(image_index),
                            "target": int(targets[position].item()),
                            "perturbation": direction,
                            "center_prediction": center_prediction,
                            "perturbed_prediction": perturbed_prediction,
                            "prediction_unchanged": int(
                                center_prediction == perturbed_prediction
                            ),
                            "center_correct": int(
                                center_prediction == targets[position].item()
                            ),
                            "perturbed_correct": int(
                                perturbed_prediction == targets[position].item()
                            ),
                            "center_target_probability": float(
                                center_output["target_probability"][position]
                            ),
                            "perturbed_target_probability": float(
                                output["target_probability"][position]
                            ),
                            "center_confidence": float(
                                center_output["confidence"][position]
                            ),
                            "perturbed_confidence": float(
                                output["confidence"][position]
                            ),
                            "epsilon": float(args.epsilon),
                            "parameter_norm": float(
                                torch.linalg.vector_norm(center_vector).item()
                            ),
                            "perturbation_norm": float(displacement_norm),
                        }
                    )

        if methods:
            restore_state(model, checkpoint_state)
            for method in methods:
                print(f"  computing center {method} maps...")
                attribution_maps[method][epoch] = compute_center_attributions(
                    method=method,
                    model=model,
                    target_layer=target_layer,
                    images=images,
                    targets=targets,
                    device=device,
                    ig_steps=args.ig_steps,
                )

        restore_state(model, checkpoint_state)
        center_accuracy = float(
            np.mean(center_predictions == targets.numpy())
        )
        print(f"  center accuracy: {center_accuracy:.4f}")
        if local_enabled:
            epoch_local = [
                row for row in local_prediction_rows if row["epoch"] == epoch
            ]
            print(
                "  local prediction stability: "
                f"{nanmean([float(row['prediction_unchanged']) for row in epoch_local]):.4f}"
            )

    # Add epoch-wise relationship fields to every center-prediction row.
    first_epoch = epochs[0]
    reference_predictions = center_predictions_by_epoch[reference_epoch]
    for row in center_prediction_rows:
        epoch = int(row["epoch"])
        position = indices.index(int(row["image_index"]))
        current_prediction = int(row["center_prediction"])
        if epoch == first_epoch:
            previous_prediction = None
        else:
            previous_epoch = max(candidate for candidate in epochs if candidate < epoch)
            previous_prediction = int(center_predictions_by_epoch[previous_epoch][position])

        row["prediction_agrees_with_previous"] = (
            float(current_prediction == previous_prediction)
            if previous_prediction is not None
            else float("nan")
        )
        row["prediction_agrees_with_first"] = float(
            current_prediction == center_predictions_by_epoch[first_epoch][position]
        )
        row["prediction_agrees_with_reference"] = float(
            current_prediction == reference_predictions[position]
        )

    prediction_summary_rows: List[Dict[str, object]] = []
    for epoch in epochs:
        epoch_center = center_predictions_by_epoch[epoch]
        center_accuracy = float(np.mean(epoch_center == targets.numpy()))
        if epoch == first_epoch:
            agreement_previous = float("nan")
        else:
            previous_epoch = max(candidate for candidate in epochs if candidate < epoch)
            agreement_previous = float(
                np.mean(epoch_center == center_predictions_by_epoch[previous_epoch])
            )
        agreement_first = float(
            np.mean(epoch_center == center_predictions_by_epoch[first_epoch])
        )
        agreement_reference = float(np.mean(epoch_center == reference_predictions))

        epoch_local_rows = [
            row for row in local_prediction_rows if int(row["epoch"]) == epoch
        ]
        if epoch_local_rows:
            local_stability = nanmean(
                [float(row["prediction_unchanged"]) for row in epoch_local_rows]
            )
            local_flip_rate = 1.0 - local_stability
            plus_stability = nanmean(
                [
                    float(row["prediction_unchanged"])
                    for row in epoch_local_rows
                    if row["perturbation"] == "plus_top_eigenvector"
                ]
            )
            minus_stability = nanmean(
                [
                    float(row["prediction_unchanged"])
                    for row in epoch_local_rows
                    if row["perturbation"] == "minus_top_eigenvector"
                ]
            )
        else:
            local_stability = float("nan")
            local_flip_rate = float("nan")
            plus_stability = float("nan")
            minus_stability = float("nan")

        prediction_summary_rows.append(
            {
                "epoch": int(epoch),
                "num_images": len(indices),
                "lambda_max": hessian_metadata[epoch]["lambda_max"],
                "rayleigh_quotient": hessian_metadata[epoch]["rayleigh_quotient"],
                "eigenvector_relative_residual": hessian_metadata[epoch][
                    "eigenvector_relative_residual"
                ],
                "center_accuracy": center_accuracy,
                "agreement_to_previous": agreement_previous,
                "agreement_to_first": agreement_first,
                "reference_epoch": int(reference_epoch),
                "agreement_to_reference": agreement_reference,
                "local_prediction_stability": local_stability,
                "local_prediction_flip_rate": local_flip_rate,
                "plus_prediction_stability": plus_stability,
                "minus_prediction_stability": minus_stability,
            }
        )

    attribution_drift_rows: List[Dict[str, object]] = []
    attribution_summary_rows: List[Dict[str, object]] = []
    for method in methods:
        method_per_image, method_summary = make_attribution_drift_rows(
            method=method,
            epochs=epochs,
            indices=indices,
            targets=targets.numpy(),
            maps_by_epoch=attribution_maps[method],
        )
        attribution_drift_rows.extend(method_per_image)
        attribution_summary_rows.extend(method_summary)
        save_drift_plots(
            output_dir=args.output_dir,
            epochs=epochs,
            prediction_summary=prediction_summary_rows,
            drift_summary=method_summary,
            method=method,
        )

    write_csv(args.output_dir / "center_predictions.csv", center_prediction_rows)
    write_csv(
        args.output_dir / "local_perturbation_predictions.csv",
        local_prediction_rows,
    )
    write_csv(
        args.output_dir / "prediction_stability_epoch_summary.csv",
        prediction_summary_rows,
    )
    if attribution_drift_rows:
        write_csv(
            args.output_dir / "attribution_drift_per_image.csv",
            attribution_drift_rows,
        )
        write_csv(
            args.output_dir / "attribution_drift_summary.csv",
            attribution_summary_rows,
        )

    save_prediction_plot(
        output_dir=args.output_dir,
        epochs=epochs,
        summary_rows=prediction_summary_rows,
        reference_epoch=reference_epoch,
        local_enabled=local_enabled,
    )

    with (args.output_dir / "run_config.json").open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            {
                "checkpoint_dir": str(args.checkpoint_dir),
                "hessian_results_dir": (
                    str(args.hessian_results_dir)
                    if args.hessian_results_dir is not None
                    else None
                ),
                "output_dir": str(args.output_dir),
                "epochs": epochs,
                "reference_epoch": reference_epoch,
                "attribution_indices_source": index_source,
                "attribution_indices": [int(index) for index in indices],
                "method": args.method,
                "ig_steps": args.ig_steps,
                "epsilon": args.epsilon,
                "local_weight_perturbations": local_enabled,
                "perturbation_direction": "saved full-Hessian top eigenvector",
                "device": str(device),
                "batchnorm_protocol": "model.eval(); checkpoint running statistics; no BN re-estimation",
                "prediction_definitions": {
                    "local_prediction_stability": "P(pred(theta +/- delta*v1) == pred(theta))",
                    "agreement_to_previous": "P(pred(theta_e) == pred(theta_previous_requested_checkpoint))",
                    "agreement_to_first": "P(pred(theta_e) == pred(theta_first_requested_checkpoint))",
                    "agreement_to_reference": f"P(pred(theta_e) == pred(theta_{reference_epoch}))",
                },
                "attribution_definition": (
                    "center explanation cosine distance across checkpoints; "
                    "IG uses channel-summed absolute attribution and Grad-CAM uses "
                    "normalized nonnegative spatial maps"
                ),
            },
            handle,
            indent=2,
        )

    print("\nSaved:")
    print(f"  {args.output_dir / 'center_predictions.csv'}")
    if local_enabled:
        print(f"  {args.output_dir / 'local_perturbation_predictions.csv'}")
    print(f"  {args.output_dir / 'prediction_stability_epoch_summary.csv'}")
    print(f"  {args.output_dir / 'prediction_stability_summary.png'}")
    if attribution_drift_rows:
        print(f"  {args.output_dir / 'attribution_drift_per_image.csv'}")
        print(f"  {args.output_dir / 'attribution_drift_summary.csv'}")
        for method in methods:
            print(f"  {args.output_dir / f'prediction_vs_{method}_epoch_drift.png'}")
            print(f"  {args.output_dir / f'{method}_center_drift_from_first.png'}")


if __name__ == "__main__":
    main()
