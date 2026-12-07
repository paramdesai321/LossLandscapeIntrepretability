#!/usr/bin/env python3
"""
run_ig_weight_sensitivity.py

Controlled experiment linking local loss-landscape sharpness to Integrated
Gradients (IG) sensitivity under matched weight perturbations.

For each checkpoint and each independently sampled 2D plane:
  1. Generate/load two filter-wise random weight-space directions.
  2. Canonicalize them to an orthonormal plane basis.
  3. Rescale both directions to the current checkpoint's parameter norm.
  4. Estimate the local 2x2 projected test-loss Hessian in that same plane.
  5. For the same fixed CIFAR-10 test images, compute IG at:
       theta
       theta + eps_alpha * d1
       theta - eps_alpha * d1
       theta + eps_beta  * d2
       theta - eps_beta  * d2
  6. Measure how much each perturbed attribution differs from the center.
  7. Save raw attributions, per-perturbation metrics, per-image summaries,
     plane summaries, epoch summaries, and comparison figures.

The reported epoch-level values average over planes.  Each plane keeps its
own curvature and its own matched IG perturbations, allowing the
curvature--sensitivity relationship to be checked across random slices.

The default BN mode, "match_landscape", re-estimates BatchNorm statistics
at every weight-space point because the current 2D landscape code does so.
Set BN_MODE = "checkpoint" to keep checkpoint BN buffers fixed instead.
"""

from __future__ import annotations

import copy
import csv
import json
import os
import random
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from integrated_gradients import compute_integrated_gradients
from resnet56_ll import (
    bn_reestimate,
    get_params_vector,
    set_params_vector,
    setup,
)


# =============================================================================
# CONFIGURATION
# =============================================================================

EXPERIMENT_NAME = "adam"

EPOCHS = [150, 300]

CHECKPOINT_DIR = Path("training/checkpoints/adam")

# Existing landscape files are optional in the multi-plane version.  If the
# two shared-direction files are present and REUSE_EXISTING_PLANE is True,
# they are used as plane 0; the remaining planes are sampled independently.
LANDSCAPE_DIR = Path("results/adam")

RESULT_DIR = Path(
    "results/ig_weight_sensitivity/adam"
)

PLOT_DIR = Path(
    "plots/ig_weight_sensitivity/adam"
)

# Use a balanced pilot: 2 images from each CIFAR-10 class = 20 images.
# Set EXPLICIT_TEST_INDICES to a list such as [0, 1, 2, 3, 4] to override.
EXPLICIT_TEST_INDICES: List[int] | None = None
IMAGES_PER_CLASS = 2

# IG numerical integration steps.
N_STEPS = 50

# Ground-truth targets make comparisons consistent even when predictions differ.
TARGET_MODE = "ground_truth"

# "match_landscape": re-estimate BN at center and each perturbation.
# "checkpoint": keep the checkpoint BN buffers fixed.
#
# The default keeps the same BN treatment as the loss-landscape experiment.
# Re-estimation is made reproducible below by resetting all relevant random
# number generators before every calibration pass.
BN_MODE = "match_landscape"
BN_BATCHES = 5
DETERMINISTIC_BN_REESTIMATION = True
BN_REESTIMATION_SEED = 20260924

# One fixed landscape-grid step is used by default:
#   51x51 over [-1, 1] -> epsilon = 0.04.
# Keeping this fixed across checkpoints makes the sensitivity values directly
# comparable across epochs.  Set to None only when intentionally using each
# checkpoint's saved landscape spacing.
EPSILON_OVERRIDE: 0.04

# Directions are stored as unit vectors and rescaled at every checkpoint.
# Therefore epsilon means a relative parameter displacement:
#     ||delta||_2 = epsilon * ||theta||_2.
# The orthonormal basis also makes the projected Hessian eigenvalues
# well-defined in the two-dimensional plane.
ORTHONORMALIZE_PLANES = True
DIRECTION_SCALE_MODE = "checkpoint_relative"

# Number of independently sampled 2D planes.  Five is the recommended pilot
# setting; increase to 10 when the compute budget permits.
NUM_RANDOM_PLANES = 5

# Reuse the original saved plane as plane 0 when these files exist.  This
# preserves comparability with the original single-plane experiment while
# adding four newly sampled planes.
REUSE_EXISTING_PLANE = False
EXISTING_D1_FILENAME = "shared_direction_d1_epoch300.npy"
EXISTING_D2_FILENAME = "shared_direction_d2_epoch300.npy"

# Reproducible directions for newly generated planes.
DIRECTION_SEED = 20260924

# The projected Hessian uses the local finite-difference radius below.  If no
# override is supplied, this is taken from the saved landscape spacing when
# available, otherwise 0.04 (the standard 51x51 [-1, 1] grid step).
DEFAULT_EPSILON = 0.04

# Optional cap for curvature-loss evaluation.  None uses the complete test
# loader.  Set an integer for a faster pilot, but keep it fixed across epochs
# and planes.
CURVATURE_MAX_BATCHES: int | None = None

# Fallback batch size only used if setup() does not return a test loader.
CURVATURE_BATCH_SIZE = 128

# Save a six-panel visualization for every image/epoch.
SAVE_PERTURBATION_FIGURES = True

# Top fraction of pixels used for overlap.
TOP_K_FRACTION = 0.10

# Use test-loss geometry because IG is evaluated on test images.
LANDSCAPE_SPLIT = "test_Z"


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(
            f"Required file not found:\n  {path}\n"
            "Update the configuration paths at the top of the script."
        )


def select_balanced_indices(
    dataset,
    images_per_class: int,
    num_classes: int = 10,
) -> List[int]:
    """Select the first N examples from each class, deterministically."""

    selected: List[int] = []
    counts = {class_id: 0 for class_id in range(num_classes)}

    for index in range(len(dataset)):
        _, label = dataset[index]
        class_id = int(label.item()) if isinstance(label, torch.Tensor) else int(label)

        if counts[class_id] < images_per_class:
            selected.append(index)
            counts[class_id] += 1

        if all(count == images_per_class for count in counts.values()):
            break

    missing = {
        class_id: images_per_class - count
        for class_id, count in counts.items()
        if count < images_per_class
    }

    if missing:
        raise RuntimeError(
            f"Could not select a balanced image set. Missing counts: {missing}"
        )

    return selected


def safe_cosine_similarity(
    array_a: np.ndarray,
    array_b: np.ndarray,
) -> float:
    a = np.asarray(array_a, dtype=np.float64).reshape(-1)
    b = np.asarray(array_b, dtype=np.float64).reshape(-1)

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator <= 1e-15:
        return float("nan")

    return float(np.dot(a, b) / denominator)


def safe_pearson_correlation(
    array_a: np.ndarray,
    array_b: np.ndarray,
) -> float:
    a = np.asarray(array_a, dtype=np.float64).reshape(-1)
    b = np.asarray(array_b, dtype=np.float64).reshape(-1)

    if np.std(a) <= 1e-15 or np.std(b) <= 1e-15:
        return float("nan")

    return float(np.corrcoef(a, b)[0, 1])


def top_k_overlap(
    array_a: np.ndarray,
    array_b: np.ndarray,
    fraction: float,
) -> float:
    """Jaccard overlap between the top-k attribution pixels."""

    a = np.asarray(array_a).reshape(-1)
    b = np.asarray(array_b).reshape(-1)

    if a.size != b.size:
        raise ValueError("Attribution arrays must have the same number of pixels.")

    k = max(1, int(round(fraction * a.size)))

    top_a = set(np.argpartition(a, -k)[-k:].tolist())
    top_b = set(np.argpartition(b, -k)[-k:].tolist())

    union = top_a | top_b

    if not union:
        return float("nan")

    return float(len(top_a & top_b) / len(union))


def attribution_arrays(
    attribution: torch.Tensor,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return:
      signed_raw: [3, H, W]
      magnitude_map: [H, W], sum of absolute RGB attributions
    """

    signed_raw = (
        attribution
        .squeeze(0)
        .detach()
        .cpu()
        .float()
        .numpy()
    )

    magnitude_map = np.abs(signed_raw).sum(axis=0)

    return signed_raw, magnitude_map


def compare_attributions(
    center_attr: torch.Tensor,
    perturbed_attr: torch.Tensor,
) -> Dict[str, float]:
    """Compare full signed IG and spatial absolute-IG maps.

    The primary sensitivity used by this experiment is the cosine distance
    between the spatial magnitude maps.  Signed IG distance and relative L1
    change are retained as complementary diagnostics.
    """

    center_signed, center_magnitude = attribution_arrays(center_attr)
    pert_signed, pert_magnitude = attribution_arrays(perturbed_attr)

    signed_cosine = safe_cosine_similarity(
        center_signed,
        pert_signed,
    )

    magnitude_cosine = safe_cosine_similarity(
        center_magnitude,
        pert_magnitude,
    )

    magnitude_pearson = safe_pearson_correlation(
        center_magnitude,
        pert_magnitude,
    )

    relative_l1 = float(
        np.abs(center_magnitude - pert_magnitude).sum()
        / (np.abs(center_magnitude).sum() + 1e-12)
    )

    return {
        "signed_cosine": signed_cosine,
        "signed_cosine_distance": 1.0 - signed_cosine,
        "magnitude_cosine": magnitude_cosine,
        "magnitude_cosine_distance": 1.0 - magnitude_cosine,
        "magnitude_pearson": magnitude_pearson,
        "relative_l1": relative_l1,
        "top_k_overlap": top_k_overlap(
            center_magnitude,
            pert_magnitude,
            TOP_K_FRACTION,
        ),
    }


def prediction_info(
    model: torch.nn.Module,
    image: torch.Tensor,
    target: int,
    device: torch.device,
) -> Dict[str, float | int]:
    model.eval()

    with torch.no_grad():
        logits = model(image.unsqueeze(0).to(device))
        probabilities = torch.softmax(logits, dim=1)

        prediction = int(logits.argmax(dim=1).item())
        confidence = float(probabilities[0, prediction].item())
        target_probability = float(probabilities[0, target].item())

    return {
        "prediction": prediction,
        "confidence": confidence,
        "target_probability": target_probability,
    }


def convergence_delta_value(delta: torch.Tensor) -> float:
    """Return the mean absolute IG completeness error."""

    return float(
        delta
        .detach()
        .cpu()
        .float()
        .reshape(-1)
        .abs()
        .mean()
        .item()
    )


def reset_bn_reestimation_rng(seed: int) -> None:
    """Make repeated BN calibration passes use the same random stream."""

    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))


def filterwise_random_direction(
    model: torch.nn.Module,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Create a Li-style filter-wise random direction for the model.

    Each convolutional/linear output filter is normalized to have the same
    norm as the corresponding parameter filter.  One-dimensional parameters
    (biases and BatchNorm scale parameters) receive zero perturbations, which
    matches the direction construction used by the original landscape code.
    """

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))

    parts: List[torch.Tensor] = []

    for parameter in model.parameters():
        if parameter.ndim <= 1:
            parts.append(torch.zeros_like(parameter, device=device, dtype=dtype))
            continue

        random_tensor = torch.randn(
            parameter.shape,
            generator=generator,
            dtype=torch.float32,
        ).to(device=device, dtype=dtype)

        random_filters = random_tensor.reshape(parameter.shape[0], -1)
        parameter_filters = parameter.detach().to(device=device, dtype=dtype).reshape(
            parameter.shape[0], -1
        )

        random_norm = torch.linalg.vector_norm(random_filters, dim=1, keepdim=True)
        parameter_norm = torch.linalg.vector_norm(parameter_filters, dim=1, keepdim=True)

        normalized_filters = (
            random_filters
            / random_norm.clamp_min(torch.finfo(dtype).eps)
            * parameter_norm
        )

        parts.append(normalized_filters.reshape(parameter.shape))

    direction = torch.cat([part.reshape(-1) for part in parts])

    expected_length = get_params_vector(model).numel()
    if direction.numel() != expected_length:
        raise ValueError(
            "The direction generator and get_params_vector disagree about "
            f"parameter count: {direction.numel()} vs {expected_length}."
        )

    return direction


def orthogonalize_direction(
    direction: torch.Tensor,
    against: torch.Tensor,
) -> torch.Tensor:
    """Gram--Schmidt orthogonalization with norm preservation."""

    against_norm_squared = torch.dot(against, against)
    if float(against_norm_squared.item()) <= 1e-20:
        raise ValueError("Cannot orthogonalize against a zero direction.")

    original_norm = torch.linalg.vector_norm(direction)
    result = direction - torch.dot(direction, against) / against_norm_squared * against
    result_norm = torch.linalg.vector_norm(result)

    if float(result_norm.item()) <= 1e-20:
        raise ValueError("Generated directions were numerically collinear.")

    return result * (original_norm / result_norm)


def canonicalize_plane_directions(
    d1: torch.Tensor,
    d2: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return an orthonormal basis spanning the supplied two-dimensional plane.

    Existing landscape direction files are not assumed to be orthogonal or to
    have equal norms.  Canonicalizing every plane prevents the projected
    Hessian eigenvalues from depending on arbitrary coordinate scaling.
    """

    d1 = d1.reshape(-1)
    d2 = d2.reshape(-1)

    d1_norm = torch.linalg.vector_norm(d1)
    if float(d1_norm.item()) <= 1e-20:
        raise ValueError("The first plane direction is zero.")

    d1_unit = d1 / d1_norm

    if ORTHONORMALIZE_PLANES:
        d2 = d2 - torch.dot(d2, d1_unit) * d1_unit

    d2_norm = torch.linalg.vector_norm(d2)
    if float(d2_norm.item()) <= 1e-20:
        raise ValueError(
            "The two plane directions are numerically collinear."
        )

    return d1_unit, d2 / d2_norm


def scale_plane_directions_for_checkpoint(
    plane_spec: Dict[str, object],
    center_weights: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Scale a unit plane basis for the current checkpoint."""

    d1 = plane_spec["d1"]
    d2 = plane_spec["d2"]

    if not isinstance(d1, torch.Tensor) or not isinstance(d2, torch.Tensor):
        raise TypeError("Plane directions must be torch tensors.")

    d1 = d1.to(device=center_weights.device, dtype=center_weights.dtype)
    d2 = d2.to(device=center_weights.device, dtype=center_weights.dtype)

    if DIRECTION_SCALE_MODE == "checkpoint_relative":
        target_norm = torch.linalg.vector_norm(center_weights)
    elif DIRECTION_SCALE_MODE == "unit":
        target_norm = torch.ones(
            (),
            device=center_weights.device,
            dtype=center_weights.dtype,
        )
    else:
        raise ValueError(
            "DIRECTION_SCALE_MODE must be 'checkpoint_relative' or 'unit'."
        )

    return d1 * target_norm, d2 * target_norm


def load_or_generate_planes(
    model: torch.nn.Module,
    center_weights: torch.Tensor,
    landscape_dir: Path,
    result_dir: Path,
) -> List[Dict[str, object]]:
    """Load plane 0 when requested, then generate independent remaining planes."""

    d1_existing = landscape_dir / EXISTING_D1_FILENAME
    d2_existing = landscape_dir / EXISTING_D2_FILENAME
    direction_dir = result_dir / "directions"
    direction_dir.mkdir(parents=True, exist_ok=True)

    planes: List[Dict[str, object]] = []

    def add_plane(plane_id: int, d1: torch.Tensor, d2: torch.Tensor, source: str) -> None:
        if d1.numel() != center_weights.numel() or d2.numel() != center_weights.numel():
            raise ValueError(
                f"Plane {plane_id} direction length does not match the model."
            )

        d1 = d1.to(device=center_weights.device, dtype=center_weights.dtype)
        d2 = d2.to(device=center_weights.device, dtype=center_weights.dtype)

        raw_direction_cosine = safe_cosine_similarity(
            d1.detach().cpu().numpy(),
            d2.detach().cpu().numpy(),
        )
        d1, d2 = canonicalize_plane_directions(d1, d2)

        d1_path = direction_dir / f"plane_{plane_id:02d}_d1.npy"
        d2_path = direction_dir / f"plane_{plane_id:02d}_d2.npy"
        np.save(d1_path, d1.detach().cpu().numpy())
        np.save(d2_path, d2.detach().cpu().numpy())

        planes.append(
            {
                "plane_id": plane_id,
                "d1": d1,
                "d2": d2,
                "source": source,
                "d1_norm": float(torch.linalg.vector_norm(d1).item()),
                "d2_norm": float(torch.linalg.vector_norm(d2).item()),
                "raw_direction_cosine": raw_direction_cosine,
                "direction_cosine": safe_cosine_similarity(
                    d1.detach().cpu().numpy(),
                    d2.detach().cpu().numpy(),
                ),
            }
        )

    next_plane_id = 0

    if REUSE_EXISTING_PLANE and d1_existing.is_file() and d2_existing.is_file():
        add_plane(
            plane_id=0,
            d1=torch.from_numpy(np.asarray(np.load(d1_existing))).reshape(-1),
            d2=torch.from_numpy(np.asarray(np.load(d2_existing))).reshape(-1),
            source="existing_shared_direction",
        )
        next_plane_id = 1
        print(f"Using existing saved directions as plane 0: {d1_existing}")

    if not planes:
        next_plane_id = 0

    while len(planes) < NUM_RANDOM_PLANES:
        d1 = filterwise_random_direction(
            model,
            seed=DIRECTION_SEED + 2 * next_plane_id,
            device=center_weights.device,
            dtype=center_weights.dtype,
        )
        raw_d2 = filterwise_random_direction(
            model,
            seed=DIRECTION_SEED + 2 * next_plane_id + 1,
            device=center_weights.device,
            dtype=center_weights.dtype,
        )
        d2 = orthogonalize_direction(raw_d2, d1)

        add_plane(
            plane_id=next_plane_id,
            d1=d1,
            d2=d2,
            source="generated_filterwise_random",
        )
        next_plane_id += 1

    if len(planes) != NUM_RANDOM_PLANES:
        raise RuntimeError("Failed to construct the requested number of planes.")

    return planes


def evaluate_loader_loss(
    model: torch.nn.Module,
    data_loader,
    device: torch.device,
) -> float:
    """Evaluate mean cross-entropy loss without updating model state."""

    model.eval()
    total_loss = 0.0
    total_examples = 0

    with torch.no_grad():
        for batch_index, (images, labels) in enumerate(data_loader):
            if (
                CURVATURE_MAX_BATCHES is not None
                and batch_index >= CURVATURE_MAX_BATCHES
            ):
                break

            images = images.to(device)
            labels = labels.to(device, dtype=torch.long)
            logits = model(images)
            total_loss += float(
                F.cross_entropy(logits, labels, reduction="sum").item()
            )
            total_examples += int(labels.numel())

    if total_examples == 0:
        raise RuntimeError("Curvature loss loader yielded no examples.")

    return total_loss / total_examples


def projected_plane_geometry(
    model: torch.nn.Module,
    original_state: Dict[str, torch.Tensor],
    center_weights: torch.Tensor,
    d1: torch.Tensor,
    d2: torch.Tensor,
    epsilon_alpha: float,
    epsilon_beta: float,
    train_loader,
    curvature_loader,
    device: torch.device,
) -> Dict[str, float | np.ndarray]:
    """Compute a finite-difference 2x2 Hessian in one matched plane."""

    def loss_at(alpha: float, beta: float) -> float:
        weights = center_weights + alpha * d1 + beta * d2
        prepare_model_state(
            model,
            original_state,
            weights,
            train_loader,
            device,
        )
        return evaluate_loader_loss(model, curvature_loader, device)

    center_loss = loss_at(0.0, 0.0)
    plus_alpha = loss_at(epsilon_alpha, 0.0)
    minus_alpha = loss_at(-epsilon_alpha, 0.0)
    plus_beta = loss_at(0.0, epsilon_beta)
    minus_beta = loss_at(0.0, -epsilon_beta)
    plus_plus = loss_at(epsilon_alpha, epsilon_beta)
    plus_minus = loss_at(epsilon_alpha, -epsilon_beta)
    minus_plus = loss_at(-epsilon_alpha, epsilon_beta)
    minus_minus = loss_at(-epsilon_alpha, -epsilon_beta)

    d2_dalpha2 = (
        plus_alpha - 2.0 * center_loss + minus_alpha
    ) / (epsilon_alpha ** 2)
    d2_dbeta2 = (
        plus_beta - 2.0 * center_loss + minus_beta
    ) / (epsilon_beta ** 2)
    d2_dalphadbeta = (
        plus_plus - plus_minus - minus_plus + minus_minus
    ) / (4.0 * epsilon_alpha * epsilon_beta)

    hessian = np.array(
        [
            [d2_dalpha2, d2_dalphadbeta],
            [d2_dalphadbeta, d2_dbeta2],
        ],
        dtype=np.float64,
    )
    eigenvalues = np.linalg.eigvalsh(hessian)
    lambda_min = float(eigenvalues[0])
    lambda_max = float(eigenvalues[-1])

    return {
        "hessian": hessian,
        "eigenvalues": eigenvalues,
        "lambda_min": lambda_min,
        "lambda_max": lambda_max,
        "anisotropy": (
            float(lambda_max / lambda_min)
            if lambda_min > 1e-12
            else float("inf")
        ),
        "center_loss": float(center_loss),
        "epsilon_alpha": float(epsilon_alpha),
        "epsilon_beta": float(epsilon_beta),
    }


def prepare_model_state(
    model: torch.nn.Module,
    original_state: Dict[str, torch.Tensor],
    parameter_vector: torch.Tensor,
    train_loader,
    device: torch.device,
) -> None:
    """
    Restore the checkpoint, set a requested parameter vector, optionally
    re-estimate BN statistics, and switch to eval mode for IG.
    """

    model.load_state_dict(
        original_state,
        strict=True,
    )

    set_params_vector(
        model,
        parameter_vector,
    )

    if BN_MODE == "match_landscape":
        if DETERMINISTIC_BN_REESTIMATION:
            reset_bn_reestimation_rng(BN_REESTIMATION_SEED)
        bn_reestimate(
            model,
            train_loader,
            device,
            num_batches=BN_BATCHES,
        )
    elif BN_MODE != "checkpoint":
        raise ValueError(
            "BN_MODE must be either 'match_landscape' or 'checkpoint'."
        )

    model.eval()


def unnormalize_cifar_image(
    image: torch.Tensor,
) -> np.ndarray:
    mean = torch.tensor(
        [0.4914, 0.4822, 0.4465],
        dtype=image.dtype,
    ).view(3, 1, 1)

    std = torch.tensor(
        [0.2470, 0.2435, 0.2616],
        dtype=image.dtype,
    ).view(3, 1, 1)

    display_image = (
        image.detach().cpu() * std + mean
    ).clamp(0, 1)

    return (
        display_image
        .permute(1, 2, 0)
        .numpy()
    )


def save_perturbation_figure(
    image: torch.Tensor,
    magnitude_maps: Dict[str, np.ndarray],
    metric_rows: Dict[str, Dict[str, float]],
    epoch: int,
    plane_id: int,
    image_index: int,
    target: int,
    center_prediction: int,
    lambda_max: float,
    save_path: Path,
) -> None:
    display_image = unnormalize_cifar_image(image)

    ordered_names = [
        "center",
        "plus_d1",
        "minus_d1",
        "plus_d2",
        "minus_d2",
    ]

    maximum = max(
        float(np.max(magnitude_maps[name]))
        for name in ordered_names
    )

    maximum = max(maximum, 1e-12)

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(13, 8),
    )

    axes = axes.reshape(-1)

    axes[0].imshow(display_image)
    axes[0].set_title(
        f"Input\nGT={target}, Pred={center_prediction}"
    )
    axes[0].axis("off")

    panel_titles = {
        "center": "Center checkpoint",
        "plus_d1": "+epsilon d1",
        "minus_d1": "-epsilon d1",
        "plus_d2": "+epsilon d2",
        "minus_d2": "-epsilon d2",
    }

    last_image = None

    for panel_index, name in enumerate(ordered_names, start=1):
        last_image = axes[panel_index].imshow(
            magnitude_maps[name],
            cmap="hot",
            vmin=0.0,
            vmax=maximum,
        )

        title = panel_titles[name]

        if name != "center":
            distance = metric_rows[name]["magnitude_cosine_distance"]
            title += f"\n1-cos={distance:.3f}"

        axes[panel_index].set_title(title)
        axes[panel_index].axis("off")

    if last_image is not None:
        fig.colorbar(
            last_image,
            ax=axes[1:].tolist(),
            shrink=0.8,
            label="Absolute IG magnitude",
        )

    fig.suptitle(
        f"IG sensitivity to local weight perturbations\n"
        f"{EXPERIMENT_NAME}, epoch {epoch}, plane {plane_id}, "
        f"image {image_index}, "
        f"test lambda_max={lambda_max:.3f}"
    )

    fig.subplots_adjust(
        left=0.03,
        right=0.92,
        bottom=0.04,
        top=0.88,
        wspace=0.18,
        hspace=0.25,
    )

    save_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        save_path,
        dpi=250,
        bbox_inches="tight",
    )

    plt.close(fig)


def write_csv(
    path: Path,
    rows: List[Dict[str, object]],
) -> None:
    if not rows:
        return

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = list(rows[0].keys())

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)


# =============================================================================
# MAIN EXPERIMENT
# =============================================================================


def legacy_single_plane_main() -> None:
    raise RuntimeError(
        "The legacy single-plane path is retained only for reference. "
        "Run main() for the updated multi-plane experiment."
    )

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    PLOT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    d1_path = (
        LANDSCAPE_DIR
        / "shared_direction_d1_epoch300.npy"
    )

    d2_path = (
        LANDSCAPE_DIR
        / "shared_direction_d2_epoch300.npy"
    )

    require_file(d1_path)
    require_file(d2_path)

    d1_numpy = np.load(d1_path)
    d2_numpy = np.load(d2_path)

    per_perturbation_rows: List[Dict[str, object]] = []
    per_image_rows: List[Dict[str, object]] = []
    epoch_summary_rows: List[Dict[str, object]] = []

    center_attributions: Dict[
        Tuple[int, int],
        np.ndarray,
    ] = {}

    selected_indices: List[int] | None = None

    print("\n" + "=" * 72)
    print("IG WEIGHT-SPACE SENSITIVITY EXPERIMENT")
    print("=" * 72)
    print(f"Experiment:       {EXPERIMENT_NAME}")
    print(f"Epochs:           {EPOCHS}")
    print(f"Landscape split:  {LANDSCAPE_SPLIT}")
    print(f"BN mode:          {BN_MODE}")
    print(f"IG steps:         {N_STEPS}")

    for epoch in EPOCHS:
        checkpoint_path = (
            CHECKPOINT_DIR
            / f"resnet56_epoch_{epoch}.pth"
        )

        landscape_path = (
            LANDSCAPE_DIR
            / f"epoch_{epoch:03d}.npz"
        )

        require_file(checkpoint_path)
        require_file(landscape_path)

        geometry = load_local_landscape_geometry(
            landscape_path,
            LANDSCAPE_SPLIT,
        )

        print("\n" + "=" * 72)
        print(f"EPOCH {epoch}")
        print("=" * 72)
        print(f"lambda_min:       {geometry['lambda_min']:.6f}")
        print(f"lambda_max:       {geometry['lambda_max']:.6f}")
        print(f"anisotropy:       {geometry['anisotropy']:.6f}")
        print(f"epsilon alpha:    {geometry['epsilon_alpha']:.6f}")
        print(f"epsilon beta:     {geometry['epsilon_beta']:.6f}")

        (
            model,
            train_set,
            test_set,
            train_loader,
            _,
            device,
        ) = setup(checkpoint_path)

        if selected_indices is None:
            if EXPLICIT_TEST_INDICES is not None:
                selected_indices = list(EXPLICIT_TEST_INDICES)
            else:
                selected_indices = select_balanced_indices(
                    test_set,
                    IMAGES_PER_CLASS,
                )

            with (
                RESULT_DIR
                / "selected_test_indices.json"
            ).open(
                "w",
                encoding="utf-8",
            ) as handle:
                json.dump(
                    selected_indices,
                    handle,
                    indent=2,
                )

            print(
                f"Selected {len(selected_indices)} fixed test images: "
                f"{selected_indices}"
            )

        original_state = copy.deepcopy(
            model.state_dict()
        )

        center_weights = get_params_vector(
            model
        ).clone()

        d1 = torch.from_numpy(
            d1_numpy
        ).to(
            device=device,
            dtype=center_weights.dtype,
        )

        d2 = torch.from_numpy(
            d2_numpy
        ).to(
            device=device,
            dtype=center_weights.dtype,
        )

        if d1.numel() != center_weights.numel():
            raise ValueError(
                "d1 has the wrong length for this model: "
                f"{d1.numel()} vs {center_weights.numel()}"
            )

        if d2.numel() != center_weights.numel():
            raise ValueError(
                "d2 has the wrong length for this model: "
                f"{d2.numel()} vs {center_weights.numel()}"
            )

        perturbations = {
            "plus_d1": (
                center_weights
                + float(geometry["epsilon_alpha"]) * d1
            ),
            "minus_d1": (
                center_weights
                - float(geometry["epsilon_alpha"]) * d1
            ),
            "plus_d2": (
                center_weights
                + float(geometry["epsilon_beta"]) * d2
            ),
            "minus_d2": (
                center_weights
                - float(geometry["epsilon_beta"]) * d2
            ),
        }

        epoch_image_sensitivities: List[float] = []
        epoch_signed_sensitivities: List[float] = []
        epoch_prediction_stability: List[float] = []
        epoch_center_correct: List[float] = []

        for image_number, image_index in enumerate(
            selected_indices,
            start=1,
        ):
            image, label = test_set[image_index]
            ground_truth = int(label.item())

            if TARGET_MODE != "ground_truth":
                raise ValueError(
                    "Only TARGET_MODE='ground_truth' is implemented."
                )

            target = ground_truth

            print(
                f"\n[{image_number:02d}/{len(selected_indices)}] "
                f"epoch={epoch}, image={image_index}, target={target}"
            )

            # -------------------------------------------------------------
            # Center checkpoint
            # -------------------------------------------------------------

            prepare_model_state(
                model,
                original_state,
                center_weights,
                train_loader,
                device,
            )

            center_attr, center_delta = compute_integrated_gradients(
                model=model,
                image=image,
                label=target,
                device=device,
                n_steps=N_STEPS,
            )

            center_prediction_info = prediction_info(
                model,
                image,
                target,
                device,
            )

            center_signed, center_magnitude = attribution_arrays(
                center_attr
            )

            center_attributions[
                (epoch, image_index)
            ] = center_signed.copy()

            magnitude_maps: Dict[str, np.ndarray] = {
                "center": center_magnitude,
            }

            metric_rows_for_figure: Dict[
                str,
                Dict[str, float],
            ] = {
                "center": {},
            }

            raw_attributions: Dict[str, np.ndarray] = {
                "center": center_signed,
            }

            image_metric_rows: List[Dict[str, object]] = []

            # -------------------------------------------------------------
            # Four matched local perturbations
            # -------------------------------------------------------------

            for perturbation_name, perturbed_weights in perturbations.items():
                prepare_model_state(
                    model,
                    original_state,
                    perturbed_weights,
                    train_loader,
                    device,
                )

                perturbed_attr, perturbed_delta = (
                    compute_integrated_gradients(
                        model=model,
                        image=image,
                        label=target,
                        device=device,
                        n_steps=N_STEPS,
                    )
                )

                perturbed_prediction_info = prediction_info(
                    model,
                    image,
                    target,
                    device,
                )

                metrics = compare_attributions(
                    center_attr,
                    perturbed_attr,
                )

                pert_signed, pert_magnitude = attribution_arrays(
                    perturbed_attr
                )

                magnitude_maps[
                    perturbation_name
                ] = pert_magnitude

                metric_rows_for_figure[
                    perturbation_name
                ] = metrics

                raw_attributions[
                    perturbation_name
                ] = pert_signed

                row: Dict[str, object] = {
                    "experiment": EXPERIMENT_NAME,
                    "epoch": epoch,
                    "image_index": image_index,
                    "ground_truth": ground_truth,
                    "target": target,
                    "landscape_split": LANDSCAPE_SPLIT,
                    "bn_mode": BN_MODE,
                    "n_steps": N_STEPS,
                    "perturbation": perturbation_name,
                    "epsilon_alpha": geometry["epsilon_alpha"],
                    "epsilon_beta": geometry["epsilon_beta"],
                    "lambda_min": geometry["lambda_min"],
                    "lambda_max": geometry["lambda_max"],
                    "anisotropy": geometry["anisotropy"],
                    "center_prediction": center_prediction_info["prediction"],
                    "center_confidence": center_prediction_info["confidence"],
                    "center_target_probability": (
                        center_prediction_info["target_probability"]
                    ),
                    "perturbed_prediction": (
                        perturbed_prediction_info["prediction"]
                    ),
                    "perturbed_confidence": (
                        perturbed_prediction_info["confidence"]
                    ),
                    "perturbed_target_probability": (
                        perturbed_prediction_info["target_probability"]
                    ),
                    "prediction_unchanged": int(
                        center_prediction_info["prediction"]
                        == perturbed_prediction_info["prediction"]
                    ),
                    "center_correct": int(
                        center_prediction_info["prediction"]
                        == ground_truth
                    ),
                    "perturbed_correct": int(
                        perturbed_prediction_info["prediction"]
                        == ground_truth
                    ),
                    "center_ig_delta": convergence_delta_value(
                        center_delta
                    ),
                    "perturbed_ig_delta": convergence_delta_value(
                        perturbed_delta
                    ),
                    **metrics,
                }

                per_perturbation_rows.append(
                    row
                )

                image_metric_rows.append(
                    row
                )

                print(
                    f"  {perturbation_name:9s} | "
                    f"1-cos(mag)={metrics['magnitude_cosine_distance']:.4f} | "
                    f"top-k={metrics['top_k_overlap']:.3f} | "
                    f"pred same={row['prediction_unchanged']}"
                )

            # Restore the exact checkpoint before moving on.
            model.load_state_dict(
                original_state,
                strict=True,
            )

            model.eval()

            magnitude_distances = np.array(
                [
                    float(row["magnitude_cosine_distance"])
                    for row in image_metric_rows
                ],
                dtype=np.float64,
            )

            signed_distances = np.array(
                [
                    float(row["signed_cosine_distance"])
                    for row in image_metric_rows
                ],
                dtype=np.float64,
            )

            prediction_unchanged_values = np.array(
                [
                    float(row["prediction_unchanged"])
                    for row in image_metric_rows
                ],
                dtype=np.float64,
            )

            image_summary = {
                "experiment": EXPERIMENT_NAME,
                "epoch": epoch,
                "image_index": image_index,
                "ground_truth": ground_truth,
                "center_prediction": center_prediction_info["prediction"],
                "center_confidence": center_prediction_info["confidence"],
                "center_correct": int(
                    center_prediction_info["prediction"]
                    == ground_truth
                ),
                "lambda_min": geometry["lambda_min"],
                "lambda_max": geometry["lambda_max"],
                "anisotropy": geometry["anisotropy"],
                "mean_magnitude_cosine_distance": float(
                    np.nanmean(magnitude_distances)
                ),
                "max_magnitude_cosine_distance": float(
                    np.nanmax(magnitude_distances)
                ),
                "mean_signed_cosine_distance": float(
                    np.nanmean(signed_distances)
                ),
                "max_signed_cosine_distance": float(
                    np.nanmax(signed_distances)
                ),
                "prediction_stability": float(
                    np.nanmean(prediction_unchanged_values)
                ),
            }

            per_image_rows.append(
                image_summary
            )

            epoch_image_sensitivities.append(
                image_summary[
                    "mean_magnitude_cosine_distance"
                ]
            )

            epoch_signed_sensitivities.append(
                image_summary[
                    "mean_signed_cosine_distance"
                ]
            )

            epoch_prediction_stability.append(
                image_summary[
                    "prediction_stability"
                ]
            )

            epoch_center_correct.append(
                image_summary[
                    "center_correct"
                ]
            )

            raw_path = (
                RESULT_DIR
                / "raw_attributions"
                / f"epoch_{epoch:03d}"
                / f"image_{image_index:05d}.npz"
            )

            raw_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            np.savez_compressed(
                raw_path,
                center=raw_attributions["center"],
                plus_d1=raw_attributions["plus_d1"],
                minus_d1=raw_attributions["minus_d1"],
                plus_d2=raw_attributions["plus_d2"],
                minus_d2=raw_attributions["minus_d2"],
                ground_truth=ground_truth,
                center_prediction=center_prediction_info["prediction"],
                epoch=epoch,
                image_index=image_index,
            )

            if SAVE_PERTURBATION_FIGURES:
                figure_path = (
                    PLOT_DIR
                    / f"epoch_{epoch:03d}"
                    / f"image_{image_index:05d}_ig_sensitivity.png"
                )

                save_perturbation_figure(
                    image=image,
                    magnitude_maps=magnitude_maps,
                    metric_rows=metric_rows_for_figure,
                    epoch=epoch,
                    image_index=image_index,
                    target=target,
                    center_prediction=int(
                        center_prediction_info["prediction"]
                    ),
                    lambda_max=float(
                        geometry["lambda_max"]
                    ),
                    save_path=figure_path,
                )

        epoch_summary = {
            "experiment": EXPERIMENT_NAME,
            "epoch": epoch,
            "num_images": len(selected_indices),
            "landscape_split": LANDSCAPE_SPLIT,
            "bn_mode": BN_MODE,
            "n_steps": N_STEPS,
            "epsilon_alpha": geometry["epsilon_alpha"],
            "epsilon_beta": geometry["epsilon_beta"],
            "center_loss": geometry["center_loss"],
            "lambda_min": geometry["lambda_min"],
            "lambda_max": geometry["lambda_max"],
            "anisotropy": geometry["anisotropy"],
            "mean_ig_sensitivity": float(
                np.nanmean(epoch_image_sensitivities)
            ),
            "std_ig_sensitivity": float(
                np.nanstd(
                    epoch_image_sensitivities,
                    ddof=1,
                )
                if len(epoch_image_sensitivities) > 1
                else 0.0
            ),
            "mean_signed_ig_sensitivity": float(
                np.nanmean(epoch_signed_sensitivities)
            ),
            "prediction_stability": float(
                np.nanmean(epoch_prediction_stability)
            ),
            "selected_image_accuracy": float(
                np.nanmean(epoch_center_correct)
            ),
        }

        epoch_summary_rows.append(
            epoch_summary
        )

        print("\nEpoch summary")
        print(
            f"  lambda_max:             "
            f"{epoch_summary['lambda_max']:.6f}"
        )
        print(
            f"  mean magnitude-map IG sensitivity: "
            f"{epoch_summary['mean_ig_sensitivity']:.6f}"
        )
        print(
            f"  prediction stability:   "
            f"{epoch_summary['prediction_stability']:.3f}"
        )
        print(
            f"  selected-image accuracy:"
            f" {epoch_summary['selected_image_accuracy']:.3f}"
        )

    # =========================================================================
    # Cross-epoch center-attribution drift
    # =========================================================================

    cross_epoch_rows: List[Dict[str, object]] = []

    if len(EPOCHS) >= 2 and selected_indices is not None:
        first_epoch = EPOCHS[0]
        last_epoch = EPOCHS[-1]

        for image_index in selected_indices:
            first_attr = center_attributions[
                (first_epoch, image_index)
            ]

            last_attr = center_attributions[
                (last_epoch, image_index)
            ]

            first_tensor = torch.from_numpy(
                first_attr
            ).unsqueeze(0)

            last_tensor = torch.from_numpy(
                last_attr
            ).unsqueeze(0)

            drift_metrics = compare_attributions(
                first_tensor,
                last_tensor,
            )

            cross_epoch_rows.append(
                {
                    "experiment": EXPERIMENT_NAME,
                    "first_epoch": first_epoch,
                    "last_epoch": last_epoch,
                    "image_index": image_index,
                    **drift_metrics,
                }
            )

    # =========================================================================
    # Save tabular results
    # =========================================================================

    write_csv(
        RESULT_DIR / "per_perturbation_metrics.csv",
        per_perturbation_rows,
    )

    write_csv(
        RESULT_DIR / "per_image_summary.csv",
        per_image_rows,
    )

    write_csv(
        RESULT_DIR / "epoch_summary.csv",
        epoch_summary_rows,
    )

    write_csv(
        RESULT_DIR / "cross_epoch_ig_drift.csv",
        cross_epoch_rows,
    )

    # =========================================================================
    # Summary figure: sharpness versus local IG sensitivity
    # =========================================================================

    epochs = np.array(
        [
            int(row["epoch"])
            for row in epoch_summary_rows
        ],
        dtype=np.int64,
    )

    lambda_max_values = np.array(
        [
            float(row["lambda_max"])
            for row in epoch_summary_rows
        ],
        dtype=np.float64,
    )

    ig_sensitivity_values = np.array(
        [
            float(row["mean_ig_sensitivity"])
            for row in epoch_summary_rows
        ],
        dtype=np.float64,
    )

    ig_sensitivity_std = np.array(
        [
            float(row["std_ig_sensitivity"])
            for row in epoch_summary_rows
        ],
        dtype=np.float64,
    )

    order = np.argsort(epochs)

    epochs = epochs[order]
    lambda_max_values = lambda_max_values[order]
    ig_sensitivity_values = ig_sensitivity_values[order]
    ig_sensitivity_std = ig_sensitivity_std[order]

    fig, axis_left = plt.subplots(
        figsize=(8, 5),
    )

    axis_left.plot(
        epochs,
        lambda_max_values,
        marker="o",
        label="Test landscape lambda_max",
    )

    axis_left.set_xlabel(
        "Epoch"
    )

    axis_left.set_ylabel(
        "Local test-loss sharpness (lambda_max)"
    )

    axis_right = axis_left.twinx()

    axis_right.errorbar(
        epochs,
        ig_sensitivity_values,
        yerr=ig_sensitivity_std,
        marker="s",
        capsize=4,
        label="Mean local magnitude-map IG sensitivity",
    )

    axis_right.set_ylabel(
        "Mean magnitude-map IG sensitivity: 1 - cosine"
    )

    axis_left.grid(
        alpha=0.3
    )

    handles_left, labels_left = (
        axis_left.get_legend_handles_labels()
    )

    handles_right, labels_right = (
        axis_right.get_legend_handles_labels()
    )

    axis_left.legend(
        handles_left + handles_right,
        labels_left + labels_right,
        loc="best",
    )

    fig.suptitle(
        f"Local loss sharpness vs IG weight sensitivity\n"
        f"{EXPERIMENT_NAME}"
    )

    fig.tight_layout()

    summary_plot_path = (
        PLOT_DIR
        / "sharpness_vs_ig_sensitivity.png"
    )

    fig.savefig(
        summary_plot_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("\n" + "=" * 72)
    print("EXPERIMENT COMPLETE")
    print("=" * 72)
    print(f"Results: {RESULT_DIR}")
    print(f"Plots:   {PLOT_DIR}")
    print(
        "\nWith only two epochs, interpret the result descriptively; "
        "do not report a correlation coefficient as evidence of a trend."
    )

# Fixed perturbation radius for matched IG comparisons
EPSILON_OVERRIDE: float | None = 0.04

# Generate directions for the current regular ResNet checkpoint
REUSE_EXISTING_PLANE = False
def main() -> None:
    """Run the matched multi-plane curvature--IG sensitivity experiment."""

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    per_perturbation_rows: List[Dict[str, object]] = []
    per_image_rows: List[Dict[str, object]] = []
    plane_summary_rows: List[Dict[str, object]] = []
    epoch_summary_rows: List[Dict[str, object]] = []

    center_attributions: Dict[Tuple[int, int], np.ndarray] = {}
    selected_indices: List[int] | None = None
    plane_specs: List[Dict[str, object]] | None = None

    print("\n" + "=" * 72)
    print("MULTI-PLANE IG WEIGHT-SPACE SENSITIVITY EXPERIMENT")
    print("=" * 72)
    print(f"Experiment:       {EXPERIMENT_NAME}")
    print(f"Epochs:           {EPOCHS}")
    print(f"Random planes:    {NUM_RANDOM_PLANES}")
    print(f"Direction seed:   {DIRECTION_SEED}")
    print(f"BN mode:          {BN_MODE}")
    print(f"IG steps:         {N_STEPS}")
    print(f"Curvature split:  {LANDSCAPE_SPLIT}")

    for epoch in EPOCHS:
        checkpoint_path = CHECKPOINT_DIR / f"resnet56_epoch_{epoch}.pth"
        require_file(checkpoint_path)

        (
            model,
            train_set,
            test_set,
            train_loader,
            test_loader,
            device,
        ) = setup(checkpoint_path)

        if selected_indices is None:
            if EXPLICIT_TEST_INDICES is not None:
                selected_indices = list(EXPLICIT_TEST_INDICES)
            else:
                selected_indices = select_balanced_indices(
                    test_set,
                    IMAGES_PER_CLASS,
                )

            with (RESULT_DIR / "selected_test_indices.json").open(
                "w",
                encoding="utf-8",
            ) as handle:
                json.dump(selected_indices, handle, indent=2)

            print(
                f"Selected {len(selected_indices)} fixed test images: "
                f"{selected_indices}"
            )

        if test_loader is None:
            curvature_loader = DataLoader(
                test_set,
                batch_size=CURVATURE_BATCH_SIZE,
                shuffle=False,
                num_workers=0,
            )
        else:
            curvature_loader = test_loader

        original_state = copy.deepcopy(model.state_dict())
        center_weights = get_params_vector(model).clone()

        if plane_specs is None:
            plane_specs = load_or_generate_planes(
                model=model,
                center_weights=center_weights,
                landscape_dir=LANDSCAPE_DIR,
                result_dir=RESULT_DIR,
            )

            with (RESULT_DIR / "plane_configuration.json").open(
                "w",
                encoding="utf-8",
            ) as handle:
                json.dump(
                    {
                        "num_planes": len(plane_specs),
                        "direction_seed": DIRECTION_SEED,
                        "reuse_existing_plane": REUSE_EXISTING_PLANE,
                        "orthonormalize_planes": ORTHONORMALIZE_PLANES,
                        "direction_scale_mode": DIRECTION_SCALE_MODE,
                        "planes": [
                            {
                                "plane_id": int(spec["plane_id"]),
                                "source": spec["source"],
                                "d1_norm": spec["d1_norm"],
                                "d2_norm": spec["d2_norm"],
                                "raw_direction_cosine": spec["raw_direction_cosine"],
                                "direction_cosine": spec["direction_cosine"],
                            }
                            for spec in plane_specs
                        ],
                    },
                    handle,
                    indent=2,
                )

        if EPSILON_OVERRIDE is not None:
            epsilon_alpha = float(EPSILON_OVERRIDE)
            epsilon_beta = float(EPSILON_OVERRIDE)
        else:
            epsilon_alpha = DEFAULT_EPSILON
            epsilon_beta = DEFAULT_EPSILON

            # If the old single-plane landscape is available, preserve its
            # grid spacing as the perturbation radius.
            old_landscape = LANDSCAPE_DIR / f"epoch_{epoch:03d}.npz"
            if old_landscape.is_file():
                try:
                    with np.load(old_landscape) as landscape_data:
                        xs = np.asarray(landscape_data["xs"], dtype=np.float64)
                        ys = np.asarray(landscape_data["ys"], dtype=np.float64)
                    if len(xs) > 1 and len(ys) > 1:
                        epsilon_alpha = abs(float(xs[1] - xs[0]))
                        epsilon_beta = abs(float(ys[1] - ys[0]))
                except Exception as error:
                    print(f"Could not infer old grid spacing: {error}")

        print("\n" + "=" * 72)
        print(f"EPOCH {epoch}")
        print("=" * 72)
        print(f"epsilon alpha:    {epsilon_alpha:.6f}")
        print(f"epsilon beta:     {epsilon_beta:.6f}")

        # The center attribution is shared by all planes.  Compute it once
        # per image so the multi-plane extension does not duplicate this cost.
        center_cache: Dict[int, Dict[str, object]] = {}

        for image_number, image_index in enumerate(selected_indices, start=1):
            image, label = test_set[image_index]
            ground_truth = int(label.item())

            if TARGET_MODE != "ground_truth":
                raise ValueError(
                    "Only TARGET_MODE='ground_truth' is implemented."
                )

            prepare_model_state(
                model,
                original_state,
                center_weights,
                train_loader,
                device,
            )

            center_attr, center_delta = compute_integrated_gradients(
                model=model,
                image=image,
                label=ground_truth,
                device=device,
                n_steps=N_STEPS,
            )

            center_prediction = prediction_info(
                model,
                image,
                ground_truth,
                device,
            )

            center_signed, center_magnitude = attribution_arrays(center_attr)
            center_attributions[(epoch, image_index)] = center_signed.copy()

            center_cache[image_index] = {
                "image": image,
                "ground_truth": ground_truth,
                "target": ground_truth,
                "center_attr": center_attr,
                "center_delta": center_delta,
                "center_signed": center_signed,
                "center_magnitude": center_magnitude,
                "center_prediction": center_prediction,
            }

            print(
                f"  center [{image_number:02d}/{len(selected_indices)}] "
                f"image={image_index}, target={ground_truth}"
            )

        epoch_plane_sensitivities: List[float] = []
        epoch_plane_signed_sensitivities: List[float] = []
        epoch_plane_relative_l1: List[float] = []
        epoch_plane_top_k_overlap: List[float] = []
        epoch_plane_lambdas: List[float] = []
        epoch_plane_prediction_stability: List[float] = []
        epoch_center_correct: List[float] = []

        for plane_spec in plane_specs:
            plane_id = int(plane_spec["plane_id"])
            d1, d2 = scale_plane_directions_for_checkpoint(
                plane_spec,
                center_weights,
            )

            geometry = projected_plane_geometry(
                model=model,
                original_state=original_state,
                center_weights=center_weights,
                d1=d1,
                d2=d2,
                epsilon_alpha=epsilon_alpha,
                epsilon_beta=epsilon_beta,
                train_loader=train_loader,
                curvature_loader=curvature_loader,
                device=device,
            )

            print(
                f"\n  Plane {plane_id}: source={plane_spec['source']} | "
                f"lambda_max={geometry['lambda_max']:.6f} | "
                f"lambda_min={geometry['lambda_min']:.6f} | "
                f"anisotropy={geometry['anisotropy']:.6f}"
            )

            plane_image_sensitivities: List[float] = []
            plane_image_signed_sensitivities: List[float] = []
            plane_image_relative_l1: List[float] = []
            plane_image_top_k_overlap: List[float] = []
            plane_prediction_stability: List[float] = []

            for image_number, image_index in enumerate(selected_indices, start=1):
                cache = center_cache[image_index]
                image = cache["image"]
                target = int(cache["target"])
                ground_truth = int(cache["ground_truth"])
                center_attr = cache["center_attr"]
                center_delta = cache["center_delta"]
                center_prediction_info = cache["center_prediction"]

                perturbations = {
                    "plus_d1": center_weights + epsilon_alpha * d1,
                    "minus_d1": center_weights - epsilon_alpha * d1,
                    "plus_d2": center_weights + epsilon_beta * d2,
                    "minus_d2": center_weights - epsilon_beta * d2,
                }

                magnitude_maps: Dict[str, np.ndarray] = {
                    "center": cache["center_magnitude"],
                }
                metric_rows_for_figure: Dict[str, Dict[str, float]] = {
                    "center": {},
                }
                raw_attributions: Dict[str, np.ndarray] = {
                    "center": cache["center_signed"],
                }
                image_metric_rows: List[Dict[str, object]] = []

                for perturbation_name, perturbed_weights in perturbations.items():
                    prepare_model_state(
                        model,
                        original_state,
                        perturbed_weights,
                        train_loader,
                        device,
                    )

                    perturbed_attr, perturbed_delta = compute_integrated_gradients(
                        model=model,
                        image=image,
                        label=target,
                        device=device,
                        n_steps=N_STEPS,
                    )

                    perturbed_prediction_info = prediction_info(
                        model,
                        image,
                        target,
                        device,
                    )
                    metrics = compare_attributions(center_attr, perturbed_attr)
                    pert_signed, pert_magnitude = attribution_arrays(perturbed_attr)

                    magnitude_maps[perturbation_name] = pert_magnitude
                    metric_rows_for_figure[perturbation_name] = metrics
                    raw_attributions[perturbation_name] = pert_signed

                    row: Dict[str, object] = {
                        "experiment": EXPERIMENT_NAME,
                        "epoch": epoch,
                        "plane_id": plane_id,
                        "plane_source": plane_spec["source"],
                        "image_index": image_index,
                        "ground_truth": ground_truth,
                        "target": target,
                        "landscape_split": LANDSCAPE_SPLIT,
                        "bn_mode": BN_MODE,
                        "n_steps": N_STEPS,
                        "direction_seed": DIRECTION_SEED,
                        "direction_scale_mode": DIRECTION_SCALE_MODE,
                        "d1_norm": float(torch.linalg.vector_norm(d1).item()),
                        "d2_norm": float(torch.linalg.vector_norm(d2).item()),
                        "direction_cosine": plane_spec["direction_cosine"],
                        "perturbation": perturbation_name,
                        "epsilon_alpha": epsilon_alpha,
                        "epsilon_beta": epsilon_beta,
                        "center_loss": geometry["center_loss"],
                        "lambda_min": geometry["lambda_min"],
                        "lambda_max": geometry["lambda_max"],
                        "anisotropy": geometry["anisotropy"],
                        "center_prediction": center_prediction_info["prediction"],
                        "center_confidence": center_prediction_info["confidence"],
                        "center_target_probability": center_prediction_info["target_probability"],
                        "perturbed_prediction": perturbed_prediction_info["prediction"],
                        "perturbed_confidence": perturbed_prediction_info["confidence"],
                        "perturbed_target_probability": perturbed_prediction_info["target_probability"],
                        "prediction_unchanged": int(
                            center_prediction_info["prediction"]
                            == perturbed_prediction_info["prediction"]
                        ),
                        "center_correct": int(
                            center_prediction_info["prediction"] == ground_truth
                        ),
                        "perturbed_correct": int(
                            perturbed_prediction_info["prediction"] == ground_truth
                        ),
                        "center_ig_delta": convergence_delta_value(center_delta),
                        "perturbed_ig_delta": convergence_delta_value(perturbed_delta),
                        **metrics,
                    }

                    per_perturbation_rows.append(row)
                    image_metric_rows.append(row)

                magnitude_distances = np.asarray(
                    [float(row["magnitude_cosine_distance"]) for row in image_metric_rows],
                    dtype=np.float64,
                )
                signed_distances = np.asarray(
                    [float(row["signed_cosine_distance"]) for row in image_metric_rows],
                    dtype=np.float64,
                )
                relative_l1_values = np.asarray(
                    [float(row["relative_l1"]) for row in image_metric_rows],
                    dtype=np.float64,
                )
                top_k_values = np.asarray(
                    [float(row["top_k_overlap"]) for row in image_metric_rows],
                    dtype=np.float64,
                )
                prediction_unchanged_values = np.asarray(
                    [float(row["prediction_unchanged"]) for row in image_metric_rows],
                    dtype=np.float64,
                )

                image_summary = {
                    "experiment": EXPERIMENT_NAME,
                    "epoch": epoch,
                    "plane_id": plane_id,
                    "plane_source": plane_spec["source"],
                    "image_index": image_index,
                    "ground_truth": ground_truth,
                    "center_prediction": center_prediction_info["prediction"],
                    "center_confidence": center_prediction_info["confidence"],
                    "center_correct": int(
                        center_prediction_info["prediction"] == ground_truth
                    ),
                    "lambda_min": geometry["lambda_min"],
                    "lambda_max": geometry["lambda_max"],
                    "anisotropy": geometry["anisotropy"],
                    "mean_magnitude_cosine_distance": float(np.nanmean(magnitude_distances)),
                    "max_magnitude_cosine_distance": float(np.nanmax(magnitude_distances)),
                    "mean_signed_cosine_distance": float(np.nanmean(signed_distances)),
                    "max_signed_cosine_distance": float(np.nanmax(signed_distances)),
                    "mean_relative_l1": float(np.nanmean(relative_l1_values)),
                    "max_relative_l1": float(np.nanmax(relative_l1_values)),
                    "mean_top_k_overlap": float(np.nanmean(top_k_values)),
                    "prediction_stability": float(np.nanmean(prediction_unchanged_values)),
                }
                per_image_rows.append(image_summary)
                plane_image_sensitivities.append(
                    image_summary["mean_magnitude_cosine_distance"]
                )
                plane_image_signed_sensitivities.append(
                    image_summary["mean_signed_cosine_distance"]
                )
                plane_image_relative_l1.append(
                    image_summary["mean_relative_l1"]
                )
                plane_image_top_k_overlap.append(
                    image_summary["mean_top_k_overlap"]
                )
                plane_prediction_stability.append(
                    image_summary["prediction_stability"]
                )
                epoch_center_correct.append(image_summary["center_correct"])

                raw_path = (
                    RESULT_DIR
                    / "raw_attributions"
                    / f"epoch_{epoch:03d}"
                    / f"plane_{plane_id:02d}"
                    / f"image_{image_index:05d}.npz"
                )
                raw_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    raw_path,
                    center=raw_attributions["center"],
                    plus_d1=raw_attributions["plus_d1"],
                    minus_d1=raw_attributions["minus_d1"],
                    plus_d2=raw_attributions["plus_d2"],
                    minus_d2=raw_attributions["minus_d2"],
                    ground_truth=ground_truth,
                    center_prediction=center_prediction_info["prediction"],
                    epoch=epoch,
                    plane_id=plane_id,
                    image_index=image_index,
                )

                if SAVE_PERTURBATION_FIGURES:
                    figure_path = (
                        PLOT_DIR
                        / f"epoch_{epoch:03d}"
                        / f"plane_{plane_id:02d}"
                        / f"image_{image_index:05d}_ig_sensitivity.png"
                    )
                    save_perturbation_figure(
                        image=image,
                        magnitude_maps=magnitude_maps,
                        metric_rows=metric_rows_for_figure,
                        epoch=epoch,
                        plane_id=plane_id,
                        image_index=image_index,
                        target=target,
                        center_prediction=int(center_prediction_info["prediction"]),
                        lambda_max=float(geometry["lambda_max"]),
                        save_path=figure_path,
                    )

            plane_summary = {
                "experiment": EXPERIMENT_NAME,
                "epoch": epoch,
                "plane_id": plane_id,
                "plane_source": plane_spec["source"],
                "num_images": len(selected_indices),
                "lambda_min": geometry["lambda_min"],
                "lambda_max": geometry["lambda_max"],
                "anisotropy": geometry["anisotropy"],
                "center_loss": geometry["center_loss"],
                "epsilon_alpha": epsilon_alpha,
                "epsilon_beta": epsilon_beta,
                "direction_scale_mode": DIRECTION_SCALE_MODE,
                "d1_norm": float(torch.linalg.vector_norm(d1).item()),
                "d2_norm": float(torch.linalg.vector_norm(d2).item()),
                "mean_ig_sensitivity": float(np.nanmean(plane_image_sensitivities)),
                "mean_signed_ig_sensitivity": float(
                    np.nanmean(plane_image_signed_sensitivities)
                ),
                "mean_relative_l1": float(np.nanmean(plane_image_relative_l1)),
                "mean_top_k_overlap": float(np.nanmean(plane_image_top_k_overlap)),
                "std_ig_sensitivity_across_images": float(
                    np.nanstd(plane_image_sensitivities, ddof=1)
                    if len(plane_image_sensitivities) > 1
                    else 0.0
                ),
                "prediction_stability": float(np.nanmean(plane_prediction_stability)),
            }
            plane_summary_rows.append(plane_summary)
            epoch_plane_sensitivities.append(plane_summary["mean_ig_sensitivity"])
            epoch_plane_signed_sensitivities.append(
                plane_summary["mean_signed_ig_sensitivity"]
            )
            epoch_plane_relative_l1.append(plane_summary["mean_relative_l1"])
            epoch_plane_top_k_overlap.append(plane_summary["mean_top_k_overlap"])
            epoch_plane_lambdas.append(plane_summary["lambda_max"])
            epoch_plane_prediction_stability.append(plane_summary["prediction_stability"])

        epoch_summary = {
            "experiment": EXPERIMENT_NAME,
            "epoch": epoch,
            "num_images": len(selected_indices),
            "num_planes": len(plane_specs),
            "landscape_split": LANDSCAPE_SPLIT,
            "bn_mode": BN_MODE,
            "n_steps": N_STEPS,
            "epsilon_alpha": epsilon_alpha,
            "epsilon_beta": epsilon_beta,
            "mean_projected_lambda_max": float(np.nanmean(epoch_plane_lambdas)),
            "std_projected_lambda_max_across_planes": float(
                np.nanstd(epoch_plane_lambdas, ddof=1)
                if len(epoch_plane_lambdas) > 1
                else 0.0
            ),
            "lambda_max": float(np.nanmean(epoch_plane_lambdas)),
            "mean_ig_sensitivity": float(np.nanmean(epoch_plane_sensitivities)),
            "mean_signed_ig_sensitivity": float(
                np.nanmean(epoch_plane_signed_sensitivities)
            ),
            "mean_relative_l1": float(np.nanmean(epoch_plane_relative_l1)),
            "mean_top_k_overlap": float(np.nanmean(epoch_plane_top_k_overlap)),
            "std_ig_sensitivity": float(
                np.nanstd(epoch_plane_sensitivities, ddof=1)
                if len(epoch_plane_sensitivities) > 1
                else 0.0
            ),
            "prediction_stability": float(np.nanmean(epoch_plane_prediction_stability)),
            "selected_image_accuracy": float(np.nanmean(epoch_center_correct)),
        }
        epoch_summary_rows.append(epoch_summary)

        print("\nEpoch summary")
        print(f"  mean projected lambda_max: {epoch_summary['lambda_max']:.6f}")
        print(
            "  mean magnitude-map IG sensitivity: "
            f"{epoch_summary['mean_ig_sensitivity']:.6f}"
        )
        print(f"  across-plane IG std:      {epoch_summary['std_ig_sensitivity']:.6f}")
        print(f"  prediction stability:     {epoch_summary['prediction_stability']:.3f}")

    # Cross-epoch center-attribution drift remains independent of the plane
    # count because the center checkpoint is shared by all planes.
    cross_epoch_rows: List[Dict[str, object]] = []
    if len(EPOCHS) >= 2 and selected_indices is not None:
        first_epoch = EPOCHS[0]
        last_epoch = EPOCHS[-1]
        for image_index in selected_indices:
            first_tensor = torch.from_numpy(
                center_attributions[(first_epoch, image_index)]
            ).unsqueeze(0)
            last_tensor = torch.from_numpy(
                center_attributions[(last_epoch, image_index)]
            ).unsqueeze(0)
            cross_epoch_rows.append(
                {
                    "experiment": EXPERIMENT_NAME,
                    "first_epoch": first_epoch,
                    "last_epoch": last_epoch,
                    "image_index": image_index,
                    **compare_attributions(first_tensor, last_tensor),
                }
            )

    write_csv(RESULT_DIR / "per_perturbation_metrics.csv", per_perturbation_rows)
    write_csv(RESULT_DIR / "per_image_summary.csv", per_image_rows)
    write_csv(RESULT_DIR / "plane_summary.csv", plane_summary_rows)
    write_csv(RESULT_DIR / "epoch_summary.csv", epoch_summary_rows)
    write_csv(RESULT_DIR / "cross_epoch_ig_drift.csv", cross_epoch_rows)

    # Epoch-level plot: means across independent planes, with plane-to-plane
    # standard deviation as the uncertainty bar.
    epochs = np.asarray([int(row["epoch"]) for row in epoch_summary_rows])
    lambda_values = np.asarray([float(row["lambda_max"]) for row in epoch_summary_rows])
    lambda_std = np.asarray(
        [float(row["std_projected_lambda_max_across_planes"]) for row in epoch_summary_rows]
    )
    sensitivity_values = np.asarray(
        [float(row["mean_ig_sensitivity"]) for row in epoch_summary_rows]
    )
    sensitivity_std = np.asarray(
        [float(row["std_ig_sensitivity"]) for row in epoch_summary_rows]
    )

    figure, axis_left = plt.subplots(figsize=(8, 5))
    axis_left.errorbar(
        epochs,
        lambda_values,
        yerr=lambda_std,
        marker="o",
        capsize=4,
        label="Mean projected lambda_max",
    )
    axis_left.set_xlabel("Epoch")
    axis_left.set_ylabel("Projected test-loss curvature")
    axis_right = axis_left.twinx()
    axis_right.errorbar(
        epochs,
        sensitivity_values,
        yerr=sensitivity_std,
        marker="s",
        capsize=4,
        color="tab:orange",
        label="Mean local magnitude-map IG sensitivity",
    )
    axis_right.set_ylabel("Mean magnitude-map IG sensitivity: 1 - cosine")
    axis_left.grid(alpha=0.3)
    handles_left, labels_left = axis_left.get_legend_handles_labels()
    handles_right, labels_right = axis_right.get_legend_handles_labels()
    axis_left.legend(handles_left + handles_right, labels_left + labels_right, loc="best")
    figure.suptitle(f"Multi-plane loss curvature vs IG sensitivity\n{EXPERIMENT_NAME}")
    figure.tight_layout()
    figure.savefig(
        PLOT_DIR / "sharpness_vs_ig_sensitivity.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)

    # Plane-level scatter is the most direct diagnostic of whether the
    # relationship survives the choice of random 2D slice.
    scatter, scatter_axis = plt.subplots(figsize=(7, 5))
    for epoch in EPOCHS:
        rows = [row for row in plane_summary_rows if int(row["epoch"]) == epoch]
        scatter_axis.scatter(
            [float(row["lambda_max"]) for row in rows],
            [float(row["mean_ig_sensitivity"]) for row in rows],
            s=55,
            label=f"Epoch {epoch}",
        )
    scatter_axis.set_xlabel("Projected plane lambda_max")
    scatter_axis.set_ylabel("Mean magnitude-map IG sensitivity: 1 - cosine")
    scatter_axis.set_title("Plane-level curvature vs IG sensitivity")
    scatter_axis.grid(alpha=0.3)
    scatter_axis.legend()
    scatter.tight_layout()
    scatter.savefig(
        PLOT_DIR / "plane_curvature_vs_ig_sensitivity.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(scatter)

    print("\n" + "=" * 72)
    print("MULTI-PLANE EXPERIMENT COMPLETE")
    print("=" * 72)
    print(f"Results: {RESULT_DIR}")
    print(f"Plots:   {PLOT_DIR}")
    print(
        "Each plane has matched curvature and IG perturbations; inspect "
        "plane_summary.csv before making a pooled correlation claim."
    )


if __name__ == "__main__":
    main()
