#!/usr/bin/env python3
"""
run_grad_cam_weight_sensitivity_full.py

Matched multi-plane Grad-CAM sensitivity experiment.

This is the Grad-CAM counterpart to run_ig_weight_sensitivity_full.py.  For
each checkpoint and each fixed two-dimensional weight-space plane it:

  1. Uses the same center and four local perturbations:
       theta
       theta + epsilon_alpha * d1
       theta - epsilon_alpha * d1
       theta + epsilon_beta  * d2
       theta - epsilon_beta  * d2
  2. Recomputes the projected test-loss curvature in that plane.
  3. Computes Grad-CAM for the same fixed test images and target class.
  4. Measures Grad-CAM change relative to the center checkpoint.
  5. Writes per-perturbation, per-image, per-plane, and per-epoch summaries,
     raw maps, cross-epoch drift, and curvature-versus-sensitivity plots.

The script is intentionally configured to reuse the directions and selected
test indices saved by the IG run when they are available.  That makes the IG
and Grad-CAM comparisons matched rather than merely similar.

The default BatchNorm behavior matches the loss-landscape experiment:
BN_MODE="match_landscape" re-estimates BatchNorm statistics at every
weight-space point.  Set BN_MODE="checkpoint" to keep checkpoint buffers
fixed instead.
"""

from __future__ import annotations

import copy
import csv
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from resnet56_ll import (
    bn_reestimate,
    get_params_vector,
    set_params_vector,
    setup,
)


# =============================================================================
# CONFIGURATION
# =============================================================================

# Change these four optimizer-specific values when running another optimizer.
EXPERIMENT_NAME = "adam_run_2"
EPOCHS = [50, 100, 150, 200, 250, 300]
CHECKPOINT_DIR = Path("training/checkpoints/adam")
LANDSCAPE_DIR = Path("results/adam")

# Grad-CAM outputs are kept separate from the IG outputs.
RESULT_DIR = Path("results/grad_cam_weight_sensitivity") / EXPERIMENT_NAME
PLOT_DIR = Path("plots/grad_cam_weight_sensitivity") / EXPERIMENT_NAME

# Reuse the IG experiment's exact planes and image subset whenever possible.
REFERENCE_IG_RESULT_DIR = (
    Path("results/ig_weight_sensitivity") / EXPERIMENT_NAME
)
USE_REFERENCE_IG_DIRECTIONS = True
USE_REFERENCE_TEST_INDICES = True

# Use a balanced final sample: 10 images from each CIFAR-10 class = 100 images.
# Set EXPLICIT_TEST_INDICES to a list such as [0, 1, 2, 3, 4] to override.
EXPLICIT_TEST_INDICES: List[int] | None = None
IMAGES_PER_CLASS = 10

# Grad-CAM target layer.  The regular ResNet-56 used in this project exposes
# the final convolution as model.stage3[-1].conv2.  The layer3 alias is kept
# only for compatibility with older model definitions.
TARGET_LAYER_PREFERENCE = "stage3[-1].conv2"

# Ground-truth targets keep the class fixed even if a perturbation changes the
# predicted class.  This is the apples-to-apples choice for sensitivity.
TARGET_MODE = "ground_truth"

# Captum Grad-CAM maps are ReLU'd and upsampled to the 32x32 input resolution.
# Max normalization matches the project's existing Grad-CAM visualization and
# makes the map comparison focus on spatial organization.
NORMALIZE_GRADCAM_MAPS = True

# "match_landscape": re-estimate BN at center and every perturbation.
# "checkpoint": keep checkpoint BN buffers fixed.
BN_MODE = "match_landscape"
BN_BATCHES = 5
DETERMINISTIC_BN_REESTIMATION = True
BN_REESTIMATION_SEED = 20260924

# The standard 51x51 [-1, 1] landscape step used by the IG full run.
EPSILON_OVERRIDE: float | None = 0.04
DEFAULT_EPSILON = 0.04

# Directions are stored as unit vectors and rescaled at every checkpoint.
ORTHONORMALIZE_PLANES = True
DIRECTION_SCALE_MODE = "checkpoint_relative"
NUM_RANDOM_PLANES = 10
DIRECTION_SEED = 20260924

# Optional cap for curvature-loss evaluation.  None uses the complete test
# loader. Keep this fixed across epochs and planes if it is changed.
CURVATURE_MAX_BATCHES: int | None = None
CURVATURE_BATCH_SIZE = 128

# A full run creates 6 * 10 * 100 figures, so quantitative outputs and summary
# plots are enabled by default while per-perturbation figures are optional.
SAVE_PERTURBATION_FIGURES = False

TOP_K_FRACTION = 0.10
LANDSCAPE_SPLIT = "test_Z"


# =============================================================================
# BASIC UTILITIES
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
    """Select the first N examples from each class deterministically."""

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


def load_or_select_test_indices(test_set) -> List[int]:
    """Use the IG image subset when available, otherwise select a fixed subset."""

    if EXPLICIT_TEST_INDICES is not None:
        selected = list(EXPLICIT_TEST_INDICES)
        source = "explicit configuration"
    else:
        reference_path = REFERENCE_IG_RESULT_DIR / "selected_test_indices.json"
        if USE_REFERENCE_TEST_INDICES and reference_path.is_file():
            with reference_path.open("r", encoding="utf-8") as handle:
                selected = [int(index) for index in json.load(handle)]
            source = f"IG reference: {reference_path}"
        else:
            selected = select_balanced_indices(test_set, IMAGES_PER_CLASS)
            source = "new balanced selection"

    if not selected:
        raise RuntimeError("The selected Grad-CAM test-image list is empty.")

    if min(selected) < 0 or max(selected) >= len(test_set):
        raise IndexError(
            "The selected test indices are outside the current test dataset: "
            f"min={min(selected)}, max={max(selected)}, size={len(test_set)}"
        )

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULT_DIR / "selected_test_indices.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(selected, handle, indent=2)

    print(f"Selected {len(selected)} fixed test images ({source}).")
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
    """Jaccard overlap between the top-k Grad-CAM pixels."""

    a = np.asarray(array_a).reshape(-1)
    b = np.asarray(array_b).reshape(-1)

    if a.size != b.size:
        raise ValueError("Grad-CAM maps must have the same number of pixels.")

    k = max(1, int(round(fraction * a.size)))
    top_a = set(np.argpartition(a, -k)[-k:].tolist())
    top_b = set(np.argpartition(b, -k)[-k:].tolist())
    union = top_a | top_b

    if not union:
        return float("nan")

    return float(len(top_a & top_b) / len(union))


# =============================================================================
# GRAD-CAM COMPUTATION AND METRICS
# =============================================================================


def resolve_gradcam_target_layer(
    model: torch.nn.Module,
) -> Tuple[torch.nn.Module, str]:
    """Resolve the fixed final convolution used for all checkpoints."""

    if hasattr(model, "stage3"):
        stage3 = getattr(model, "stage3")
        layer = stage3[-1].conv2
        return layer, "stage3[-1].conv2"

    if hasattr(model, "layer3"):
        layer3 = getattr(model, "layer3")
        layer = layer3[-1].conv2
        return layer, "layer3[-1].conv2"

    raise AttributeError(
        "Could not resolve the Grad-CAM target layer. Expected "
        "model.stage3[-1].conv2 or model.layer3[-1].conv2."
    )


def normalize_gradcam_map(array: np.ndarray) -> np.ndarray:
    """Apply Grad-CAM ReLU and optional per-map max normalization."""

    result = np.maximum(np.asarray(array, dtype=np.float32), 0.0)

    if NORMALIZE_GRADCAM_MAPS:
        maximum = float(np.max(result)) if result.size else 0.0
        if maximum > 1e-12:
            result = result / maximum
        else:
            result = np.zeros_like(result)

    return result


def gradcam_map_array(attributions: torch.Tensor) -> np.ndarray:
    """Convert Captum's output to a normalized [H, W] NumPy map."""

    tensor = attributions.detach().cpu().float()

    # Expected Captum shape is [batch, 1, H, W] after channel summation.
    if tensor.ndim == 4:
        tensor = tensor[0]
    if tensor.ndim == 3:
        if tensor.shape[0] == 1:
            tensor = tensor[0]
        else:
            tensor = tensor.mean(dim=0)
    if tensor.ndim != 2:
        raise ValueError(
            f"Expected a 2-D Grad-CAM map after squeezing, got {tuple(tensor.shape)}."
        )

    return normalize_gradcam_map(tensor.numpy())


def compute_grad_cam(
    model: torch.nn.Module,
    target_layer: torch.nn.Module,
    image: torch.Tensor,
    target: int,
    device: torch.device,
) -> np.ndarray:
    """Compute standard target-class Grad-CAM at the input resolution.

    This is the same operation used by the earlier Grad-CAM implementation:
    capture the target-layer activations and target-score gradients, average
    gradients over spatial positions, weight the activations, sum channels,
    apply ReLU, and upsample to the input size.  Implementing it directly
    avoids requiring Captum just to run the full sensitivity experiment.
    """

    activations: Dict[str, torch.Tensor] = {}
    gradients: Dict[str, torch.Tensor] = {}

    def save_activations(_module, _inputs, output) -> None:
        if isinstance(output, tuple):
            output = output[0]
        activations["value"] = output

    def save_gradients(_module, _grad_input, grad_output) -> None:
        gradient = grad_output[0]
        if gradient is not None:
            gradients["value"] = gradient

    forward_handle = target_layer.register_forward_hook(save_activations)
    backward_handle = target_layer.register_full_backward_hook(save_gradients)

    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        input_tensor = image.unsqueeze(0).to(device)
        logits = model(input_tensor)
        score = logits[0, int(target)]
        score.backward()

        if "value" not in activations or "value" not in gradients:
            raise RuntimeError(
                "Grad-CAM hooks did not capture both activations and gradients."
            )

        activation = activations["value"]
        gradient = gradients["value"]
        channel_weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = (channel_weights * activation).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=image.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        return gradcam_map_array(cam)
    finally:
        forward_handle.remove()
        backward_handle.remove()
        model.zero_grad(set_to_none=True)


def compare_gradcam_maps(
    center_map: np.ndarray,
    perturbed_map: np.ndarray,
) -> Dict[str, float]:
    """Compare spatial Grad-CAM organization relative to the center map."""

    center = np.asarray(center_map, dtype=np.float64)
    perturbed = np.asarray(perturbed_map, dtype=np.float64)

    cosine = safe_cosine_similarity(center, perturbed)
    pearson = safe_pearson_correlation(center, perturbed)
    relative_l1 = float(
        np.abs(center - perturbed).sum()
        / (np.abs(center).sum() + 1e-12)
    )

    return {
        "cosine_similarity": cosine,
        "cosine_distance": 1.0 - cosine,
        "pearson_correlation": pearson,
        "relative_l1": relative_l1,
        "top_k_overlap": top_k_overlap(
            center,
            perturbed,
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


# =============================================================================
# WEIGHT-SPACE PLANES AND LOSS GEOMETRY
# =============================================================================


def reset_bn_reestimation_rng(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))


def filterwise_random_direction(
    model: torch.nn.Module,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Create the same Li-style filter-wise random direction as the IG run."""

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
        parameter_filters = parameter.detach().to(
            device=device,
            dtype=dtype,
        ).reshape(parameter.shape[0], -1)

        random_norm = torch.linalg.vector_norm(
            random_filters,
            dim=1,
            keepdim=True,
        )
        parameter_norm = torch.linalg.vector_norm(
            parameter_filters,
            dim=1,
            keepdim=True,
        )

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
            "Direction length does not match the model parameter vector: "
            f"{direction.numel()} vs {expected_length}."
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
        raise ValueError("The two plane directions are numerically collinear.")

    return d1_unit, d2 / d2_norm


def scale_plane_directions_for_checkpoint(
    plane_spec: Dict[str, object],
    center_weights: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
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
    result_dir: Path,
) -> List[Dict[str, object]]:
    """Load exact IG directions when available; otherwise generate them."""

    result_direction_dir = result_dir / "directions"
    result_direction_dir.mkdir(parents=True, exist_ok=True)
    reference_direction_dir = REFERENCE_IG_RESULT_DIR / "directions"
    planes: List[Dict[str, object]] = []

    def add_plane(
        plane_id: int,
        d1: torch.Tensor,
        d2: torch.Tensor,
        source: str,
    ) -> None:
        if d1.numel() != center_weights.numel() or d2.numel() != center_weights.numel():
            raise ValueError(
                f"Plane {plane_id} direction length does not match the model."
            )

        d1 = d1.to(device=center_weights.device, dtype=center_weights.dtype)
        d2 = d2.to(device=center_weights.device, dtype=center_weights.dtype)
        raw_cosine = safe_cosine_similarity(
            d1.detach().cpu().numpy(),
            d2.detach().cpu().numpy(),
        )
        d1, d2 = canonicalize_plane_directions(d1, d2)

        np.save(
            result_direction_dir / f"plane_{plane_id:02d}_d1.npy",
            d1.detach().cpu().numpy(),
        )
        np.save(
            result_direction_dir / f"plane_{plane_id:02d}_d2.npy",
            d2.detach().cpu().numpy(),
        )

        planes.append(
            {
                "plane_id": plane_id,
                "d1": d1,
                "d2": d2,
                "source": source,
                "d1_norm": float(torch.linalg.vector_norm(d1).item()),
                "d2_norm": float(torch.linalg.vector_norm(d2).item()),
                "raw_direction_cosine": raw_cosine,
                "direction_cosine": safe_cosine_similarity(
                    d1.detach().cpu().numpy(),
                    d2.detach().cpu().numpy(),
                ),
            }
        )

    reference_paths = [
        (
            reference_direction_dir / f"plane_{plane_id:02d}_d1.npy",
            reference_direction_dir / f"plane_{plane_id:02d}_d2.npy",
        )
        for plane_id in range(NUM_RANDOM_PLANES)
    ]
    reference_available = (
        USE_REFERENCE_IG_DIRECTIONS
        and all(d1_path.is_file() and d2_path.is_file() for d1_path, d2_path in reference_paths)
    )

    if reference_available:
        print(f"Reusing exact IG plane directions from {reference_direction_dir}")
        for plane_id, (d1_path, d2_path) in enumerate(reference_paths):
            add_plane(
                plane_id,
                torch.from_numpy(np.asarray(np.load(d1_path))).reshape(-1),
                torch.from_numpy(np.asarray(np.load(d2_path))).reshape(-1),
                "ig_reference",
            )
        return planes

    if USE_REFERENCE_IG_DIRECTIONS:
        print(
            "IG direction files were not complete; generating deterministic "
            "directions locally instead."
        )

    for plane_id in range(NUM_RANDOM_PLANES):
        d1 = filterwise_random_direction(
            model,
            seed=DIRECTION_SEED + 2 * plane_id,
            device=center_weights.device,
            dtype=center_weights.dtype,
        )
        d2 = filterwise_random_direction(
            model,
            seed=DIRECTION_SEED + 2 * plane_id + 1,
            device=center_weights.device,
            dtype=center_weights.dtype,
        )
        d2 = orthogonalize_direction(d2, d1)
        add_plane(plane_id, d1, d2, "generated_filterwise_random")

    return planes


def evaluate_loader_loss(
    model: torch.nn.Module,
    data_loader,
    device: torch.device,
) -> float:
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


def prepare_model_state(
    model: torch.nn.Module,
    original_state: Dict[str, torch.Tensor],
    parameter_vector: torch.Tensor,
    train_loader,
    device: torch.device,
) -> None:
    """Restore checkpoint state, set weights, calibrate BN, and enter eval mode."""

    model.load_state_dict(original_state, strict=True)
    set_params_vector(model, parameter_vector)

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
    """Compute the finite-difference 2x2 Hessian in one matched plane."""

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


def unnormalize_cifar_image(image: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(
        [0.4914, 0.4822, 0.4465],
        dtype=image.dtype,
    ).view(3, 1, 1)
    std = torch.tensor(
        [0.2470, 0.2435, 0.2616],
        dtype=image.dtype,
    ).view(3, 1, 1)

    display_image = (image.detach().cpu() * std + mean).clamp(0, 1)
    return display_image.permute(1, 2, 0).numpy()


def save_perturbation_figure(
    image: torch.Tensor,
    gradcam_maps: Dict[str, np.ndarray],
    metric_rows: Dict[str, Dict[str, float]],
    epoch: int,
    plane_id: int,
    image_index: int,
    target: int,
    center_prediction: int,
    lambda_max: float,
    target_layer_name: str,
    save_path: Path,
) -> None:
    display_image = unnormalize_cifar_image(image)
    ordered_names = ["center", "plus_d1", "minus_d1", "plus_d2", "minus_d2"]
    maximum = max(float(np.max(gradcam_maps[name])) for name in ordered_names)
    maximum = max(maximum, 1e-12)

    figure, axes = plt.subplots(2, 3, figsize=(13, 8))
    axes = axes.reshape(-1)

    axes[0].imshow(display_image)
    axes[0].set_title(f"Input\nGT={target}, Pred={center_prediction}")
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
        axes[panel_index].imshow(display_image)
        last_image = axes[panel_index].imshow(
            gradcam_maps[name],
            cmap="jet",
            alpha=0.55,
            vmin=0.0,
            vmax=maximum,
        )

        title = panel_titles[name]
        if name != "center":
            title += f"\n1-cos={metric_rows[name]['cosine_distance']:.3f}"
        axes[panel_index].set_title(title)
        axes[panel_index].axis("off")

    if last_image is not None:
        figure.colorbar(
            last_image,
            ax=axes[1:].tolist(),
            shrink=0.8,
            label="Normalized Grad-CAM",
        )

    figure.suptitle(
        "Grad-CAM sensitivity to local weight perturbations\n"
        f"{EXPERIMENT_NAME}, epoch {epoch}, plane {plane_id}, "
        f"image {image_index}, lambda_max={lambda_max:.3f}\n"
        f"target layer: {target_layer_name}"
    )
    figure.subplots_adjust(
        left=0.03,
        right=0.92,
        bottom=0.04,
        top=0.84,
        wspace=0.18,
        hspace=0.25,
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(save_path, dpi=250, bbox_inches="tight")
    plt.close(figure)


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_plane_configuration(plane_specs: List[Dict[str, object]]) -> None:
    with (RESULT_DIR / "plane_configuration.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(
            {
                "num_planes": len(plane_specs),
                "direction_seed": DIRECTION_SEED,
                "reference_ig_result_dir": str(REFERENCE_IG_RESULT_DIR),
                "use_reference_ig_directions": USE_REFERENCE_IG_DIRECTIONS,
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


# =============================================================================
# MAIN EXPERIMENT
# =============================================================================


def main() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    per_perturbation_rows: List[Dict[str, object]] = []
    per_image_rows: List[Dict[str, object]] = []
    plane_summary_rows: List[Dict[str, object]] = []
    epoch_summary_rows: List[Dict[str, object]] = []
    center_attributions: Dict[Tuple[int, int], np.ndarray] = {}

    selected_indices: List[int] | None = None
    plane_specs: List[Dict[str, object]] | None = None
    target_layer_name: str | None = None

    print("\n" + "=" * 72)
    print("MULTI-PLANE GRAD-CAM WEIGHT-SPACE SENSITIVITY EXPERIMENT")
    print("=" * 72)
    print(f"Experiment:       {EXPERIMENT_NAME}")
    print(f"Epochs:           {EPOCHS}")
    print(f"Random planes:    {NUM_RANDOM_PLANES}")
    print(f"Direction seed:   {DIRECTION_SEED}")
    print(f"BN mode:          {BN_MODE}")
    print(f"Target mode:      {TARGET_MODE}")
    print(f"Target layer:     {TARGET_LAYER_PREFERENCE}")
    print(f"Curvature split:  {LANDSCAPE_SPLIT}")

    for epoch in EPOCHS:
        checkpoint_path = CHECKPOINT_DIR / f"resnet56_epoch_{epoch}.pth"
        require_file(checkpoint_path)

        (
            model,
            _train_set,
            test_set,
            train_loader,
            test_loader,
            device,
        ) = setup(checkpoint_path)

        if selected_indices is None:
            selected_indices = load_or_select_test_indices(test_set)

        curvature_loader = (
            test_loader
            if test_loader is not None
            else DataLoader(
                test_set,
                batch_size=CURVATURE_BATCH_SIZE,
                shuffle=False,
                num_workers=0,
            )
        )

        original_state = copy.deepcopy(model.state_dict())
        center_weights = get_params_vector(model).clone()

        if plane_specs is None:
            plane_specs = load_or_generate_planes(
                model=model,
                center_weights=center_weights,
                result_dir=RESULT_DIR,
            )
            save_plane_configuration(plane_specs)

        if EPSILON_OVERRIDE is not None:
            epsilon_alpha = float(EPSILON_OVERRIDE)
            epsilon_beta = float(EPSILON_OVERRIDE)
        else:
            epsilon_alpha = DEFAULT_EPSILON
            epsilon_beta = DEFAULT_EPSILON

        target_layer, current_target_layer_name = resolve_gradcam_target_layer(model)
        if target_layer_name is None:
            target_layer_name = current_target_layer_name
        elif current_target_layer_name != target_layer_name:
            raise RuntimeError(
                "The Grad-CAM target layer changed across checkpoints: "
                f"{target_layer_name} -> {current_target_layer_name}"
            )

        print("\n" + "=" * 72)
        print(f"EPOCH {epoch}")
        print("=" * 72)
        print(f"epsilon alpha:    {epsilon_alpha:.6f}")
        print(f"epsilon beta:     {epsilon_beta:.6f}")
        print(f"Grad-CAM layer:   {target_layer_name}")

        # Center maps are shared by all planes, just like the center IG maps.
        center_cache: Dict[int, Dict[str, object]] = {}
        for image_number, image_index in enumerate(selected_indices, start=1):
            image, label = test_set[image_index]
            ground_truth = int(label.item())

            if TARGET_MODE != "ground_truth":
                raise ValueError(
                    "Only TARGET_MODE='ground_truth' is implemented by default."
                )
            target = ground_truth

            prepare_model_state(
                model,
                original_state,
                center_weights,
                train_loader,
                device,
            )
            center_map = compute_grad_cam(
                model,
                target_layer,
                image,
                target,
                device,
            )
            center_prediction = prediction_info(
                model,
                image,
                target,
                device,
            )

            center_attributions[(epoch, image_index)] = center_map.copy()
            center_cache[image_index] = {
                "image": image,
                "ground_truth": ground_truth,
                "target": target,
                "center_map": center_map,
                "center_prediction": center_prediction,
            }

            print(
                f"  center [{image_number:02d}/{len(selected_indices)}] "
                f"image={image_index}, target={target}"
            )

        epoch_plane_sensitivities: List[float] = []
        epoch_plane_pearsons: List[float] = []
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
            plane_image_pearsons: List[float] = []
            plane_image_relative_l1: List[float] = []
            plane_image_top_k_overlap: List[float] = []
            plane_prediction_stability: List[float] = []

            for image_number, image_index in enumerate(selected_indices, start=1):
                cache = center_cache[image_index]
                image = cache["image"]
                target = int(cache["target"])
                ground_truth = int(cache["ground_truth"])
                center_map = cache["center_map"]
                center_prediction_info = cache["center_prediction"]

                perturbations = {
                    "plus_d1": center_weights + epsilon_alpha * d1,
                    "minus_d1": center_weights - epsilon_alpha * d1,
                    "plus_d2": center_weights + epsilon_beta * d2,
                    "minus_d2": center_weights - epsilon_beta * d2,
                }

                gradcam_maps: Dict[str, np.ndarray] = {"center": center_map}
                metric_rows_for_figure: Dict[str, Dict[str, float]] = {"center": {}}
                image_metric_rows: List[Dict[str, object]] = []

                for perturbation_name, perturbed_weights in perturbations.items():
                    prepare_model_state(
                        model,
                        original_state,
                        perturbed_weights,
                        train_loader,
                        device,
                    )

                    perturbed_map = compute_grad_cam(
                        model,
                        target_layer,
                        image,
                        target,
                        device,
                    )
                    perturbed_prediction_info = prediction_info(
                        model,
                        image,
                        target,
                        device,
                    )
                    metrics = compare_gradcam_maps(center_map, perturbed_map)

                    gradcam_maps[perturbation_name] = perturbed_map
                    metric_rows_for_figure[perturbation_name] = metrics

                    row: Dict[str, object] = {
                        "experiment": EXPERIMENT_NAME,
                        "epoch": epoch,
                        "plane_id": plane_id,
                        "plane_source": plane_spec["source"],
                        "image_index": image_index,
                        "ground_truth": ground_truth,
                        "target": target,
                        "target_mode": TARGET_MODE,
                        "target_layer": target_layer_name,
                        "maps_normalized": NORMALIZE_GRADCAM_MAPS,
                        "landscape_split": LANDSCAPE_SPLIT,
                        "bn_mode": BN_MODE,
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
                        **metrics,
                    }

                    per_perturbation_rows.append(row)
                    image_metric_rows.append(row)

                    print(
                        f"    image={image_index} {perturbation_name:9s} | "
                        f"1-cos={metrics['cosine_distance']:.4f} | "
                        f"top-k={metrics['top_k_overlap']:.3f} | "
                        f"pred same={row['prediction_unchanged']}"
                    )

                cosine_distances = np.asarray(
                    [float(row["cosine_distance"]) for row in image_metric_rows],
                    dtype=np.float64,
                )
                pearsons = np.asarray(
                    [float(row["pearson_correlation"]) for row in image_metric_rows],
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
                    "target": target,
                    "target_layer": target_layer_name,
                    "center_prediction": center_prediction_info["prediction"],
                    "center_confidence": center_prediction_info["confidence"],
                    "center_correct": int(
                        center_prediction_info["prediction"] == ground_truth
                    ),
                    "lambda_min": geometry["lambda_min"],
                    "lambda_max": geometry["lambda_max"],
                    "anisotropy": geometry["anisotropy"],
                    "mean_grad_cam_sensitivity": float(np.nanmean(cosine_distances)),
                    "max_grad_cam_sensitivity": float(np.nanmax(cosine_distances)),
                    "mean_pearson_correlation": float(np.nanmean(pearsons)),
                    "mean_relative_l1": float(np.nanmean(relative_l1_values)),
                    "max_relative_l1": float(np.nanmax(relative_l1_values)),
                    "mean_top_k_overlap": float(np.nanmean(top_k_values)),
                    "prediction_stability": float(
                        np.nanmean(prediction_unchanged_values)
                    ),
                }
                per_image_rows.append(image_summary)

                plane_image_sensitivities.append(
                    image_summary["mean_grad_cam_sensitivity"]
                )
                plane_image_pearsons.append(
                    image_summary["mean_pearson_correlation"]
                )
                plane_image_relative_l1.append(image_summary["mean_relative_l1"])
                plane_image_top_k_overlap.append(image_summary["mean_top_k_overlap"])
                plane_prediction_stability.append(image_summary["prediction_stability"])
                epoch_center_correct.append(image_summary["center_correct"])

                raw_path = (
                    RESULT_DIR
                    / "raw_grad_cam_maps"
                    / f"epoch_{epoch:03d}"
                    / f"plane_{plane_id:02d}"
                    / f"image_{image_index:05d}.npz"
                )
                raw_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    raw_path,
                    center=gradcam_maps["center"],
                    plus_d1=gradcam_maps["plus_d1"],
                    minus_d1=gradcam_maps["minus_d1"],
                    plus_d2=gradcam_maps["plus_d2"],
                    minus_d2=gradcam_maps["minus_d2"],
                    ground_truth=ground_truth,
                    target=target,
                    center_prediction=center_prediction_info["prediction"],
                    epoch=epoch,
                    plane_id=plane_id,
                    image_index=image_index,
                    maps_normalized=NORMALIZE_GRADCAM_MAPS,
                )

                if SAVE_PERTURBATION_FIGURES:
                    figure_path = (
                        PLOT_DIR
                        / f"epoch_{epoch:03d}"
                        / f"plane_{plane_id:02d}"
                        / f"image_{image_index:05d}_grad_cam_sensitivity.png"
                    )
                    save_perturbation_figure(
                        image=image,
                        gradcam_maps=gradcam_maps,
                        metric_rows=metric_rows_for_figure,
                        epoch=epoch,
                        plane_id=plane_id,
                        image_index=image_index,
                        target=target,
                        center_prediction=int(center_prediction_info["prediction"]),
                        lambda_max=float(geometry["lambda_max"]),
                        target_layer_name=target_layer_name,
                        save_path=figure_path,
                    )

            plane_summary = {
                "experiment": EXPERIMENT_NAME,
                "epoch": epoch,
                "plane_id": plane_id,
                "plane_source": plane_spec["source"],
                "num_images": len(selected_indices),
                "target_layer": target_layer_name,
                "lambda_min": geometry["lambda_min"],
                "lambda_max": geometry["lambda_max"],
                "anisotropy": geometry["anisotropy"],
                "center_loss": geometry["center_loss"],
                "epsilon_alpha": epsilon_alpha,
                "epsilon_beta": epsilon_beta,
                "direction_scale_mode": DIRECTION_SCALE_MODE,
                "d1_norm": float(torch.linalg.vector_norm(d1).item()),
                "d2_norm": float(torch.linalg.vector_norm(d2).item()),
                "mean_grad_cam_sensitivity": float(
                    np.nanmean(plane_image_sensitivities)
                ),
                "mean_pearson_correlation": float(np.nanmean(plane_image_pearsons)),
                "mean_relative_l1": float(np.nanmean(plane_image_relative_l1)),
                "mean_top_k_overlap": float(np.nanmean(plane_image_top_k_overlap)),
                "std_grad_cam_sensitivity_across_images": float(
                    np.nanstd(plane_image_sensitivities, ddof=1)
                    if len(plane_image_sensitivities) > 1
                    else 0.0
                ),
                "prediction_stability": float(
                    np.nanmean(plane_prediction_stability)
                ),
            }
            plane_summary_rows.append(plane_summary)
            epoch_plane_sensitivities.append(
                plane_summary["mean_grad_cam_sensitivity"]
            )
            epoch_plane_pearsons.append(plane_summary["mean_pearson_correlation"])
            epoch_plane_relative_l1.append(plane_summary["mean_relative_l1"])
            epoch_plane_top_k_overlap.append(plane_summary["mean_top_k_overlap"])
            epoch_plane_lambdas.append(plane_summary["lambda_max"])
            epoch_plane_prediction_stability.append(
                plane_summary["prediction_stability"]
            )

        epoch_summary = {
            "experiment": EXPERIMENT_NAME,
            "epoch": epoch,
            "num_images": len(selected_indices),
            "num_planes": len(plane_specs),
            "target_layer": target_layer_name,
            "landscape_split": LANDSCAPE_SPLIT,
            "bn_mode": BN_MODE,
            "target_mode": TARGET_MODE,
            "maps_normalized": NORMALIZE_GRADCAM_MAPS,
            "epsilon_alpha": epsilon_alpha,
            "epsilon_beta": epsilon_beta,
            "mean_projected_lambda_max": float(np.nanmean(epoch_plane_lambdas)),
            "std_projected_lambda_max_across_planes": float(
                np.nanstd(epoch_plane_lambdas, ddof=1)
                if len(epoch_plane_lambdas) > 1
                else 0.0
            ),
            "lambda_max": float(np.nanmean(epoch_plane_lambdas)),
            "mean_grad_cam_sensitivity": float(
                np.nanmean(epoch_plane_sensitivities)
            ),
            "mean_pearson_correlation": float(np.nanmean(epoch_plane_pearsons)),
            "mean_relative_l1": float(np.nanmean(epoch_plane_relative_l1)),
            "mean_top_k_overlap": float(np.nanmean(epoch_plane_top_k_overlap)),
            "std_grad_cam_sensitivity": float(
                np.nanstd(epoch_plane_sensitivities, ddof=1)
                if len(epoch_plane_sensitivities) > 1
                else 0.0
            ),
            "prediction_stability": float(
                np.nanmean(epoch_plane_prediction_stability)
            ),
            "selected_image_accuracy": float(np.nanmean(epoch_center_correct)),
        }
        epoch_summary_rows.append(epoch_summary)

        print("\nEpoch summary")
        print(f"  mean projected lambda_max: {epoch_summary['lambda_max']:.6f}")
        print(
            "  mean Grad-CAM sensitivity: "
            f"{epoch_summary['mean_grad_cam_sensitivity']:.6f}"
        )
        print(
            "  across-plane Grad-CAM std: "
            f"{epoch_summary['std_grad_cam_sensitivity']:.6f}"
        )
        print(f"  prediction stability:       {epoch_summary['prediction_stability']:.3f}")

    # Cross-epoch center-map drift, independent of the number of planes.
    cross_epoch_rows: List[Dict[str, object]] = []
    if len(EPOCHS) >= 2 and selected_indices is not None:
        first_epoch = EPOCHS[0]
        last_epoch = EPOCHS[-1]
        for image_index in selected_indices:
            first_map = center_attributions[(first_epoch, image_index)]
            last_map = center_attributions[(last_epoch, image_index)]
            cross_epoch_rows.append(
                {
                    "experiment": EXPERIMENT_NAME,
                    "first_epoch": first_epoch,
                    "last_epoch": last_epoch,
                    "image_index": image_index,
                    "target_layer": target_layer_name,
                    **compare_gradcam_maps(first_map, last_map),
                }
            )

    write_csv(RESULT_DIR / "per_perturbation_metrics.csv", per_perturbation_rows)
    write_csv(RESULT_DIR / "per_image_summary.csv", per_image_rows)
    write_csv(RESULT_DIR / "plane_summary.csv", plane_summary_rows)
    write_csv(RESULT_DIR / "epoch_summary.csv", epoch_summary_rows)
    write_csv(RESULT_DIR / "cross_epoch_grad_cam_drift.csv", cross_epoch_rows)

    # Epoch-level plot: means across independent planes with across-plane SD.
    epochs = np.asarray([int(row["epoch"]) for row in epoch_summary_rows])
    lambda_values = np.asarray(
        [float(row["lambda_max"]) for row in epoch_summary_rows]
    )
    lambda_std = np.asarray(
        [
            float(row["std_projected_lambda_max_across_planes"])
            for row in epoch_summary_rows
        ]
    )
    sensitivity_values = np.asarray(
        [float(row["mean_grad_cam_sensitivity"]) for row in epoch_summary_rows]
    )
    sensitivity_std = np.asarray(
        [float(row["std_grad_cam_sensitivity"]) for row in epoch_summary_rows]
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
        label="Mean Grad-CAM sensitivity",
    )
    axis_right.set_ylabel("Mean Grad-CAM sensitivity: 1 - cosine")
    axis_left.grid(alpha=0.3)
    handles_left, labels_left = axis_left.get_legend_handles_labels()
    handles_right, labels_right = axis_right.get_legend_handles_labels()
    axis_left.legend(
        handles_left + handles_right,
        labels_left + labels_right,
        loc="best",
    )
    figure.suptitle(
        f"Multi-plane loss curvature vs Grad-CAM sensitivity\n{EXPERIMENT_NAME}"
    )
    figure.tight_layout()
    figure.savefig(
        PLOT_DIR / "sharpness_vs_grad_cam_sensitivity.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)

    # Plane-level scatter: the direct test of whether the relationship survives
    # the choice of random 2-D slice.
    scatter, scatter_axis = plt.subplots(figsize=(7, 5))
    for epoch in EPOCHS:
        rows = [row for row in plane_summary_rows if int(row["epoch"]) == epoch]
        scatter_axis.scatter(
            [float(row["lambda_max"]) for row in rows],
            [float(row["mean_grad_cam_sensitivity"]) for row in rows],
            s=55,
            label=f"Epoch {epoch}",
        )
    scatter_axis.set_xlabel("Projected plane lambda_max")
    scatter_axis.set_ylabel("Mean Grad-CAM sensitivity: 1 - cosine")
    scatter_axis.set_title("Plane-level curvature vs Grad-CAM sensitivity")
    scatter_axis.grid(alpha=0.3)
    scatter_axis.legend()
    scatter.tight_layout()
    scatter.savefig(
        PLOT_DIR / "plane_curvature_vs_grad_cam_sensitivity.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(scatter)

    print("\n" + "=" * 72)
    print("MULTI-PLANE GRAD-CAM EXPERIMENT COMPLETE")
    print("=" * 72)
    print(f"Results: {RESULT_DIR}")
    print(f"Plots:   {PLOT_DIR}")
    print(
        "Each plane has matched curvature and Grad-CAM perturbations; inspect "
        "plane_summary.csv before making a pooled correlation claim."
    )


if __name__ == "__main__":
    main()
