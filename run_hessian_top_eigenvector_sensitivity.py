#!/usr/bin/env python3
"""
Compare attribution sensitivity with full-Hessian sharpness.

At every requested checkpoint this script:

  1. Uses the same deterministic training-loss subset and HVP definition as
     analyze_hessian_sharpness.py.
  2. Runs matrix-free Lanczos to estimate the largest Hessian eigenvalue and
     reconstruct its associated eigenvector.
  3. Perturbs the checkpoint weights in the positive and negative top-Hessian
     directions.
  4. Recomputes Integrated Gradients, Grad-CAM, or both on fixed CIFAR-10 test
     images.
  5. Measures the explanation change relative to the unperturbed checkpoint.
  6. Saves per-image, per-epoch, eigenvector, and plotting outputs.

The central matched comparison is:

    lambda_max(H(theta))  <->  attribution sensitivity(theta +/- delta*v1)

where v1 is the estimated top Hessian eigenvector.  This is different from
the earlier random-plane experiment: the perturbation direction is now the
same direction that defines the reported full-Hessian sharpness.

The Hessian objective follows analyze_hessian_sharpness.py:

  - CIFAR-10 training data
  - deterministic normalized inputs
  - a fixed subset of training examples
  - mean cross-entropy loss
  - model.eval(), so BatchNorm uses checkpoint running statistics
  - matrix-free Hessian-vector products

Attribution evaluation uses fixed CIFAR-10 test images and ground-truth
targets.  BatchNorm is also kept in eval mode during the weight perturbations;
no BatchNorm re-estimation is performed.  This keeps the attribution
perturbation protocol consistent with the Hessian script.

Example: IG sensitivity for Adam

    python3 run_hessian_top_eigenvector_sensitivity.py \
        --checkpoint-dir training/checkpoints/adam \
        --hessian-subset-dir results/hessian_sharpness/regular_resnet56_adam \
        --output-dir results/hessian_attribution_sensitivity/adam_ig \
        --epochs 100 150 200 250 300 \
        --method ig \
        --hessian-max-samples 1024 \
        --lanczos-steps 20 \
        --device mps

Example: Grad-CAM sensitivity for the same checkpoints

    python3 run_hessian_top_eigenvector_sensitivity.py \
        --checkpoint-dir training/checkpoints/adam \
        --hessian-subset-dir results/hessian_sharpness/regular_resnet56_adam \
        --output-dir results/hessian_attribution_sensitivity/adam_gradcam \
        --epochs 100 150 200 250 300 \
        --method gradcam \
        --device mps

CPU is the safest device for second-order autograd.  MPS can be selected when
the existing Hessian script already runs correctly there.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset

from resnet56 import ResNet


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


# =============================================================================
# Command-line configuration
# =============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare IG/Grad-CAM weight sensitivity with full-Hessian "
            "top-eigenvector sharpness."
        )
    )

    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("training/checkpoints/adam"),
        help="Directory containing resnet56_epoch_<epoch>.pth checkpoints.",
    )
    parser.add_argument(
        "--hessian-subset-dir",
        type=Path,
        default=None,
        help=(
            "Existing analyze_hessian_sharpness output directory containing "
            "subset_indices.npy. Pass this to reuse the exact Hessian subset."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/hessian_attribution_sensitivity"),
        help="Directory for all new outputs.",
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
        help="Checkpoint epochs to analyze.",
    )
    parser.add_argument(
        "--method",
        choices=("ig", "gradcam", "both"),
        default="ig",
        help="Attribution method to evaluate.",
    )

    # Hessian settings.  These intentionally mirror the attached Hessian
    # script so that the resulting lambda_max values are comparable.
    parser.add_argument(
        "--hessian-max-samples",
        type=int,
        default=1024,
        help=(
            "Number of fixed training examples for the Hessian. Use 0 for "
            "all 50,000 examples."
        ),
    )
    parser.add_argument(
        "--hessian-batch-size",
        type=int,
        default=128,
        help="Batch size for Hessian-vector products.",
    )
    parser.add_argument(
        "--lanczos-steps",
        type=int,
        default=20,
        help="Number of matrix-free Lanczos steps.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for subset selection and the Lanczos start vector.",
    )

    # Attribution settings.
    parser.add_argument(
        "--attribution-indices-file",
        type=Path,
        default=None,
        help=(
            "Optional JSON or NPY file containing fixed test-set indices. "
            "If omitted, the first --images-per-class examples from each "
            "class are selected deterministically."
        ),
    )
    parser.add_argument(
        "--images-per-class",
        type=int,
        default=10,
        help="Number of balanced test images per CIFAR-10 class.",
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
            "Relative weight perturbation radius. The actual displacement "
            "is epsilon * ||theta||_2 in the top eigenvector direction."
        ),
    )
    parser.add_argument(
        "--top-k-fraction",
        type=float,
        default=0.10,
        help="Fraction of pixels used by the top-k overlap metric.",
    )
    parser.add_argument(
        "--save-maps",
        action="store_true",
        help="Save center, plus-direction, and minus-direction maps per epoch.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="cpu",
        help="Computation device. CPU is the safest HVP default.",
    )

    return parser.parse_args()


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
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
# Dataset and checkpoint utilities
# =============================================================================


def make_cifar_datasets(args: argparse.Namespace):
    """Create the same deterministic normalized CIFAR-10 datasets as the
    original Hessian script.
    """

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root=str(args.data_root),
        train=True,
        download=True,
        transform=transform,
    )
    test_set = torchvision.datasets.CIFAR10(
        root=str(args.data_root),
        train=False,
        download=True,
        transform=transform,
    )
    return train_set, test_set


def load_indices_file(path: Path) -> List[int]:
    """Load either JSON or NumPy index files."""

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


def select_balanced_test_indices(
    test_set,
    images_per_class: int,
) -> List[int]:
    """Select the first fixed number of test images from every class."""

    if images_per_class <= 0:
        raise ValueError("--images-per-class must be positive.")

    selected: List[int] = []
    counts = {class_id: 0 for class_id in range(10)}

    for index in range(len(test_set)):
        _, label = test_set[index]
        label_int = int(label)

        if counts[label_int] < images_per_class:
            selected.append(index)
            counts[label_int] += 1

        if all(count == images_per_class for count in counts.values()):
            break

    if not all(count == images_per_class for count in counts.values()):
        raise RuntimeError(f"Could not build a balanced test subset: {counts}")

    return selected


def prepare_fixed_subsets(
    args: argparse.Namespace,
    train_set,
    test_set,
) -> Tuple[DataLoader, int, List[int]]:
    """Prepare the fixed Hessian loader and fixed attribution indices.

    If --hessian-subset-dir is supplied, its subset_indices.npy is reused.
    This is important: using a different training subset changes the Hessian
    objective and makes the new lambda_max values not exactly comparable with
    the previous run.
    """

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.hessian_subset_dir is not None:
        source_path = args.hessian_subset_dir / "subset_indices.npy"
        if not source_path.is_file():
            raise FileNotFoundError(
                "The requested Hessian subset directory does not contain "
                f"subset_indices.npy: {source_path}"
            )
        hessian_indices = load_indices_file(source_path)
    elif args.hessian_max_samples > 0:
        generator = torch.Generator().manual_seed(args.seed)
        hessian_indices = torch.randperm(
            len(train_set),
            generator=generator,
        )[: args.hessian_max_samples].tolist()
    else:
        hessian_indices = list(range(len(train_set)))

    if args.hessian_max_samples > 0 and len(hessian_indices) != args.hessian_max_samples:
        raise ValueError(
            "The Hessian subset length does not match --hessian-max-samples: "
            f"{len(hessian_indices)} versus {args.hessian_max_samples}."
        )

    if min(hessian_indices) < 0 or max(hessian_indices) >= len(train_set):
        raise IndexError("A Hessian subset index is outside the training dataset.")

    np.save(
        args.output_dir / "hessian_subset_indices.npy",
        np.asarray(hessian_indices, dtype=np.int64),
    )

    hessian_loader = DataLoader(
        Subset(train_set, hessian_indices),
        batch_size=args.hessian_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    if args.attribution_indices_file is not None:
        attribution_indices = load_indices_file(args.attribution_indices_file)
        attribution_source = str(args.attribution_indices_file)
    else:
        attribution_indices = select_balanced_test_indices(
            test_set,
            args.images_per_class,
        )
        attribution_source = "deterministic first examples per class"

    if min(attribution_indices) < 0 or max(attribution_indices) >= len(test_set):
        raise IndexError("An attribution index is outside the test dataset.")

    with (args.output_dir / "attribution_indices.json").open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(attribution_indices, handle, indent=2)

    with (args.output_dir / "subset_metadata.json").open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            {
                "hessian_source": (
                    str(args.hessian_subset_dir / "subset_indices.npy")
                    if args.hessian_subset_dir is not None
                    else "generated with torch.randperm"
                ),
                "hessian_examples": len(hessian_indices),
                "attribution_source": attribution_source,
                "attribution_examples": len(attribution_indices),
            },
            handle,
            indent=2,
        )

    return hessian_loader, len(hessian_indices), attribution_indices


def checkpoint_path(checkpoint_dir: Path, epoch: int) -> Path:
    candidates = [
        checkpoint_dir / f"resnet56_epoch_{epoch}.pth",
        checkpoint_dir / f"epoch_{epoch}.pth",
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    expected = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(
        f"Could not find checkpoint for epoch {epoch}. Tried: {expected}"
    )


def load_checkpoint(
    model: torch.nn.Module,
    path: Path,
    device: torch.device,
) -> None:
    """Load the checkpoint formats used by the project."""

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
            key[len("module."):]: value
            for key, value in state_dict.items()
        }

    model.load_state_dict(state_dict, strict=True)
    model.eval()


def clone_state_dict(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    """Make an independent copy of parameters and BatchNorm buffers."""

    return {
        key: value.detach().clone()
        for key, value in model.state_dict().items()
    }


# =============================================================================
# Parameter-vector and loss utilities
# =============================================================================


def flatten_tensors(tensors: Iterable[torch.Tensor]) -> torch.Tensor:
    return torch.cat([tensor.reshape(-1) for tensor in tensors])


def vector_to_parameter_views(
    vector: torch.Tensor,
    parameters: Sequence[torch.nn.Parameter],
) -> List[torch.Tensor]:
    """Split one flat vector into views shaped like model parameters."""

    pieces: List[torch.Tensor] = []
    offset = 0

    for parameter in parameters:
        count = parameter.numel()
        pieces.append(vector[offset : offset + count].view_as(parameter))
        offset += count

    if offset != vector.numel():
        raise ValueError(
            f"Vector length {vector.numel()} does not match parameter length {offset}."
        )

    return pieces


def model_parameter_vector(
    parameters: Sequence[torch.nn.Parameter],
) -> torch.Tensor:
    return flatten_tensors([parameter.detach() for parameter in parameters])


@torch.no_grad()
def set_parameter_vector(
    parameters: Sequence[torch.nn.Parameter],
    vector: torch.Tensor,
) -> None:
    """Copy a flat vector into the model parameters without building a graph."""

    offset = 0
    for parameter in parameters:
        count = parameter.numel()
        parameter.copy_(vector[offset : offset + count].view_as(parameter))
        offset += count

    if offset != vector.numel():
        raise ValueError("Parameter vector length does not match the model.")


def restore_checkpoint_state(
    model: torch.nn.Module,
    checkpoint_state: Dict[str, torch.Tensor],
) -> None:
    """Restore both weights and non-parameter buffers such as BatchNorm."""

    model.load_state_dict(checkpoint_state, strict=True)
    model.eval()


def evaluate_loss(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Evaluate the mean loss over the complete fixed Hessian subset."""

    model.eval()
    total_loss = 0.0
    total_examples = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)
            count = labels.numel()
            total_loss += float(loss.item()) * count
            total_examples += count

    if total_examples == 0:
        raise RuntimeError("The Hessian loader contained no examples.")

    return total_loss / total_examples


def make_hvp_function(
    model: torch.nn.Module,
    parameters: Sequence[torch.nn.Parameter],
    loader: DataLoader,
    total_examples: int,
    criterion: nn.Module,
    device: torch.device,
):
    """Return a matrix-free function computing H(theta) @ vector.

    The loss is averaged over batches with example-count weights, matching the
    full-subset mean loss used by the original Hessian script.
    """

    def hessian_vector_product(vector: torch.Tensor) -> torch.Tensor:
        vector_parts = vector_to_parameter_views(vector, parameters)
        accumulated = torch.zeros_like(vector)

        model.eval()

        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            first_derivatives = torch.autograd.grad(
                loss,
                parameters,
                create_graph=True,
                allow_unused=False,
            )

            directional_gradient = torch.zeros(
                (),
                device=device,
                dtype=vector.dtype,
            )
            for gradient, vector_part in zip(first_derivatives, vector_parts):
                directional_gradient = directional_gradient + (
                    gradient * vector_part
                ).sum()

            second_derivatives = torch.autograd.grad(
                directional_gradient,
                parameters,
                retain_graph=False,
                allow_unused=False,
            )

            batch_hvp = flatten_tensors(second_derivatives).detach()
            batch_weight = labels.numel() / total_examples
            accumulated.add_(batch_hvp, alpha=batch_weight)

            del logits
            del loss
            del first_derivatives
            del directional_gradient
            del second_derivatives

        model.zero_grad(set_to_none=True)
        return accumulated

    return hessian_vector_product


# =============================================================================
# Lanczos top eigenpair
# =============================================================================


def lanczos_top_eigenpair(
    hvp,
    dimension: int,
    steps: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, object]:
    """Estimate the largest Hessian eigenvalue and reconstruct its vector.

    Lanczos only calls HVPs.  It never constructs the dense Hessian, which is
    essential because the model has hundreds of thousands of parameters.
    """

    if steps < 2:
        raise ValueError("--lanczos-steps must be at least 2.")

    torch.manual_seed(seed)
    q = torch.randn(dimension, device=device, dtype=dtype)
    q = q / torch.linalg.vector_norm(q)

    previous_q = torch.zeros_like(q)
    previous_beta = torch.zeros((), device=device, dtype=dtype)

    basis: List[torch.Tensor] = []
    diagonal: List[torch.Tensor] = []
    off_diagonal: List[torch.Tensor] = []

    for iteration in range(steps):
        z = hvp(q)

        if iteration > 0:
            z = z - previous_beta * previous_q

        alpha = torch.dot(q, z)
        z = z - alpha * q

        # Full reorthogonalization is more stable than relying only on the
        # three-term Lanczos recurrence when eigenvalues are clustered.
        for _ in range(2):
            for basis_vector in basis:
                z = z - torch.dot(basis_vector, z) * basis_vector

        beta = torch.linalg.vector_norm(z)

        basis.append(q.detach().clone())
        diagonal.append(alpha.detach())

        if float(beta.item()) < 1e-7 or iteration == steps - 1:
            break

        off_diagonal.append(beta.detach())
        previous_q = q
        previous_beta = beta
        q = z / beta

    tridiagonal = torch.diag(torch.stack(diagonal))
    if off_diagonal:
        off = torch.stack(off_diagonal)
        tridiagonal = tridiagonal + torch.diag(off, diagonal=1)
        tridiagonal = tridiagonal + torch.diag(off, diagonal=-1)

    ritz_values, ritz_vectors = torch.linalg.eigh(tridiagonal.detach().cpu())
    basis_matrix = torch.stack(basis, dim=1).detach().cpu()

    # The eigenvectors of the small tridiagonal matrix provide coefficients
    # for reconstructing approximate eigenvectors in the original parameter
    # space: v ~= Q @ z.
    top_vector_cpu = basis_matrix @ ritz_vectors[:, -1]
    top_vector_cpu = top_vector_cpu / torch.linalg.vector_norm(top_vector_cpu)
    top_vector = top_vector_cpu.to(device=device, dtype=dtype)

    # Use one extra HVP to assess how well the Ritz vector satisfies Hv=lambda v.
    h_top = hvp(top_vector)
    rayleigh = torch.dot(top_vector, h_top)
    residual = torch.linalg.vector_norm(h_top - rayleigh * top_vector)
    residual_relative = residual / torch.maximum(
        torch.abs(rayleigh),
        torch.tensor(1e-12, device=device, dtype=dtype),
    )

    return {
        "top_eigenvalue": float(ritz_values[-1].item()),
        "rayleigh_quotient": float(rayleigh.item()),
        "relative_residual": float(residual_relative.item()),
        "minimum_ritz_value": float(ritz_values[0].item()),
        "ritz_values": ritz_values.numpy(),
        "top_vector": top_vector.detach(),
        "iterations": len(ritz_values),
    }


# =============================================================================
# Attribution maps and comparison metrics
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


def top_k_overlap(a: np.ndarray, b: np.ndarray, fraction: float) -> float:
    a_flat = np.asarray(a).reshape(-1)
    b_flat = np.asarray(b).reshape(-1)
    if a_flat.size != b_flat.size:
        raise ValueError("Attribution maps must have equal sizes.")

    k = max(1, int(round(fraction * a_flat.size)))
    top_a = set(np.argpartition(a_flat, -k)[-k:].tolist())
    top_b = set(np.argpartition(b_flat, -k)[-k:].tolist())
    union = top_a | top_b
    if not union:
        return float("nan")
    return float(len(top_a & top_b) / len(union))


def compare_primary_maps(
    center_map: np.ndarray,
    perturbed_map: np.ndarray,
    top_k_fraction_value: float,
) -> Dict[str, float]:
    """Compare the spatial organization of two explanation maps."""

    cosine = safe_cosine(center_map, perturbed_map)
    return {
        "cosine_similarity": cosine,
        "cosine_distance": 1.0 - cosine,
        "pearson_correlation": safe_pearson(center_map, perturbed_map),
        "relative_l1": float(
            np.abs(center_map - perturbed_map).sum()
            / (np.abs(center_map).sum() + 1e-12)
        ),
        "top_k_overlap": top_k_overlap(
            center_map,
            perturbed_map,
            top_k_fraction_value,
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


def attribution_arrays(
    attribution: torch.Tensor,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert IG output into signed [C,H,W] and magnitude [H,W] arrays."""

    signed = attribution.detach().cpu().float().squeeze(0).numpy()
    if signed.ndim != 3:
        raise ValueError(f"Expected [C,H,W] attribution, got {signed.shape}.")
    magnitude = np.abs(signed).sum(axis=0)
    return signed, magnitude


def compute_ig_map(
    model: torch.nn.Module,
    image: torch.Tensor,
    target: int,
    device: torch.device,
    steps: int,
) -> Dict[str, object]:
    """Compute Integrated Gradients using the project's existing helper."""

    # Import lazily so Grad-CAM-only runs do not need to import the IG module
    # until IG is actually requested.
    from integrated_gradients import compute_integrated_gradients

    attribution, convergence_delta = compute_integrated_gradients(
        model=model,
        image=image,
        label=target,
        device=device,
        n_steps=steps,
    )
    signed, magnitude = attribution_arrays(attribution)

    return {
        "primary_map": magnitude,
        "signed_map": signed,
        "convergence_error": float(
            convergence_delta.detach().cpu().float().abs().mean().item()
        ),
    }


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
    if maximum > 1e-12:
        result = result / maximum
    else:
        result = np.zeros_like(result)
    return result


def compute_gradcam_map(
    model: torch.nn.Module,
    target_layer: torch.nn.Module,
    image: torch.Tensor,
    target: int,
    device: torch.device,
) -> Dict[str, object]:
    """Compute target-class Grad-CAM at the 32x32 input resolution."""

    activations: Dict[str, torch.Tensor] = {}
    gradients: Dict[str, torch.Tensor] = {}

    def save_activations(_module, _inputs, output) -> None:
        if isinstance(output, tuple):
            output = output[0]
        activations["value"] = output

    def save_gradients(_module, _grad_input, grad_output) -> None:
        if grad_output[0] is not None:
            gradients["value"] = grad_output[0]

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
        primary_map = normalize_gradcam_map(cam.detach().cpu().float().numpy()[0, 0])

        return {
            "primary_map": primary_map,
            "signed_map": None,
            "convergence_error": float("nan"),
        }
    finally:
        forward_handle.remove()
        backward_handle.remove()
        model.zero_grad(set_to_none=True)


def compute_attribution_map(
    method: str,
    model: torch.nn.Module,
    target_layer: torch.nn.Module | None,
    image: torch.Tensor,
    target: int,
    device: torch.device,
    ig_steps: int,
) -> Dict[str, object]:
    if method == "ig":
        return compute_ig_map(model, image, target, device, ig_steps)
    if method == "gradcam":
        if target_layer is None:
            raise RuntimeError("Grad-CAM target layer was not initialized.")
        return compute_gradcam_map(model, target_layer, image, target, device)
    raise ValueError(f"Unknown attribution method: {method}")


# =============================================================================
# Per-epoch experiment
# =============================================================================


def evaluate_top_direction_loss_response(
    model: torch.nn.Module,
    parameters: Sequence[torch.nn.Parameter],
    checkpoint_state: Dict[str, torch.Tensor],
    center_vector: torch.Tensor,
    top_vector: torch.Tensor,
    center_loss: float,
    hessian_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epsilon: float,
) -> Dict[str, float | torch.Tensor]:
    """Measure the actual loss response to the same +/- top-direction move."""

    parameter_norm = torch.linalg.vector_norm(center_vector)
    displacement_norm = float(epsilon * parameter_norm.item())
    displacement = displacement_norm * top_vector

    restore_checkpoint_state(model, checkpoint_state)
    set_parameter_vector(parameters, center_vector + displacement)
    plus_loss = evaluate_loss(model, hessian_loader, criterion, device)

    restore_checkpoint_state(model, checkpoint_state)
    set_parameter_vector(parameters, center_vector - displacement)
    minus_loss = evaluate_loss(model, hessian_loader, criterion, device)

    restore_checkpoint_state(model, checkpoint_state)

    if displacement_norm > 0.0:
        symmetric_curvature = (
            plus_loss - 2.0 * center_loss + minus_loss
        ) / (displacement_norm ** 2)
        directional_slope = (plus_loss - minus_loss) / (2.0 * displacement_norm)
    else:
        symmetric_curvature = float("nan")
        directional_slope = float("nan")

    return {
        "parameter_norm": float(parameter_norm.item()),
        "perturbation_norm": displacement_norm,
        "plus_loss": float(plus_loss),
        "minus_loss": float(minus_loss),
        "plus_loss_change": float(plus_loss - center_loss),
        "minus_loss_change": float(minus_loss - center_loss),
        "symmetric_directional_curvature": float(symmetric_curvature),
        "directional_slope": float(directional_slope),
        "displacement": displacement.detach(),
    }


def evaluate_epoch_attributions(
    args: argparse.Namespace,
    model: torch.nn.Module,
    parameters: Sequence[torch.nn.Parameter],
    checkpoint_state: Dict[str, torch.Tensor],
    center_vector: torch.Tensor,
    top_vector: torch.Tensor,
    epoch: int,
    attribution_indices: Sequence[int],
    test_set,
    methods: Sequence[str],
    target_layer: torch.nn.Module | None,
    device: torch.device,
    loss_metadata: Dict[str, float | torch.Tensor],
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Compute center and +/- top-eigenvector explanations for one epoch."""

    # Each method receives its own cache because IG and Grad-CAM have different
    # map definitions, although the image and model checkpoint are identical.
    center_cache: Dict[str, Dict[int, Dict[str, object]]] = {
        method: {} for method in methods
    }
    per_image_rows: List[Dict[str, object]] = []
    epoch_rows: List[Dict[str, object]] = []
    map_buffers: Dict[str, Dict[str, List[np.ndarray]]] = {
        method: {
            "center": [],
            "plus_top_eigenvector": [],
            "minus_top_eigenvector": [],
        }
        for method in methods
    }

    # Center explanations are computed once per image and reused for both
    # positive and negative perturbation comparisons.
    for image_index in attribution_indices:
        image, label = test_set[int(image_index)]
        target = int(label)

        restore_checkpoint_state(model, checkpoint_state)
        set_parameter_vector(parameters, center_vector)
        center_prediction = prediction_info(model, image, target, device)

        for method in methods:
            center_result = compute_attribution_map(
                method=method,
                model=model,
                target_layer=target_layer,
                image=image,
                target=target,
                device=device,
                ig_steps=args.ig_steps,
            )
            center_cache[method][int(image_index)] = {
                "image": image,
                "target": target,
                "center_prediction": center_prediction,
                "center_result": center_result,
            }
            map_buffers[method]["center"].append(
                np.asarray(center_result["primary_map"], dtype=np.float32)
            )

    perturbations = {
        "plus_top_eigenvector": center_vector + loss_metadata["displacement"],
        "minus_top_eigenvector": center_vector - loss_metadata["displacement"],
    }

    for perturbation_name, perturbed_vector in perturbations.items():
        if not isinstance(perturbed_vector, torch.Tensor):
            raise TypeError("The perturbation vector must be a torch tensor.")

        for image_index in attribution_indices:
            image_cache_by_method = {
                method: center_cache[method][int(image_index)]
                for method in methods
            }
            image = image_cache_by_method[methods[0]]["image"]
            target = int(image_cache_by_method[methods[0]]["target"])

            restore_checkpoint_state(model, checkpoint_state)
            set_parameter_vector(parameters, perturbed_vector)
            perturbed_prediction = prediction_info(model, image, target, device)

            for method in methods:
                center_result = image_cache_by_method[method]["center_result"]
                perturbed_result = compute_attribution_map(
                    method=method,
                    model=model,
                    target_layer=target_layer,
                    image=image,
                    target=target,
                    device=device,
                    ig_steps=args.ig_steps,
                )

                center_map = np.asarray(center_result["primary_map"])
                perturbed_map = np.asarray(perturbed_result["primary_map"])
                metrics = compare_primary_maps(
                    center_map,
                    perturbed_map,
                    args.top_k_fraction,
                )

                center_prediction = image_cache_by_method[method]["center_prediction"]
                row: Dict[str, object] = {
                    "method": method,
                    "epoch": int(epoch),
                    "image_index": int(image_index),
                    "target": target,
                    "perturbation": perturbation_name,
                    "lambda_max": float(loss_metadata["lambda_max"]),
                    "rayleigh_quotient": float(loss_metadata["rayleigh_quotient"]),
                    "eigenvector_relative_residual": float(
                        loss_metadata["eigenvector_relative_residual"]
                    ),
                    "center_loss": float(loss_metadata["center_loss"]),
                    "parameter_norm": float(loss_metadata["parameter_norm"]),
                    "perturbation_norm": float(loss_metadata["perturbation_norm"]),
                    "relative_epsilon": float(args.epsilon),
                    "center_prediction": int(center_prediction["prediction"]),
                    "perturbed_prediction": int(perturbed_prediction["prediction"]),
                    "center_target_probability": float(
                        center_prediction["target_probability"]
                    ),
                    "perturbed_target_probability": float(
                        perturbed_prediction["target_probability"]
                    ),
                    "prediction_unchanged": int(
                        center_prediction["prediction"]
                        == perturbed_prediction["prediction"]
                    ),
                    "center_correct": int(
                        center_prediction["prediction"] == target
                    ),
                    "perturbed_correct": int(
                        perturbed_prediction["prediction"] == target
                    ),
                    "ig_convergence_error": float(
                        perturbed_result.get("convergence_error", float("nan"))
                    ),
                }
                row.update(metrics)
                per_image_rows.append(row)

                map_buffers[method][perturbation_name].append(
                    np.asarray(perturbed_result["primary_map"], dtype=np.float32)
                )

    restore_checkpoint_state(model, checkpoint_state)

    for method in methods:
        method_rows = [row for row in per_image_rows if row["method"] == method]
        sensitivity_values = np.asarray(
            [float(row["cosine_distance"]) for row in method_rows],
            dtype=np.float64,
        )
        pearson_values = np.asarray(
            [float(row["pearson_correlation"]) for row in method_rows],
            dtype=np.float64,
        )
        l1_values = np.asarray(
            [float(row["relative_l1"]) for row in method_rows],
            dtype=np.float64,
        )
        overlap_values = np.asarray(
            [float(row["top_k_overlap"]) for row in method_rows],
            dtype=np.float64,
        )
        unchanged_values = np.asarray(
            [float(row["prediction_unchanged"]) for row in method_rows],
            dtype=np.float64,
        )

        def nanmean(values: np.ndarray) -> float:
            valid = values[~np.isnan(values)]
            return float(np.mean(valid)) if valid.size else float("nan")

        def nanstd(values: np.ndarray) -> float:
            valid = values[~np.isnan(values)]
            return float(np.std(valid, ddof=1)) if valid.size > 1 else float("nan")

        epoch_rows.append(
            {
                "method": method,
                "epoch": int(epoch),
                "num_images": len(attribution_indices),
                "num_perturbations_per_image": 2,
                "lambda_max": float(loss_metadata["lambda_max"]),
                "rayleigh_quotient": float(loss_metadata["rayleigh_quotient"]),
                "eigenvector_relative_residual": float(
                    loss_metadata["eigenvector_relative_residual"]
                ),
                "lambda_min_ritz": float(loss_metadata["lambda_min_ritz"]),
                "center_loss": float(loss_metadata["center_loss"]),
                "plus_loss": float(loss_metadata["plus_loss"]),
                "minus_loss": float(loss_metadata["minus_loss"]),
                "plus_loss_change": float(loss_metadata["plus_loss_change"]),
                "minus_loss_change": float(loss_metadata["minus_loss_change"]),
                "symmetric_directional_curvature": float(
                    loss_metadata["symmetric_directional_curvature"]
                ),
                "parameter_norm": float(loss_metadata["parameter_norm"]),
                "perturbation_norm": float(loss_metadata["perturbation_norm"]),
                "relative_epsilon": float(args.epsilon),
                "mean_sensitivity": nanmean(sensitivity_values),
                "std_sensitivity": nanstd(sensitivity_values),
                "mean_pearson_correlation": nanmean(pearson_values),
                "mean_relative_l1": nanmean(l1_values),
                "mean_top_k_overlap": nanmean(overlap_values),
                "prediction_stability": nanmean(unchanged_values),
                "mean_ig_convergence_error": nanmean(
                    np.asarray(
                        [float(row["ig_convergence_error"]) for row in method_rows],
                        dtype=np.float64,
                    )
                ),
            }
        )

        if args.save_maps:
            np.savez_compressed(
                args.output_dir / f"maps_{method}_epoch_{epoch}.npz",
                image_indices=np.asarray(attribution_indices, dtype=np.int64),
                center=np.asarray(map_buffers[method]["center"], dtype=np.float32),
                plus_top_eigenvector=np.asarray(
                    map_buffers[method]["plus_top_eigenvector"],
                    dtype=np.float32,
                ),
                minus_top_eigenvector=np.asarray(
                    map_buffers[method]["minus_top_eigenvector"],
                    dtype=np.float32,
                ),
            )

    return per_image_rows, epoch_rows


# =============================================================================
# Output utilities
# =============================================================================


def write_csv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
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


def add_relative_epoch_metrics(
    epoch_rows: Sequence[Dict[str, object]],
) -> None:
    """Add values relative to the first analyzed epoch for each method.

    The raw quantities remain untouched.  Relative values are only for
    visualizing trajectories with a common dimensionless scale.  Sensitivity
    error bars are divided by the same first-epoch sensitivity so their
    uncertainty is transformed consistently.
    """

    methods = sorted({str(row["method"]) for row in epoch_rows})

    for method in methods:
        rows = sorted(
            [row for row in epoch_rows if row["method"] == method],
            key=lambda row: int(row["epoch"]),
        )
        if not rows:
            continue

        first_lambda = float(rows[0]["lambda_max"])
        first_sensitivity = float(rows[0]["mean_sensitivity"])

        lambda_valid = np.isfinite(first_lambda) and abs(first_lambda) > 1e-12
        sensitivity_valid = (
            np.isfinite(first_sensitivity)
            and abs(first_sensitivity) > 1e-12
        )

        for row in rows:
            current_lambda = float(row["lambda_max"])
            current_sensitivity = float(row["mean_sensitivity"])
            current_std = float(row["std_sensitivity"])

            row["relative_lambda_max"] = (
                current_lambda / first_lambda
                if lambda_valid
                else float("nan")
            )
            row["relative_mean_sensitivity"] = (
                current_sensitivity / first_sensitivity
                if sensitivity_valid
                else float("nan")
            )
            row["relative_std_sensitivity"] = (
                current_std / abs(first_sensitivity)
                if sensitivity_valid
                else float("nan")
            )


def save_summary_plots(
    output_dir: Path,
    epoch_rows: Sequence[Dict[str, object]],
) -> None:
    methods = sorted({str(row["method"]) for row in epoch_rows})

    for method in methods:
        rows = sorted(
            [row for row in epoch_rows if row["method"] == method],
            key=lambda row: int(row["epoch"]),
        )
        epochs = np.asarray([int(row["epoch"]) for row in rows])
        lambda_max = np.asarray([float(row["lambda_max"]) for row in rows])
        sensitivity = np.asarray(
            [float(row["mean_sensitivity"]) for row in rows]
        )
        sensitivity_std = np.asarray(
            [float(row["std_sensitivity"]) for row in rows]
        )

        # -------------------------------------------------------------
        # Raw/unnormalized trajectory plot
        # -------------------------------------------------------------

        fig, left_axis = plt.subplots(figsize=(9, 5.5))
        right_axis = left_axis.twinx()

        left_axis.plot(
            epochs,
            lambda_max,
            marker="o",
            linewidth=2,
            color="tab:blue",
            label=r"Full Hessian $\lambda_{\max}$",
        )
        right_axis.errorbar(
            epochs,
            sensitivity,
            yerr=sensitivity_std,
            marker="s",
            linewidth=2,
            capsize=4,
            color="tab:orange",
            label=f"{method} sensitivity",
        )

        left_axis.set_xlabel("Epoch")
        left_axis.set_ylabel(r"Largest Hessian eigenvalue $\lambda_{\max}$")
        right_axis.set_ylabel("Attribution sensitivity: 1 - cosine")
        left_axis.set_title(
            f"Unnormalized full-Hessian sharpness vs {method} sensitivity"
        )
        left_axis.grid(True, alpha=0.3)

        left_handles, left_labels = left_axis.get_legend_handles_labels()
        right_handles, right_labels = right_axis.get_legend_handles_labels()
        left_axis.legend(
            left_handles + right_handles,
            left_labels + right_labels,
            loc="best",
        )

        fig.tight_layout()
        fig.savefig(
            output_dir / f"lambda_max_vs_{method}_sensitivity_unnormalized.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

        # -------------------------------------------------------------
        # Relative trajectory plot
        # -------------------------------------------------------------

        relative_lambda = np.asarray(
            [float(row["relative_lambda_max"]) for row in rows]
        )
        relative_sensitivity = np.asarray(
            [float(row["relative_mean_sensitivity"]) for row in rows]
        )
        relative_sensitivity_std = np.asarray(
            [float(row["relative_std_sensitivity"]) for row in rows]
        )
        first_epoch = int(epochs[0])

        fig, axis = plt.subplots(figsize=(9, 5.5))
        axis.plot(
            epochs,
            relative_lambda,
            marker="o",
            linewidth=2,
            color="tab:blue",
            label=r"Relative full-Hessian $\lambda_{\max}$",
        )
        axis.errorbar(
            epochs,
            relative_sensitivity,
            yerr=relative_sensitivity_std,
            marker="s",
            linewidth=2,
            capsize=4,
            color="tab:orange",
            label=f"Relative {method} sensitivity",
        )
        axis.axhline(
            1.0,
            color="black",
            linestyle="--",
            linewidth=1,
            alpha=0.5,
            label=f"Epoch {first_epoch} baseline",
        )
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Value relative to first analyzed epoch")
        axis.set_title(
            f"Relative full-Hessian sharpness vs {method} sensitivity\n"
            f"Baseline: epoch {first_epoch}"
        )
        axis.grid(True, alpha=0.3)
        axis.legend(loc="best")
        fig.tight_layout()
        fig.savefig(
            output_dir / f"lambda_max_vs_{method}_sensitivity_relative.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

        # -------------------------------------------------------------
        # Raw sharpness-versus-sensitivity scatter plot
        # -------------------------------------------------------------

        fig, axis = plt.subplots(figsize=(7, 5.5))
        axis.errorbar(
            lambda_max,
            sensitivity,
            yerr=sensitivity_std,
            fmt="o",
            capsize=4,
            color="tab:purple",
        )
        for epoch, x_value, y_value in zip(epochs, lambda_max, sensitivity):
            axis.annotate(
                str(epoch),
                (x_value, y_value),
                xytext=(5, 5),
                textcoords="offset points",
            )
        axis.set_xlabel(r"Full Hessian $\lambda_{\max}$")
        axis.set_ylabel("Attribution sensitivity: 1 - cosine")
        axis.set_title(f"Hessian sharpness vs {method} sensitivity")
        axis.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(
            output_dir / f"lambda_max_scatter_{method}.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

        # -------------------------------------------------------------
        # Separate prediction-stability plot
        # -------------------------------------------------------------

        prediction_stability = np.asarray(
            [float(row["prediction_stability"]) for row in rows]
        )

        fig, axis = plt.subplots(figsize=(8, 5.0))
        axis.plot(
            epochs,
            prediction_stability,
            marker="D",
            linewidth=2,
            color="tab:green",
            label="Prediction stability",
        )
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Prediction stability")
        axis.set_ylim(0.0, 1.02)
        axis.set_title(
            f"Prediction stability under top-Hessian perturbations\n{method}"
        )
        axis.grid(True, alpha=0.3)
        axis.legend(loc="best")
        fig.tight_layout()
        fig.savefig(
            output_dir / f"prediction_stability_vs_epoch_{method}.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)


# =============================================================================
# Main driver
# =============================================================================


def main() -> None:
    args = parse_args()

    if args.epsilon <= 0.0:
        raise ValueError("--epsilon must be positive.")
    if not 0.0 < args.top_k_fraction <= 1.0:
        raise ValueError("--top-k-fraction must be in (0, 1].")
    if args.hessian_batch_size <= 0:
        raise ValueError("--hessian-batch-size must be positive.")
    if args.ig_steps <= 0:
        raise ValueError("--ig-steps must be positive.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    device = choose_device(args.device)
    methods = ["ig", "gradcam"] if args.method == "both" else [args.method]

    train_set, test_set = make_cifar_datasets(args)
    hessian_loader, hessian_count, attribution_indices = prepare_fixed_subsets(
        args,
        train_set,
        test_set,
    )

    criterion = nn.CrossEntropyLoss(reduction="mean")
    model = ResNet(num_classes=10, n=9).to(device)
    parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]
    dimension = sum(parameter.numel() for parameter in parameters)
    dtype = next(model.parameters()).dtype

    target_layer = resolve_gradcam_layer(model) if "gradcam" in methods else None

    print(f"Using device: {device}")
    print(f"Hessian training examples: {hessian_count}")
    print(f"Attribution test images: {len(attribution_indices)}")
    print(f"Attribution methods: {', '.join(methods)}")
    print(f"Trainable Hessian parameters: {dimension:,}")
    print(f"Lanczos steps: {args.lanczos_steps}")
    print(f"Relative perturbation radius: {args.epsilon}")

    all_per_image_rows: List[Dict[str, object]] = []
    all_epoch_rows: List[Dict[str, object]] = []
    eigenvectors: List[np.ndarray] = []
    eigenvector_epochs: List[int] = []
    ritz_values_by_epoch: Dict[str, np.ndarray] = {}

    for epoch in sorted(set(args.epochs)):
        path = checkpoint_path(args.checkpoint_dir, epoch)
        print(f"\nEpoch {epoch}: loading {path}")

        load_checkpoint(model, path, device)
        checkpoint_state = clone_state_dict(model)
        center_vector = model_parameter_vector(parameters)
        center_loss = evaluate_loss(model, hessian_loader, criterion, device)

        hvp = make_hvp_function(
            model=model,
            parameters=parameters,
            loader=hessian_loader,
            total_examples=hessian_count,
            criterion=criterion,
            device=device,
        )

        eigenpair = lanczos_top_eigenpair(
            hvp=hvp,
            dimension=dimension,
            steps=args.lanczos_steps,
            seed=args.seed,
            device=device,
            dtype=dtype,
        )
        top_vector = eigenpair["top_vector"]
        if not isinstance(top_vector, torch.Tensor):
            raise TypeError("Lanczos did not return a tensor eigenvector.")

        loss_metadata = evaluate_top_direction_loss_response(
            model=model,
            parameters=parameters,
            checkpoint_state=checkpoint_state,
            center_vector=center_vector,
            top_vector=top_vector,
            center_loss=center_loss,
            hessian_loader=hessian_loader,
            criterion=criterion,
            device=device,
            epsilon=args.epsilon,
        )
        loss_metadata.update(
            {
                "epoch": int(epoch),
                "lambda_max": float(eigenpair["top_eigenvalue"]),
                "rayleigh_quotient": float(eigenpair["rayleigh_quotient"]),
                "eigenvector_relative_residual": float(
                    eigenpair["relative_residual"]
                ),
                "lambda_min_ritz": float(eigenpair["minimum_ritz_value"]),
                "center_loss": float(center_loss),
            }
        )

        print(f"  center loss:             {center_loss:.6f}")
        print(f"  lambda_max (Ritz):       {eigenpair['top_eigenvalue']:.6f}")
        print(f"  Rayleigh quotient:       {eigenpair['rayleigh_quotient']:.6f}")
        print(f"  eigenvector rel. resid.: {eigenpair['relative_residual']:.6e}")
        print(f"  parameter norm:          {loss_metadata['parameter_norm']:.6f}")
        print(f"  perturbation norm:       {loss_metadata['perturbation_norm']:.6f}")
        print(
            "  symmetric directional curvature: "
            f"{loss_metadata['symmetric_directional_curvature']:.6f}"
        )

        eigenvectors.append(top_vector.detach().cpu().numpy().astype(np.float32))
        eigenvector_epochs.append(int(epoch))
        ritz_values_by_epoch[str(epoch)] = np.asarray(eigenpair["ritz_values"])

        per_image_rows, epoch_rows = evaluate_epoch_attributions(
            args=args,
            model=model,
            parameters=parameters,
            checkpoint_state=checkpoint_state,
            center_vector=center_vector,
            top_vector=top_vector,
            epoch=epoch,
            attribution_indices=attribution_indices,
            test_set=test_set,
            methods=methods,
            target_layer=target_layer,
            device=device,
            loss_metadata=loss_metadata,
        )
        all_per_image_rows.extend(per_image_rows)
        all_epoch_rows.extend(epoch_rows)

        for row in epoch_rows:
            print(
                f"  {row['method']} sensitivity: "
                f"{float(row['mean_sensitivity']):.6f} "
                f"+/- {float(row['std_sensitivity']):.6f}"
            )

    add_relative_epoch_metrics(all_epoch_rows)

    write_csv(args.output_dir / "per_image_sensitivity.csv", all_per_image_rows)
    write_csv(args.output_dir / "epoch_summary.csv", all_epoch_rows)
    save_summary_plots(args.output_dir, all_epoch_rows)

    np.save(
        args.output_dir / "top_hessian_eigenvectors.npy",
        np.asarray(eigenvectors, dtype=np.float32),
    )
    np.save(
        args.output_dir / "top_hessian_eigenvector_epochs.npy",
        np.asarray(eigenvector_epochs, dtype=np.int64),
    )
    np.savez(
        args.output_dir / "lanczos_ritz_values.npz",
        **{
            f"epoch_{epoch}": values
            for epoch, values in ritz_values_by_epoch.items()
        },
    )

    with (args.output_dir / "run_config.json").open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            {
                "checkpoint_dir": str(args.checkpoint_dir),
                "hessian_subset_dir": (
                    str(args.hessian_subset_dir)
                    if args.hessian_subset_dir is not None
                    else None
                ),
                "output_dir": str(args.output_dir),
                "epochs": sorted(set(args.epochs)),
                "method": args.method,
                "hessian_max_samples": args.hessian_max_samples,
                "hessian_batch_size": args.hessian_batch_size,
                "lanczos_steps": args.lanczos_steps,
                "seed": args.seed,
                "epsilon": args.epsilon,
                "ig_steps": args.ig_steps,
                "images_per_class": args.images_per_class,
                "attribution_indices_file": (
                    str(args.attribution_indices_file)
                    if args.attribution_indices_file is not None
                    else None
                ),
                "device": str(device),
                "loss_objective": "mean cross entropy on fixed CIFAR-10 training subset",
                "batchnorm_protocol": "checkpoint running statistics; model.eval(); no BN re-estimation",
                "perturbation_direction": "Lanczos top Hessian eigenvector",
                "perturbation_radius": "epsilon * ||theta||_2",
            },
            handle,
            indent=2,
        )

    print("\nSaved:")
    print(f"  {args.output_dir / 'per_image_sensitivity.csv'}")
    print(f"  {args.output_dir / 'epoch_summary.csv'}")
    print(f"  {args.output_dir / 'top_hessian_eigenvectors.npy'}")
    print(f"  {args.output_dir / 'lanczos_ritz_values.npz'}")
    print(f"  {args.output_dir / 'run_config.json'}")
    for method in methods:
        print(
            f"  {args.output_dir / f'lambda_max_vs_{method}_sensitivity_unnormalized.png'}"
        )
        print(
            f"  {args.output_dir / f'lambda_max_vs_{method}_sensitivity_relative.png'}"
        )
        print(
            f"  {args.output_dir / f'prediction_stability_vs_epoch_{method}.png'}"
        )


if __name__ == "__main__":
    main()
