#!/usr/bin/env python3
"""
Track Hessian sharpness of the regular CIFAR-10 ResNet-56 during training.

The primary sharpness quantity is the largest eigenvalue of the Hessian of
the (deterministic) training loss:

    lambda_max(H(theta)) = max_{||v||=1} v^T H(theta) v

The full Hessian is never constructed.  Hessian-vector products are computed
with PyTorch autograd and a matrix-free Lanczos iteration estimates the
largest eigenvalue.

Expected model/checkpoint interface:

    from resnet56 import ResNet
    model = ResNet(num_classes=10, n=9)

Training checkpoints may be either a raw state_dict or a dictionary containing
"model_state_dict", as produced by train_resnet56.py.

Example:

    python analyze_hessian_sharpness.py \
        --checkpoint-dir training/checkpoints/adam \
        --output-dir results/hessian_sharpness/regular_resnet56_adam \
        --epochs 100 150 200 250 300

The default device is CPU because second-order autograd is generally more
reliable there than on Apple's MPS backend.  CUDA or MPS can be selected
explicitly with --device if desired.

Method reference:
    Cohen et al., "Gradient Descent on Neural Networks Typically Occurs at
    the Edge of Stability" (ICLR 2021), which tracks the maximum eigenvalue
    of the training-loss Hessian during optimization.
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset

from resnet56 import ResNet


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Estimate Hessian top-eigenvalue sharpness over epochs."
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("training/checkpoints/adam"),
        help="Directory containing resnet56_epoch_<epoch>.pth files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/hessian_sharpness/regular_resnet56_adam"),
        help="Directory for metrics, subset indices, and plots.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("./data"),
        help="CIFAR-10 data directory.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        nargs="+",
        default=[100, 150, 200, 250, 300],
        help="Checkpoint epochs to analyze.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=1024,
        help=(
            "Number of fixed training examples used for the Hessian. "
            "Use 0 for all 50,000 training examples."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Batch size used while applying the Hessian.",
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
        help="Seed for the fixed data subset and Lanczos start vector.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="cpu",
        help="Computation device. CPU is the reliable default for HVPs.",
    )
    return parser.parse_args()


def choose_device(requested):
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


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_training_loader(args):
    # No random crop/flip: the sharpness objective must be deterministic and
    # identical at every checkpoint.
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    dataset = torchvision.datasets.CIFAR10(
        root=str(args.data_root),
        train=True,
        download=True,
        transform=transform,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    indices_path = args.output_dir / "subset_indices.npy"

    if indices_path.exists():
        indices = np.load(indices_path).astype(np.int64).tolist()
        if args.max_samples > 0 and len(indices) != args.max_samples:
            raise ValueError(
                f"{indices_path} contains {len(indices)} indices, but "
                f"--max-samples={args.max_samples} was requested. "
                "Use a new output directory or remove the old index file."
            )
    else:
        if args.max_samples <= 0:
            indices = list(range(len(dataset)))
        else:
            generator = torch.Generator().manual_seed(args.seed)
            indices = torch.randperm(
                len(dataset),
                generator=generator,
            )[:args.max_samples].tolist()
        np.save(indices_path, np.asarray(indices, dtype=np.int64))

    subset = Subset(dataset, indices)
    loader = DataLoader(
        subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    return loader, len(indices)


def load_checkpoint(model, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    # Handle checkpoints created under DataParallel, if encountered.
    if state_dict and all(key.startswith("module.") for key in state_dict):
        state_dict = {
            key[len("module."):]: value
            for key, value in state_dict.items()
        }

    model.load_state_dict(state_dict, strict=True)
    model.eval()


def flatten_tensors(tensors):
    return torch.cat([tensor.reshape(-1) for tensor in tensors])


def vector_to_parameters(vector, parameters):
    pieces = []
    offset = 0

    for parameter in parameters:
        count = parameter.numel()
        pieces.append(vector[offset:offset + count].view_as(parameter))
        offset += count

    if offset != vector.numel():
        raise ValueError("Vector size does not match model parameter size.")

    return pieces


def evaluate_loss(model, loader, criterion, device):
    total_loss = 0.0
    total_examples = 0

    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            batch_size = labels.numel()
            total_loss += loss.item() * batch_size
            total_examples += batch_size

    return total_loss / total_examples


def make_hvp_function(model, parameters, loader, total_examples, criterion, device):
    """Return a function that computes H(theta) @ vector exactly on loader."""

    def hessian_vector_product(vector):
        vector_parts = vector_to_parameters(vector, parameters)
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


def lanczos(hvp, dimension, steps, seed, device, dtype):
    """Estimate Hessian eigenvalues from matrix-vector products."""

    torch.manual_seed(seed)
    q = torch.randn(dimension, device=device, dtype=dtype)
    q = q / q.norm()

    previous_q = torch.zeros_like(q)
    previous_beta = torch.zeros((), device=device, dtype=dtype)

    basis = []
    diagonal = []
    off_diagonal = []

    for iteration in range(steps):
        z = hvp(q)

        if iteration > 0:
            z = z - previous_beta * previous_q

        alpha = torch.dot(q, z)
        z = z - alpha * q

        # Full reorthogonalization makes the small Lanczos problem more
        # stable, especially when the Hessian has clustered eigenvalues.
        for _ in range(2):
            for basis_vector in basis:
                z = z - torch.dot(basis_vector, z) * basis_vector

        beta = z.norm()

        basis.append(q.detach().clone())
        diagonal.append(alpha.detach())

        if beta.item() < 1e-7 or iteration == steps - 1:
            break

        off_diagonal.append(beta.detach())
        previous_q = q
        previous_beta = beta
        q = z / beta

    tridiagonal = torch.diag(torch.stack(diagonal))

    if off_diagonal:
        off_diagonal_tensor = torch.stack(off_diagonal)
        tridiagonal = tridiagonal + torch.diag(
            off_diagonal_tensor,
            diagonal=1,
        )
        tridiagonal = tridiagonal + torch.diag(
            off_diagonal_tensor,
            diagonal=-1,
        )

    eigenvalues = torch.linalg.eigvalsh(
        tridiagonal.detach().cpu()
    )   
    return eigenvalues.detach().cpu().numpy()


def checkpoint_path(checkpoint_dir, epoch):
    candidates = [
        checkpoint_dir / f"resnet56_epoch_{epoch}.pth",
        checkpoint_dir / f"epoch_{epoch}.pth",
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    expected = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        f"Could not find checkpoint for epoch {epoch}. Tried: {expected}"
    )


def save_results(output_dir, rows, ritz_values):
    csv_path = output_dir / "hessian_sharpness.csv"

    fieldnames = [
        "epoch",
        "center_loss",
        "lambda_max",
        "lambda_min",
        "lanczos_steps",
    ]

    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    np.savez(
        output_dir / "hessian_sharpness.npz",
        epochs=np.asarray([row["epoch"] for row in rows], dtype=np.int64),
        center_loss=np.asarray([row["center_loss"] for row in rows]),
        lambda_max=np.asarray([row["lambda_max"] for row in rows]),
        lambda_min=np.asarray([row["lambda_min"] for row in rows]),
        ritz_values=np.asarray(ritz_values, dtype=object),
    )

    epochs = np.asarray([row["epoch"] for row in rows])
    lambda_max = np.asarray([row["lambda_max"] for row in rows])

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, lambda_max, marker="o", linewidth=2)
    for lr_epoch in (150, 225, 275):
        plt.axvline(lr_epoch, linestyle="--", alpha=0.45)
    plt.xlabel("Epoch")
    plt.ylabel(r"Largest Hessian eigenvalue $\lambda_{\max}$")
    plt.title("Hessian Sharpness During Training\nRegular ResNet-56")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plot_path = output_dir / "lambda_max_vs_epoch.png"
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    return csv_path, output_dir / "hessian_sharpness.npz", plot_path


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(args.seed)
    device = choose_device(args.device)
    print(f"Using device: {device}")

    loader, total_examples = make_training_loader(args)
    print(f"Hessian loss subset: {total_examples} fixed training examples")

    criterion = nn.CrossEntropyLoss(reduction="mean")
    model = ResNet(num_classes=10, n=9).to(device)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    dimension = sum(parameter.numel() for parameter in parameters)
    dtype = next(model.parameters()).dtype

    print(f"Trainable parameters in Hessian: {dimension:,}")
    print(f"Lanczos steps: {args.lanczos_steps}")

    rows = []
    ritz_values = []

    for epoch in sorted(set(args.epochs)):
        path = checkpoint_path(args.checkpoint_dir, epoch)
        print(f"\nEpoch {epoch}: loading {path}")

        load_checkpoint(model, path, device)
        center_loss = evaluate_loss(model, loader, criterion, device)

        hvp = make_hvp_function(
            model=model,
            parameters=parameters,
            loader=loader,
            total_examples=total_examples,
            criterion=criterion,
            device=device,
        )

        eigenvalues = lanczos(
            hvp=hvp,
            dimension=dimension,
            steps=args.lanczos_steps,
            seed=args.seed,
            device=device,
            dtype=dtype,
        )

        lambda_min = float(eigenvalues[0])
        lambda_max = float(eigenvalues[-1])

        rows.append({
            "epoch": epoch,
            "center_loss": center_loss,
            "lambda_max": lambda_max,
            "lambda_min": lambda_min,
            "lanczos_steps": len(eigenvalues),
        })
        ritz_values.append(eigenvalues)

        print(f"  center loss: {center_loss:.6f}")
        print(f"  lambda_min:  {lambda_min:.6f}")
        print(f"  lambda_max:  {lambda_max:.6f}")

    rows.sort(key=lambda row: row["epoch"])
    order = np.argsort([row["epoch"] for row in rows])
    ritz_values = [ritz_values[index] for index in order]

    csv_path, npz_path, plot_path = save_results(
        args.output_dir,
        rows,
        ritz_values,
    )

    print("\nSaved:")
    print(f"  {csv_path}")
    print(f"  {npz_path}")
    print(f"  {plot_path}")


if __name__ == "__main__":
    main()
