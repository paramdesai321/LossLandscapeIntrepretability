#!/usr/bin/env python3
"""Calculate Grad-CAM weight sensitivity from saved raw NPZ files.

The input NPZs are produced by ``run_grad_cam_weight_sensitivity.py`` and
contain the center map plus maps at +d1, -d1, +d2, and -d2. This script
recomputes the same attribution-comparison metrics used for IG sensitivity,
without loading models or rerunning Grad-CAM.
"""

import csv
from pathlib import Path

import numpy as np


INPUT_DIR = Path(
    "results/grad_cam_weight_sensitivity/sgd_no_momentum/raw_attributions"
)
OUTPUT_DIR = Path(
    "results/grad_cam_weight_sensitivity/sgd_no_momentum/from_npz"
)
EPOCHS = [150, 300]
TEST_INDICES = [0, 1, 2, 3, 4]
TOP_K_FRACTION = 0.10
PERTURBATIONS = ["plus_d1", "minus_d1", "plus_d2", "minus_d2"]


def cosine_similarity(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator <= 1e-15:
        return float("nan")
    return float(np.dot(a, b) / denominator)


def pearson_correlation(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if np.std(a) <= 1e-15 or np.std(b) <= 1e-15:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def top_k_overlap(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.size != b.size:
        raise ValueError("Attribution maps must have the same size.")
    k = max(1, int(round(TOP_K_FRACTION * a.size)))
    top_a = set(np.argpartition(a, -k)[-k:].tolist())
    top_b = set(np.argpartition(b, -k)[-k:].tolist())
    union = top_a | top_b
    return float(len(top_a & top_b) / len(union)) if union else float("nan")


def compare_maps(center, perturbed):
    center = np.asarray(center, dtype=np.float64)
    perturbed = np.asarray(perturbed, dtype=np.float64)
    similarity = cosine_similarity(center, perturbed)
    return {
        "cosine_similarity": similarity,
        "cosine_distance": 1.0 - similarity,
        "pearson_correlation": pearson_correlation(center, perturbed),
        "relative_l1_change": float(
            np.abs(center - perturbed).sum()
            / (np.abs(center).sum() + 1e-12)
        ),
        "top_k_overlap": top_k_overlap(center, perturbed),
    }


def load_maps(epoch, image_index):
    path = (
        INPUT_DIR
        / f"epoch_{epoch:03d}"
        / f"image_{image_index:05d}.npz"
    )
    if not path.is_file():
        raise FileNotFoundError(f"Missing raw Grad-CAM file:\n  {path}")
    with np.load(path) as data:
        required = ["center", *PERTURBATIONS]
        missing = [name for name in required if name not in data]
        if missing:
            raise KeyError(f"{path} is missing keys: {missing}")
        return {
            name: np.asarray(data[name], dtype=np.float64)
            for name in required
        }


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    per_perturbation_rows = []
    per_image_rows = []
    epoch_rows = []

    for epoch in EPOCHS:
        epoch_image_distances = []
        epoch_pearsons = []
        epoch_overlaps = []

        for image_index in TEST_INDICES:
            maps = load_maps(epoch, image_index)
            center = maps["center"]
            image_rows = []

            for perturbation in PERTURBATIONS:
                metrics = compare_maps(center, maps[perturbation])
                row = {
                    "epoch": epoch,
                    "image_index": image_index,
                    "perturbation": perturbation,
                    **metrics,
                }
                per_perturbation_rows.append(row)
                image_rows.append(row)

            distances = np.array(
                [row["cosine_distance"] for row in image_rows],
                dtype=np.float64,
            )
            overlaps = np.array(
                [row["top_k_overlap"] for row in image_rows],
                dtype=np.float64,
            )

            image_summary = {
                "epoch": epoch,
                "image_index": image_index,
                "mean_cosine_distance": float(np.nanmean(distances)),
                "max_cosine_distance": float(np.nanmax(distances)),
                "mean_top_k_overlap": float(np.nanmean(overlaps)),
            }
            per_image_rows.append(image_summary)
            epoch_image_distances.append(image_summary["mean_cosine_distance"])
            epoch_pearsons.extend(row["pearson_correlation"] for row in image_rows)
            epoch_overlaps.extend(row["top_k_overlap"] for row in image_rows)

        epoch_rows.append({
            "epoch": epoch,
            "num_images": len(TEST_INDICES),
            "num_perturbations_per_image": len(PERTURBATIONS),
            "mean_grad_cam_sensitivity": float(np.nanmean(epoch_image_distances)),
            "std_grad_cam_sensitivity": float(
                np.nanstd(epoch_image_distances, ddof=1)
                if len(epoch_image_distances) > 1
                else 0.0
            ),
            "mean_pearson_correlation": float(np.nanmean(epoch_pearsons)),
            "mean_top_k_overlap": float(np.nanmean(epoch_overlaps)),
        })

    write_csv(OUTPUT_DIR / "per_perturbation_metrics.csv", per_perturbation_rows)
    write_csv(OUTPUT_DIR / "per_image_summary.csv", per_image_rows)
    write_csv(OUTPUT_DIR / "epoch_summary.csv", epoch_rows)

    print(f"Saved per-perturbation metrics: {OUTPUT_DIR / 'per_perturbation_metrics.csv'}")
    print(f"Saved per-image summaries: {OUTPUT_DIR / 'per_image_summary.csv'}")
    print(f"Saved epoch summaries: {OUTPUT_DIR / 'epoch_summary.csv'}")
    for row in epoch_rows:
        print(f"\nEpoch {row['epoch']}")
        print(f"  mean Grad-CAM sensitivity (1-cosine): {row['mean_grad_cam_sensitivity']:.6f}")
        print(f"  mean Pearson correlation:              {row['mean_pearson_correlation']:.6f}")
        print(f"  mean top-k overlap:                    {row['mean_top_k_overlap']:.6f}")


if __name__ == "__main__":
    main()
