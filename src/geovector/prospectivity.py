"""Mineral prospectivity mapping from semantic mask features.

Cuts the map into grid cells, computes per-cell features from semantic
masks (distance to and density of faults, lithological contacts,
exploration workings, alteration halos, fault intersection nodes), trains
a gradient boosting classifier on known ore bodies and validates it with a
leave-one-body-out protocol: each ore body is hidden entirely and the model
is scored on whether the hidden body lands in the top fraction of predicted
cells.

Known limitation: features derived from exploration workings (trenches,
adits) encode exploration maturity rather than geology, because historical
workings were placed where ore had already been found. Train a
geology-only variant alongside the full variant and report both.

Typical usage:

    python -m geovector.prospectivity --masks masks/ --cell 12 --out out/
"""

from __future__ import annotations

import argparse
import json
import logging
import os

import cv2
import numpy as np
from scipy import ndimage
from sklearn.ensemble import GradientBoostingClassifier

logger = logging.getLogger(__name__)

DEFAULT_FEATURE_LAYERS = ("FAULTS", "CONTOURS", "KANAVA", "SYMBOLS", "ALTERATION", "ADITS")
_NEGATIVE_TO_POSITIVE_RATIO = 10
_MIN_NEGATIVE_SAMPLES = 500


def load_mask(path: str) -> np.ndarray | None:
    """Loads a binary mask; returns None if the file does not exist."""
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return None if mask is None else (mask > 127).astype(np.uint8)


def cell_features(
    masks: dict[str, np.ndarray | None], cell: int, shape: tuple[int, int]
) -> tuple[np.ndarray, list[str], tuple[int, int]]:
    """Computes per-cell features on a coarse grid.

    For every available mask: distance transform to the nearest object and
    object density inside the cell. For the FAULTS mask additionally the
    distance to fault intersection nodes (skeleton pixels with three or
    more neighbors), a classic structural control on mineralization.

    Args:
        masks: Mapping from layer name to binary mask or None.
        cell: Cell size in source pixels.
        shape: Source raster shape (height, width).

    Returns:
        Tuple (features, feature_names, grid_shape) where features has shape
        (n_cells, n_features) and grid_shape is (grid_h, grid_w).
    """
    height, width = shape
    grid_h, grid_w = height // cell, width // cell
    features: list[np.ndarray] = []
    names: list[str] = []
    for name, mask in masks.items():
        if mask is None:
            continue
        distance = ndimage.distance_transform_edt(1 - mask)
        features.append(cv2.resize(distance, (grid_w, grid_h), interpolation=cv2.INTER_AREA))
        names.append(f"dist_{name}")
        density = cv2.resize(mask.astype(np.float32), (grid_w, grid_h), interpolation=cv2.INTER_AREA)
        features.append(density)
        names.append(f"dens_{name}")

    faults = masks.get("FAULTS")
    if faults is not None and faults.any():
        from skimage.morphology import skeletonize

        skeleton = skeletonize(faults > 0).astype(np.uint8)
        neighbors = cv2.filter2D(skeleton, -1, np.ones((3, 3), np.uint8)) - skeleton
        nodes = ((skeleton > 0) & (neighbors >= 3)).astype(np.uint8)
        node_distance = ndimage.distance_transform_edt(1 - nodes)
        features.append(cv2.resize(node_distance, (grid_w, grid_h), interpolation=cv2.INTER_AREA))
        names.append("dist_fault_nodes")

    matrix = np.stack([f.reshape(-1) for f in features], axis=1)
    return matrix, names, (grid_h, grid_w)


def ore_labels(
    ore_mask: np.ndarray, cell: int, grid_shape: tuple[int, int], dilate_px: int = 3
) -> tuple[np.ndarray, np.ndarray, int]:
    """Builds cell labels and per-cell ore body identifiers.

    A cell is positive if it intersects a (slightly dilated) ore body.
    Dilation absorbs digitization jitter; keep it small, otherwise nearby
    bodies merge and the leave-one-body-out statistics degrade.

    Args:
        ore_mask: Binary mask of known ore bodies.
        cell: Cell size in source pixels.
        grid_shape: Grid shape (grid_h, grid_w).
        dilate_px: Dilation radius in source pixels.

    Returns:
        Tuple (labels, body_ids, n_bodies) with flat arrays of length n_cells.
    """
    grid_h, grid_w = grid_shape
    kernel = np.ones((dilate_px * 2 + 1,) * 2, np.uint8)
    dilated = cv2.dilate(ore_mask, kernel)
    labeled, n_bodies = ndimage.label(dilated)
    grid_labels = cv2.resize(
        labeled.astype(np.float32), (grid_w, grid_h), interpolation=cv2.INTER_NEAREST
    ).astype(int)
    return (grid_labels > 0).astype(int).reshape(-1), grid_labels.reshape(-1), n_bodies


def _fit_classifier(
    features: np.ndarray, labels: np.ndarray, seed: int, n_estimators: int
) -> GradientBoostingClassifier:
    """Fits gradient boosting on all positives and subsampled negatives."""
    rng = np.random.default_rng(seed)
    negatives = np.where(labels == 0)[0]
    positives = np.where(labels == 1)[0]
    n_take = min(len(negatives), max(len(positives) * _NEGATIVE_TO_POSITIVE_RATIO, _MIN_NEGATIVE_SAMPLES))
    subset = np.concatenate([positives, rng.choice(negatives, n_take, replace=False)])
    classifier = GradientBoostingClassifier(n_estimators=n_estimators, max_depth=3, random_state=seed)
    classifier.fit(features[subset], labels[subset])
    return classifier


def leave_one_body_out(
    features: np.ndarray,
    labels: np.ndarray,
    body_ids: np.ndarray,
    n_bodies: int,
    top_fraction: float = 0.15,
    seed: int = 42,
) -> tuple[int, list[dict]]:
    """Validates by hiding each ore body entirely.

    A body counts as found if at least half of its cells score above the
    (1 - top_fraction) quantile of predictions over the whole grid.

    Args:
        features: Per-cell feature matrix.
        labels: Per-cell binary labels.
        body_ids: Per-cell ore body identifier (0 for background).
        n_bodies: Number of distinct ore bodies.
        top_fraction: Fraction of highest-scoring cells treated as targets.
        seed: Random seed.

    Returns:
        Tuple (n_found, per_body_results).
    """
    n_found = 0
    results: list[dict] = []
    for body in range(1, n_bodies + 1):
        test_cells = body_ids == body
        if not test_cells.any():
            continue
        classifier = _fit_classifier(features[~test_cells], labels[~test_cells], seed, 150)
        proba = classifier.predict_proba(features)[:, 1]
        threshold = np.quantile(proba, 1 - top_fraction)
        found = bool((proba[test_cells] >= threshold).mean() >= 0.5)
        n_found += int(found)
        results.append({"body": int(body), "cells": int(test_cells.sum()), "found": found})
    return n_found, results


def run(
    masks_dir: str,
    out_dir: str,
    feature_layers: tuple[str, ...] = DEFAULT_FEATURE_LAYERS,
    cell: int = 12,
    dilate_px: int = 3,
    top_fraction: float = 0.15,
    seed: int = 42,
) -> dict:
    """Runs the full prospectivity pipeline for one mask directory.

    Args:
        masks_dir: Directory with ORE.png and feature masks.
        out_dir: Output directory for the heatmap and report.
        feature_layers: Names of masks used as features; missing files are skipped.
        cell: Grid cell size in source pixels.
        dilate_px: Ore label dilation radius, source pixels.
        top_fraction: Validation target fraction.
        seed: Random seed.

    Returns:
        Report dictionary; also written to out_dir/report.json.

    Raises:
        FileNotFoundError: If ORE.png is missing.
    """
    ore = load_mask(os.path.join(masks_dir, "ORE.png"))
    if ore is None:
        raise FileNotFoundError("ORE.png with training ore bodies is required.")
    masks = {name: load_mask(os.path.join(masks_dir, f"{name}.png")) for name in feature_layers}

    features, names, grid = cell_features(masks, cell, ore.shape)
    labels, body_ids, n_bodies = ore_labels(ore, cell, grid, dilate_px)
    logger.info(
        "Grid %s, features %d, ore bodies %d, positive cells %d",
        grid, len(names), n_bodies, int(labels.sum()),
    )

    n_found, per_body = leave_one_body_out(features, labels, body_ids, n_bodies, top_fraction, seed)
    logger.info("Leave-one-body-out: %d/%d bodies in top %.0f%% cells", n_found, n_bodies, top_fraction * 100)

    classifier = _fit_classifier(features, labels, seed, 200)
    proba = classifier.predict_proba(features)[:, 1].reshape(grid)
    heatmap = cv2.resize(proba, (ore.shape[1], ore.shape[0]))

    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "prospectivity.npy"), heatmap)
    normalized = (255 * (heatmap - heatmap.min()) / (np.ptp(heatmap) + 1e-9)).astype(np.uint8)
    cv2.imwrite(os.path.join(out_dir, "prospectivity.png"), cv2.applyColorMap(normalized, cv2.COLORMAP_INFERNO))

    importance = sorted(zip(names, classifier.feature_importances_), key=lambda item: -item[1])
    report = {
        "bodies_total": n_bodies,
        "bodies_found_in_top_fraction": n_found,
        "top_fraction": top_fraction,
        "per_body": per_body,
        "feature_importance": [[name, float(value)] for name, value in importance],
    }
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    logger.info("Top features: %s", ", ".join(f"{n}={v:.2f}" for n, v in importance[:5]))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--masks", required=True, help="Directory with semantic masks.")
    parser.add_argument("--out", default="prospectivity_out", help="Output directory.")
    parser.add_argument("--cell", type=int, default=12, help="Grid cell size, source pixels.")
    parser.add_argument("--dilate-px", type=int, default=3, help="Ore label dilation, source pixels.")
    parser.add_argument("--top", type=float, default=0.15, help="Validation target fraction.")
    parser.add_argument(
        "--geology-only",
        action="store_true",
        help="Use only geological features (FAULTS, CONTOURS, ALTERATION) to avoid "
        "exploration maturity leakage from trenches and adits.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    layers = ("FAULTS", "CONTOURS", "ALTERATION") if args.geology_only else DEFAULT_FEATURE_LAYERS
    run(args.masks, args.out, layers, args.cell, args.dilate_px, args.top)


if __name__ == "__main__":
    main()
