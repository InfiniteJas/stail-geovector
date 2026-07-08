"""End-to-end smoke test on synthetic data.

Generates plausible semantic masks (faults, lithological contacts, trenches,
ore bodies placed along faults) and a smooth elevation model, then runs the
full pipeline: prospectivity, routing, flight export and the demo map.
Requires no real data and finishes in about a minute.

Usage:

    python examples/synthetic_demo.py
"""

from __future__ import annotations

import logging
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from geovector import demo_map, flight_export, prospectivity, routing

SIZE = 1024
SEED = 7
WORK_DIR = "synthetic_run"


def generate_masks(out_dir: str) -> None:
    """Writes synthetic semantic masks and a DEM raster."""
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(SEED)

    faults = np.zeros((SIZE, SIZE), np.uint8)
    for _ in range(7):
        p1, p2 = rng.integers(0, SIZE, 2), rng.integers(0, SIZE, 2)
        cv2.line(faults, tuple(p1), tuple(p2), 255, 2)

    contours = np.zeros_like(faults)
    for _ in range(15):
        center = rng.integers(100, SIZE - 100, 2)
        axes = rng.integers(40, 180, 2)
        cv2.ellipse(contours, tuple(center), tuple(axes), rng.integers(0, 180), 0, 360, 255, 2)

    trenches = np.zeros_like(faults)
    for _ in range(20):
        p = rng.integers(50, SIZE - 50, 2)
        cv2.line(trenches, tuple(p), tuple(p + rng.integers(-30, 30, 2)), 255, 3)

    ore = np.zeros_like(faults)
    ys, xs = np.where(faults > 0)
    for i in rng.choice(len(ys), 12, replace=False):
        cv2.ellipse(
            ore, (xs[i], ys[i]),
            (int(rng.integers(8, 25)), int(rng.integers(5, 12))),
            int(rng.integers(0, 180)), 0, 360, 255, -1,
        )

    for name, mask in [("FAULTS", faults), ("CONTOURS", contours), ("KANAVA", trenches), ("ORE", ore)]:
        cv2.imwrite(os.path.join(out_dir, f"{name}.png"), mask)

    dem = cv2.GaussianBlur(rng.random((SIZE // 8, SIZE // 8)).astype(np.float32), (0, 0), 6)
    np.save(os.path.join(out_dir, "dem.npy"), cv2.resize(dem, (SIZE, SIZE)) * 400)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    masks_dir = os.path.join(WORK_DIR, "masks")
    generate_masks(masks_dir)

    prospectivity.run(masks_dir, os.path.join(WORK_DIR, "prospectivity"))
    routing.run(
        os.path.join(WORK_DIR, "prospectivity", "prospectivity.npy"),
        os.path.join(WORK_DIR, "routes"),
        dem_path=os.path.join(masks_dir, "dem.npy"),
        budget_min=480,
        dwell_min=45,
        pixel_m=3.0,
    )
    flight_export.run(
        os.path.join(WORK_DIR, "routes", "route_px.npy"),
        os.path.join(WORK_DIR, "flight"),
        origin=(41.30, 74.60),
        pixel_m=3.0,
    )
    demo_map.run(
        os.path.join(WORK_DIR, "prospectivity", "prospectivity.npy"),
        os.path.join(WORK_DIR, "routes", "route.json"),
        os.path.join(WORK_DIR, "routes", "route_px.npy"),
        os.path.join(WORK_DIR, "demo_map.html"),
        origin=(41.30, 74.60),
        pixel_m=3.0,
    )
    print("Pipeline finished. See", WORK_DIR)


if __name__ == "__main__":
    main()
