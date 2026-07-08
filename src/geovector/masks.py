"""Renders semantic raster masks from DXF layers.

Given a repaired DXF file and a layer mapping, rasterizes cartographic
vector layers into binary PNG masks in the map coordinate system. Legend
blocks, cross sections and title blocks placed outside the map frame are
excluded automatically by an extent filter, since CAD operators frequently
reposition non-cartographic elements.

The layer mapping is a JSON file of the form:

    {
      "ORE":      {"layers": ["ore bodies layer"], "mode": "fill"},
      "FAULTS":   {"layers": ["faults layer"],     "mode": "line"},
      "CONTOURS": {"layers": ["litho layer A", "litho layer B"], "mode": "line"}
    }

Typical usage:

    python -m geovector.masks map.dxf layers.json --pixel-m 1.5 --out masks/
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from dataclasses import dataclass
from typing import Iterable

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_SKIPPED_DXF_TYPES = frozenset({"MTEXT", "TEXT", "POINT", "ATTDEF", "ATTRIB"})
_FLATTEN_DISTANCE = 0.5  # Max deviation for curve flattening, map units.
_LINE_WIDTH_PX = 2


@dataclass(frozen=True)
class Georef:
    """Affine georeference of a rendered mask set.

    Attributes:
        x_min: Left edge of the raster in map coordinates.
        y_min: Bottom edge of the raster in map coordinates.
        x_max: Right edge of the raster in map coordinates.
        y_max: Top edge of the raster in map coordinates.
        pixel_m: Pixel size in map units (meters).
        width: Raster width in pixels.
        height: Raster height in pixels.
    """

    x_min: float
    y_min: float
    x_max: float
    y_max: float
    pixel_m: float
    width: int
    height: int

    def to_pixels(self, points: Iterable[tuple[float, float]]) -> np.ndarray:
        """Converts map coordinates to integer pixel coordinates (x, y)."""
        return np.array(
            [
                [(x - self.x_min) / self.pixel_m, (self.y_max - y) / self.pixel_m]
                for x, y in points
            ],
            dtype=np.int32,
        )

    def pixel_to_map(self, row: float, col: float) -> tuple[float, float]:
        """Converts a pixel (row, col) to map coordinates (x, y)."""
        return (
            self.x_min + col * self.pixel_m,
            self.y_max - row * self.pixel_m,
        )


def _entity_points(entity) -> list[tuple[float, float]] | None:
    """Flattens a DXF entity into a 2D point list, or None if unsupported."""
    import ezdxf.path as ezpath

    try:
        path = ezpath.make_path(entity)
        points = [(v.x, v.y) for v in path.flattening(_FLATTEN_DISTANCE)]
    except Exception:  # Unsupported or degenerate entity.
        return None
    return points if len(points) >= 2 else None


def compute_extent(
    msp, layers: Iterable[str], margin_m: float = 60.0
) -> tuple[float, float, float, float]:
    """Computes the bounding box of the given layers plus a margin.

    Args:
        msp: ezdxf modelspace.
        layers: Layer names that define the cartographic core of the sheet.
        margin_m: Margin added on each side, in map units.

    Returns:
        Tuple (x_min, y_min, x_max, y_max).

    Raises:
        ValueError: If no geometry was found on the given layers.
    """
    layer_set = set(layers)
    xs: list[float] = []
    ys: list[float] = []
    for entity in msp:
        if entity.dxf.layer not in layer_set:
            continue
        points = _entity_points(entity)
        if not points:
            continue
        xs.extend(p[0] for p in points)
        ys.extend(p[1] for p in points)
    if not xs:
        raise ValueError("No geometry found on extent layers: %s" % sorted(layer_set))
    return min(xs) - margin_m, min(ys) - margin_m, max(xs) + margin_m, max(ys) + margin_m


def render_masks(
    dxf_path: str,
    layer_map: dict[str, dict],
    out_dir: str,
    pixel_m: float = 1.5,
    extent_layers: Iterable[str] | None = None,
    margin_m: float = 60.0,
) -> Georef:
    """Renders binary masks for each semantic class defined in the layer map.

    Args:
        dxf_path: Path to a repaired DXF file.
        layer_map: Mapping from mask name to {"layers": [...], "mode": "line"|"fill"}.
        out_dir: Output directory; one PNG per mask plus georef.json.
        pixel_m: Pixel size in map units.
        extent_layers: Layers used to compute the map extent. Defaults to the
            union of all layers in layer_map, which excludes legend blocks
            positioned outside the cartographic frame.
        margin_m: Extent margin in map units.

    Returns:
        Georef describing the raster grid.
    """
    import ezdxf

    doc = ezdxf.readfile(dxf_path)
    msp = doc.modelspace()

    if extent_layers is None:
        extent_layers = [l for spec in layer_map.values() for l in spec["layers"]]
    x_min, y_min, x_max, y_max = compute_extent(msp, extent_layers, margin_m)
    width = int((x_max - x_min) / pixel_m)
    height = int((y_max - y_min) / pixel_m)
    georef = Georef(x_min, y_min, x_max, y_max, pixel_m, width, height)
    logger.info("Raster grid: %d x %d px at %.2f m/px", width, height, pixel_m)

    masks = {name: np.zeros((height, width), np.uint8) for name in layer_map}
    counts = {name: 0 for name in layer_map}
    for entity in msp:
        layer = entity.dxf.layer
        dxf_type = entity.dxftype()
        if dxf_type in _SKIPPED_DXF_TYPES:
            continue
        for name, spec in layer_map.items():
            if layer not in spec["layers"]:
                continue
            points = _entity_points(entity)
            if not points:
                continue
            xs = [p[0] for p in points]
            ys = [p[1] for p in points]
            if max(xs) < x_min or min(xs) > x_max or max(ys) < y_min or min(ys) > y_max:
                continue  # Legend, title block or cross section outside frame.
            pixels = georef.to_pixels(points)
            if spec["mode"] == "fill":
                cv2.fillPoly(masks[name], [pixels], 255)
            else:
                cv2.polylines(masks[name], [pixels], False, 255, _LINE_WIDTH_PX)
            counts[name] += 1

    os.makedirs(out_dir, exist_ok=True)
    for name, mask in masks.items():
        cv2.imwrite(os.path.join(out_dir, f"{name}.png"), mask)
        logger.info("%-12s entities=%-5d pixels=%d", name, counts[name], int((mask > 0).sum()))
    with open(os.path.join(out_dir, "georef.json"), "w", encoding="utf-8") as f:
        json.dump(georef.__dict__, f, indent=2)
    return georef


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dxf", help="Repaired DXF file.")
    parser.add_argument("layer_map", help="JSON file mapping mask names to DXF layers.")
    parser.add_argument("--pixel-m", type=float, default=1.5, help="Pixel size, map units.")
    parser.add_argument("--margin-m", type=float, default=60.0, help="Extent margin, map units.")
    parser.add_argument("--out", default="masks", help="Output directory.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    with open(args.layer_map, encoding="utf-8") as f:
        layer_map = json.load(f)
    render_masks(args.dxf, layer_map, args.out, pixel_m=args.pixel_m, margin_m=args.margin_m)


if __name__ == "__main__":
    main()
