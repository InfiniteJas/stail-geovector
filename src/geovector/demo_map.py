"""Renders an interactive web map of prospectivity and routes.

Overlays the prospectivity heatmap on OpenStreetMap tiles, marks visited
and skipped targets and animates the planned route. Output is a single
self-contained HTML file suitable for a live demo.

Typical usage:

    python -m geovector.demo_map --heat out/prospectivity.npy \\
        --route routes/route.json --route-px routes/route_px.npy \\
        --georef masks/georef.json --epsg 28413 --out demo_map.html
"""

from __future__ import annotations

import argparse
import base64
import json
import logging

import cv2
import folium
import numpy as np
from folium import plugins

from geovector.flight_export import pixels_to_wgs84

logger = logging.getLogger(__name__)

_HEAT_OPACITY = 0.75
_ROUTE_THIN = 5


def _heatmap_data_url(heatmap: np.ndarray) -> str:
    """Encodes the heatmap as a base64 PNG with intensity-driven alpha."""
    normalized = (255 * (heatmap - heatmap.min()) / (np.ptp(heatmap) + 1e-9)).astype(np.uint8)
    colored = cv2.applyColorMap(normalized, cv2.COLORMAP_INFERNO)
    rgba = cv2.cvtColor(colored, cv2.COLOR_BGR2RGBA)
    rgba[..., 3] = (normalized.astype(float) * _HEAT_OPACITY).astype(np.uint8)
    ok, buffer = cv2.imencode(".png", cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    if not ok:
        raise RuntimeError("PNG encoding failed.")
    return "data:image/png;base64," + base64.b64encode(buffer).decode()


def run(
    heat_path: str,
    route_path: str,
    route_px_path: str,
    out_path: str,
    georef_path: str | None = None,
    epsg: int | None = None,
    origin: tuple[float, float] | None = None,
    pixel_m: float = 1.5,
) -> None:
    """Builds the demo map HTML file.

    Args:
        heat_path: Prospectivity .npy raster.
        route_path: route.json from geovector.routing.
        route_px_path: route_px.npy from geovector.routing.
        out_path: Output HTML path.
        georef_path: georef.json from geovector.masks (exact mode).
        epsg: EPSG code of the map CRS (exact mode).
        origin: (lat, lon) of the top-left pixel (approximate mode).
        pixel_m: Pixel size for the approximate mode.
    """
    heatmap = np.load(heat_path)
    with open(route_path, encoding="utf-8") as f:
        route = json.load(f)
    route_px = np.load(route_px_path).tolist()

    georef = None
    if georef_path:
        with open(georef_path, encoding="utf-8") as f:
            georef = json.load(f)
        pixel_m = georef["pixel_m"]

    height, width = heatmap.shape
    convert = lambda pts: pixels_to_wgs84(pts, georef=georef, epsg=epsg, origin=origin, pixel_m=pixel_m)
    (lat_nw, lon_nw), (lat_se, lon_se) = convert([(0, 0), (height, width)])

    fmap = folium.Map(
        location=[(lat_nw + lat_se) / 2, (lon_nw + lon_se) / 2],
        zoom_start=14,
        tiles="OpenStreetMap",
    )
    folium.raster_layers.ImageOverlay(
        image=_heatmap_data_url(heatmap),
        bounds=[[lat_se, lon_nw], [lat_nw, lon_se]],
        name="Prospectivity",
    ).add_to(fmap)

    for target in route["targets"]:
        lat, lon = convert([tuple(target["yx"])])[0]
        visited = target["visited"]
        folium.CircleMarker(
            [lat, lon],
            radius=7,
            color="#00e5ff" if visited else "#888888",
            fill=True,
            fill_opacity=0.9,
            tooltip=f"score {target['score']:.2f}" + (", on route" if visited else ", skipped"),
        ).add_to(fmap)

    path = convert(route_px[::_ROUTE_THIN])
    plugins.AntPath(path, color="#ff3d00", weight=4, delay=400).add_to(fmap)

    stats = (
        f"Route: {route['route_minutes']} of {route['budget_minutes']} min budget, "
        f"captured {route['captured_pct']}% of total target value"
    )
    folium.map.Marker(
        [lat_nw, lon_nw],
        icon=folium.DivIcon(
            html=(
                '<div style="background:#111;color:#fff;padding:6px 10px;'
                'border-radius:6px;font:13px sans-serif;white-space:nowrap">'
                f"{stats}</div>"
            )
        ),
    ).add_to(fmap)
    folium.LayerControl().add_to(fmap)
    fmap.save(out_path)
    logger.info("Demo map written to %s", out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heat", required=True)
    parser.add_argument("--route", required=True)
    parser.add_argument("--route-px", required=True)
    parser.add_argument("--georef", default=None)
    parser.add_argument("--epsg", type=int, default=None)
    parser.add_argument("--origin", nargs=2, type=float, default=None, metavar=("LAT", "LON"))
    parser.add_argument("--pixel-m", type=float, default=1.5)
    parser.add_argument("--out", default="demo_map.html")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(
        args.heat,
        args.route,
        args.route_px,
        args.out,
        georef_path=args.georef,
        epsg=args.epsg,
        origin=tuple(args.origin) if args.origin else None,
        pixel_m=args.pixel_m,
    )


if __name__ == "__main__":
    main()
