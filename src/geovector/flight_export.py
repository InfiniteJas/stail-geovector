"""Exports routes to autopilot and GPS formats.

Supported outputs:

* mission.waypoints: QGC WPL 110, opens in Mission Planner and any
  ArduPilot ground station.
* mission_litchi.csv: Litchi mission for DJI aircraft.
* route.kml: Google Earth overlay.
* route.gpx: GPS track for handheld receivers and phones.

Coordinates are produced either from an exact CRS transform (pyproj, e.g.
EPSG:28413 for Pulkovo 1942 Gauss-Krueger zone 13) using the georef.json
written by geovector.masks, or from a local equirectangular approximation
around an origin point for quick demos.

Typical usage:

    python -m geovector.flight_export --route-px routes/route_px.npy \\
        --georef masks/georef.json --epsg 28413 --alt 100 --out flight/
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os

import numpy as np

logger = logging.getLogger(__name__)

_QGC_HEADER = "QGC WPL 110\n"
_MAV_CMD_NAV_WAYPOINT = 16
_FRAME_RELATIVE_ALT = 3
_THIN_EVERY = 8


def pixels_to_wgs84(
    points_yx: list[tuple[float, float]],
    georef: dict | None = None,
    epsg: int | None = None,
    origin: tuple[float, float] | None = None,
    pixel_m: float = 1.5,
) -> list[tuple[float, float]]:
    """Converts pixel coordinates (row, col) to WGS84 (lat, lon).

    Args:
        points_yx: Pixel points as (row, col).
        georef: Georef dictionary from geovector.masks (exact mode).
        epsg: EPSG code of the map CRS, required with georef.
        origin: (lat, lon) of the top-left pixel (approximate mode).
        pixel_m: Pixel size in meters, approximate mode only.

    Returns:
        List of (lat, lon) tuples.

    Raises:
        ValueError: If neither (georef, epsg) nor origin is provided.
    """
    if georef is not None and epsg is not None:
        from pyproj import Transformer

        transformer = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
        result = []
        for row, col in points_yx:
            x = georef["x_min"] + col * georef["pixel_m"]
            y = georef["y_max"] - row * georef["pixel_m"]
            lon, lat = transformer.transform(x, y)
            result.append((lat, lon))
        return result
    if origin is not None:
        lat0, lon0 = origin
        m_per_deg_lat = 111320.0
        m_per_deg_lon = 111320.0 * math.cos(math.radians(lat0))
        return [
            (lat0 - row * pixel_m / m_per_deg_lat, lon0 + col * pixel_m / m_per_deg_lon)
            for row, col in points_yx
        ]
    raise ValueError("Provide either georef with epsg, or origin.")


def thin(points: list, every: int = _THIN_EVERY) -> list:
    """Keeps every n-th point plus the last one."""
    thinned = points[::every]
    if points and thinned[-1] != points[-1]:
        thinned.append(points[-1])
    return thinned


def write_waypoints(path: str, latlon: list[tuple[float, float]], alt_m: float) -> None:
    """Writes a QGC WPL 110 mission file (Mission Planner, ArduPilot)."""
    with open(path, "w") as f:
        f.write(_QGC_HEADER)
        lat, lon = latlon[0]
        f.write(f"0\t1\t0\t{_MAV_CMD_NAV_WAYPOINT}\t0\t0\t0\t0\t{lat:.7f}\t{lon:.7f}\t{alt_m}\t1\n")
        for index, (lat, lon) in enumerate(latlon, start=1):
            f.write(
                f"{index}\t0\t{_FRAME_RELATIVE_ALT}\t{_MAV_CMD_NAV_WAYPOINT}"
                f"\t0\t0\t0\t0\t{lat:.7f}\t{lon:.7f}\t{alt_m}\t1\n"
            )


def write_litchi(path: str, latlon: list[tuple[float, float]], alt_m: float, speed_ms: float = 8.0) -> None:
    """Writes a Litchi CSV mission for DJI aircraft."""
    header = (
        "latitude,longitude,altitude(m),heading(deg),curvesize(m),rotationdir,"
        "gimbalmode,gimbalpitchangle,actiontype1,actionparam1,altitudemode,speed(m/s)\n"
    )
    with open(path, "w") as f:
        f.write(header)
        for lat, lon in latlon:
            f.write(f"{lat:.7f},{lon:.7f},{alt_m},0,0.2,0,2,-90,-1,0,0,{speed_ms}\n")


def write_kml(path: str, latlon: list[tuple[float, float]], name: str = "GeoVector survey route") -> None:
    """Writes a KML LineString for Google Earth."""
    coordinates = " ".join(f"{lon:.7f},{lat:.7f},0" for lat, lon in latlon)
    content = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>'
        f"<name>{name}</name>"
        '<Style id="route"><LineStyle><color>ff0055ff</color><width>3</width></LineStyle></Style>'
        f'<Placemark><name>{name}</name><styleUrl>#route</styleUrl>'
        f"<LineString><tessellate>1</tessellate><coordinates>{coordinates}</coordinates></LineString>"
        "</Placemark></Document></kml>\n"
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def write_gpx(path: str, latlon: list[tuple[float, float]], name: str = "GeoVector field route") -> None:
    """Writes a GPX track."""
    points = "\n".join(f'      <trkpt lat="{lat:.7f}" lon="{lon:.7f}"/>' for lat, lon in latlon)
    content = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<gpx version="1.1" creator="STAIL GeoVector" '
        'xmlns="http://www.topografix.com/GPX/1/1">\n'
        f"  <trk><name>{name}</name><trkseg>\n{points}\n  </trkseg></trk>\n</gpx>\n"
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def run(
    route_px_path: str,
    out_dir: str,
    georef_path: str | None = None,
    epsg: int | None = None,
    origin: tuple[float, float] | None = None,
    pixel_m: float = 1.5,
    alt_m: float = 100.0,
) -> int:
    """Exports a pixel route to all supported formats.

    Args:
        route_px_path: Path to route_px.npy from geovector.routing.
        out_dir: Output directory.
        georef_path: Path to georef.json from geovector.masks.
        epsg: EPSG code of the map CRS.
        origin: Fallback (lat, lon) of the top-left pixel.
        pixel_m: Pixel size for the fallback mode.
        alt_m: Flight altitude, meters above ground.

    Returns:
        Number of exported mission points.
    """
    georef = None
    if georef_path:
        with open(georef_path, encoding="utf-8") as f:
            georef = json.load(f)
    points = thin(np.load(route_px_path).tolist())
    latlon = pixels_to_wgs84(points, georef=georef, epsg=epsg, origin=origin, pixel_m=pixel_m)

    os.makedirs(out_dir, exist_ok=True)
    write_waypoints(os.path.join(out_dir, "mission.waypoints"), latlon, alt_m)
    write_litchi(os.path.join(out_dir, "mission_litchi.csv"), latlon, alt_m)
    write_kml(os.path.join(out_dir, "route.kml"), latlon)
    write_gpx(os.path.join(out_dir, "route.gpx"), latlon)
    logger.info("Exported %d mission points to %s", len(latlon), out_dir)
    return len(latlon)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route-px", required=True, help="route_px.npy from geovector.routing.")
    parser.add_argument("--georef", default=None, help="georef.json from geovector.masks.")
    parser.add_argument("--epsg", type=int, default=None, help="EPSG code of the map CRS.")
    parser.add_argument("--origin", nargs=2, type=float, default=None, metavar=("LAT", "LON"),
                        help="Top-left pixel coordinates for the approximate mode.")
    parser.add_argument("--pixel-m", type=float, default=1.5, help="Pixel size, meters.")
    parser.add_argument("--alt", type=float, default=100, help="Flight altitude, meters.")
    parser.add_argument("--out", default="flight_out", help="Output directory.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(
        args.route_px,
        args.out,
        georef_path=args.georef,
        epsg=args.epsg,
        origin=tuple(args.origin) if args.origin else None,
        pixel_m=args.pixel_m,
        alt_m=args.alt,
    )


if __name__ == "__main__":
    main()
