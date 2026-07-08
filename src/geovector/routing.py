"""Survey route planning over a prospectivity heatmap.

Three separate algorithmic blocks:

1. Cost surface. Per-cell traversal cost from a digital elevation model
   (slope penalty), impassable barriers and cheaper roads.
2. Least-cost paths. Point-to-point routes and pairwise transition costs
   computed with scikit-image MCP_Geometric (Dijkstra family over the cost
   raster).
3. Orienteering. Target selection and ordering under a time budget,
   maximizing the total prospectivity score. Solved with Google OR-Tools
   as a prize-collecting routing problem where skipping a node incurs a
   penalty proportional to its score. Per-target service time (sampling,
   documentation) is added to every arriving arc.

Typical usage:

    python -m geovector.routing --heat out/prospectivity.npy \\
        --budget-min 480 --dwell-min 45 --speed-kmh 3 --pixel-m 1.5 --out routes/
"""

from __future__ import annotations

import argparse
import json
import logging
import os

import cv2
import numpy as np
from skimage.graph import MCP_Geometric

logger = logging.getLogger(__name__)

_TARGET_SMOOTH_SIGMA = 5.0
_ORTOOLS_COST_SCALE = 1000
_SKIP_PENALTY_FACTOR = 100
_SOLVER_TIME_LIMIT_S = 10


def cost_surface(
    dem: np.ndarray | None,
    shape: tuple[int, int],
    barriers: np.ndarray | None = None,
    roads: np.ndarray | None = None,
    max_slope_deg: float = 35.0,
) -> np.ndarray:
    """Builds a per-cell traversal cost raster.

    Cost is 1 plus a quadratic slope penalty; slopes above max_slope_deg are
    impassable. Barrier cells are impassable, road cells are discounted.
    Without a DEM the surface is flat.

    Args:
        dem: Elevation raster or None.
        shape: Output raster shape (height, width).
        barriers: Binary raster of impassable cells, optional.
        roads: Binary raster of road cells, optional.
        max_slope_deg: Slope limit in degrees.

    Returns:
        Cost raster of the requested shape, dtype float32.
    """
    if dem is None:
        cost = np.ones(shape, np.float32)
    else:
        dem = cv2.resize(dem.astype(np.float32), (shape[1], shape[0]))
        gy, gx = np.gradient(dem)
        slope = np.degrees(np.arctan(np.hypot(gx, gy)))
        cost = 1.0 + (slope / 10.0) ** 2
        cost[slope > max_slope_deg] = np.inf
    if barriers is not None:
        cost[barriers > 0] = np.inf
    if roads is not None:
        cost[roads > 0] = np.minimum(cost[roads > 0], 0.4)
    return cost


def pick_targets(
    heatmap: np.ndarray, n_max: int = 14, min_dist_px: int = 60
) -> list[tuple[int, int, float]]:
    """Selects local maxima of the heatmap with non-maximum suppression.

    Args:
        heatmap: Prospectivity raster.
        n_max: Maximum number of targets.
        min_dist_px: Minimum pixel distance between targets.

    Returns:
        List of (row, col, score) tuples sorted by descending score.
    """
    smoothed = cv2.GaussianBlur(heatmap.astype(np.float32), (0, 0), _TARGET_SMOOTH_SIGMA)
    order = np.argsort(smoothed.reshape(-1))[::-1]
    targets: list[tuple[int, int, float]] = []
    for flat_index in order:
        row, col = divmod(int(flat_index), smoothed.shape[1])
        if all((row - r) ** 2 + (col - c) ** 2 >= min_dist_px**2 for r, c, _ in targets):
            targets.append((row, col, float(smoothed[row, col])))
        if len(targets) >= n_max:
            break
    return targets


def pairwise_paths(
    cost: np.ndarray, points: list[tuple[int, int]]
) -> tuple[np.ndarray, dict[tuple[int, int], list]]:
    """Computes pairwise least-cost distances and paths between points.

    Args:
        cost: Traversal cost raster.
        points: Target points as (row, col).

    Returns:
        Tuple (distance_matrix, paths) where paths maps sorted index pairs
        (i, j), i < j, to pixel paths.
    """
    n = len(points)
    distances = np.zeros((n, n))
    paths: dict[tuple[int, int], list] = {}
    for i, source in enumerate(points):
        mcp = MCP_Geometric(cost)
        cumulative, _ = mcp.find_costs([source])
        for j, destination in enumerate(points):
            if i == j:
                continue
            distances[i, j] = cumulative[destination]
            if i < j:
                try:
                    paths[(i, j)] = mcp.traceback(destination)
                except Exception:
                    paths[(i, j)] = [source, destination]
    return distances, paths


def solve_orienteering(
    minutes: np.ndarray, scores: list[float], budget_min: float, start: int = 0
) -> list[int]:
    """Solves target selection and ordering under a time budget.

    Args:
        minutes: Pairwise transition times in minutes, service time included.
        scores: Per-target prizes.
        budget_min: Time budget in minutes.
        start: Index of the start node.

    Returns:
        Visit order as a list of node indices; empty if no solution.
    """
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2

    n = len(scores)
    manager = pywrapcp.RoutingIndexManager(n, 1, start)
    routing = pywrapcp.RoutingModel(manager)

    def transit(from_index: int, to_index: int) -> int:
        return int(minutes[manager.IndexToNode(from_index)][manager.IndexToNode(to_index)] * _ORTOOLS_COST_SCALE)

    callback = routing.RegisterTransitCallback(transit)
    routing.SetArcCostEvaluatorOfAllVehicles(callback)
    routing.AddDimension(callback, 0, int(budget_min * _ORTOOLS_COST_SCALE), True, "Time")
    for node in range(1, n):
        penalty = int(scores[node] * _ORTOOLS_COST_SCALE * _SKIP_PENALTY_FACTOR)
        routing.AddDisjunction([manager.NodeToIndex(node)], penalty)

    parameters = pywrapcp.DefaultRoutingSearchParameters()
    parameters.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    parameters.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    parameters.time_limit.FromSeconds(_SOLVER_TIME_LIMIT_S)
    solution = routing.SolveWithParameters(parameters)

    order: list[int] = []
    if solution:
        index = routing.Start(0)
        while not routing.IsEnd(index):
            order.append(manager.IndexToNode(index))
            index = solution.Value(routing.NextVar(index))
    return order


def run(
    heat_path: str,
    out_dir: str,
    dem_path: str | None = None,
    budget_min: float = 480.0,
    dwell_min: float = 45.0,
    speed_kmh: float = 3.0,
    pixel_m: float = 1.5,
    n_targets: int = 14,
    min_dist_px: int = 60,
) -> dict:
    """Runs target selection, orienteering and path assembly.

    Args:
        heat_path: Path to the prospectivity .npy raster.
        out_dir: Output directory for route.json and route_px.npy.
        dem_path: Optional path to an elevation .npy raster.
        budget_min: Field time budget in minutes.
        dwell_min: Service time per visited target in minutes.
        speed_kmh: Travel speed over unit-cost terrain.
        pixel_m: Pixel size in meters.
        n_targets: Maximum number of candidate targets.
        min_dist_px: Minimum pixel distance between targets.

    Returns:
        Route summary dictionary; also written to out_dir/route.json.
    """
    heatmap = np.load(heat_path)
    dem = np.load(dem_path) if dem_path else None
    cost = cost_surface(dem, heatmap.shape)

    targets = pick_targets(heatmap, n_targets, min_dist_px)
    points = [(t[0], t[1]) for t in targets]
    scores = [t[2] for t in targets]
    distances_px, paths = pairwise_paths(cost, points)

    minutes_per_px = (pixel_m / 1000.0) / speed_kmh * 60.0
    minutes = distances_px * minutes_per_px + dwell_min

    visited = solve_orienteering(minutes, scores, budget_min)
    if not visited:
        visited = list(range(len(points)))

    route_px: list = []
    total_min = 0.0
    for k in range(len(visited) - 1):
        i, j = sorted((visited[k], visited[k + 1]))
        segment = paths.get((i, j), [points[i], points[j]])
        if visited[k] > visited[k + 1]:
            segment = segment[::-1]
        route_px.extend(segment)
        total_min += minutes[visited[k]][visited[k + 1]]

    captured = sum(scores[i] for i in visited)
    total_score = sum(scores)
    summary = {
        "targets": [
            {"yx": points[i], "score": scores[i], "visited": i in visited}
            for i in range(len(points))
        ],
        "visit_order": visited,
        "route_minutes": round(total_min, 1),
        "budget_minutes": budget_min,
        "dwell_minutes": dwell_min,
        "captured_score": round(captured, 3),
        "total_score_all_targets": round(total_score, 3),
        "captured_pct": round(100 * captured / (total_score + 1e-9), 1),
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "route.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    np.save(os.path.join(out_dir, "route_px.npy"), np.array(route_px))
    logger.info(
        "Targets %d, visited %d, time %.0f/%.0f min, captured %.1f%% of value",
        len(points), len(visited), total_min, budget_min, summary["captured_pct"],
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heat", required=True, help="Prospectivity .npy raster.")
    parser.add_argument("--dem", default=None, help="Optional elevation .npy raster.")
    parser.add_argument("--out", default="routes_out", help="Output directory.")
    parser.add_argument("--budget-min", type=float, default=480, help="Time budget, minutes.")
    parser.add_argument("--dwell-min", type=float, default=45, help="Service time per target, minutes.")
    parser.add_argument("--speed-kmh", type=float, default=3.0, help="Travel speed, km/h.")
    parser.add_argument("--pixel-m", type=float, default=1.5, help="Pixel size, meters.")
    parser.add_argument("--targets", type=int, default=14, help="Maximum candidate targets.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(
        args.heat,
        args.out,
        dem_path=args.dem,
        budget_min=args.budget_min,
        dwell_min=args.dwell_min,
        speed_kmh=args.speed_kmh,
        pixel_m=args.pixel_m,
        n_targets=args.targets,
    )


if __name__ == "__main__":
    main()
