"""Bounded, offline graph and routing examples using synthetic coordinates."""
from __future__ import annotations

from dataclasses import dataclass
from math import dist, floor, isfinite

MAX_POINTS = 1000
MAX_CLUSTER_POINTS = 10000
MAX_VERTICES = 100000
MAX_EDGES = 500000


def graph_bridges(edges: list[tuple[str, str]]) -> set[tuple[str, str]]:
    """Bridges of a simple undirected graph; repeated pairs collapse to one edge."""
    if not isinstance(edges, list) or len(edges) > MAX_EDGES:
        raise ValueError(f"edges must be a list of at most {MAX_EDGES} pairs")
    adjacency: dict[str, set[str]] = {}
    for edge in edges:
        if not isinstance(edge, (tuple, list)) or len(edge) != 2:
            raise ValueError("each edge must contain two vertex labels")
        a, b = edge
        if any(not isinstance(v, str) or not 1 <= len(v) <= 64 for v in (a, b)) or a == b:
            raise ValueError("use distinct string labels, 1..64 characters")
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)
    if len(adjacency) > MAX_VERTICES:
        raise ValueError(f"at most {MAX_VERTICES} vertices are supported")
    entered: dict[str, int] = {}
    low: dict[str, int] = {}
    bridges: set[tuple[str, str]] = set()

    # Explicit DFS frames avoid the interpreter's recursion-depth limit.
    for root in adjacency:
        if root in entered:
            continue
        entered[root] = low[root] = len(entered)
        stack = [(root, None, iter(adjacency[root]))]
        while stack:
            vertex, parent, neighbours = stack[-1]
            other = next(neighbours, None)
            if other is None:
                stack.pop()
                if parent is not None:
                    low[parent] = min(low[parent], low[vertex])
                    if low[vertex] > entered[parent]:
                        bridges.add((parent, vertex) if parent < vertex else (vertex, parent))
            elif other != parent:
                if other in entered:
                    low[vertex] = min(low[vertex], entered[other])
                else:
                    entered[other] = low[other] = len(entered)
                    stack.append((other, vertex, iter(adjacency[other])))
    return bridges


@dataclass(frozen=True)
class Point:
    ref: str
    x: float
    y: float


def _points(points: list[Point], limit: int = MAX_POINTS) -> None:
    if not isinstance(points, list) or len(points) > limit:
        raise ValueError(f"at most {limit} points are supported")
    seen = set()
    for p in points:
        if not isinstance(p, Point) or not isinstance(p.ref, str) or not 1 <= len(p.ref) <= 64 or p.ref in seen:
            raise ValueError("each point needs a unique label, 1..64 characters")
        if any(type(v) not in (int, float) or not isfinite(v) or abs(v) > 10000 for v in (p.x, p.y)):
            raise ValueError("coordinates must be finite numbers within +/-10000")
        seen.add(p.ref)


def _number(value: float, name: str, *, positive: bool = False) -> None:
    if type(value) not in (int, float) or not isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"invalid {name}")


def _distance(a: Point, b: Point) -> float:
    return dist((a.x, a.y), (b.x, b.y))


def density_clusters(points: list[Point], eps: float, min_samples: int) -> list[list[str]]:
    """DBSCAN clusters in a Euclidean plane. Noise is omitted, self counts."""
    _points(points, MAX_CLUSTER_POINTS)
    _number(eps, "eps", positive=True)
    if type(min_samples) is not int or min_samples < 1:
        raise ValueError("min_samples must be a positive integer")
    if min_samples > len(points):
        return []
    # Cell width >= eps; an extra cell guards floating-point boundary rounding.
    # A minimum width prevents overflow for tiny eps and bounded coordinates.
    cell_width = max(eps, 1e-9)
    cells: dict[tuple[int, int], list[int]] = {}
    for i, point in enumerate(points):
        key = (floor(point.x / cell_width), floor(point.y / cell_width))
        cells.setdefault(key, []).append(i)

    def nearby(index: int) -> list[int]:
        p = points[index]
        x, y = floor(p.x / cell_width), floor(p.y / cell_width)
        return [j for dx in (-2, -1, 0, 1, 2) for dy in (-2, -1, 0, 1, 2)
                for j in cells.get((x + dx, y + dy), ())
                if _distance(p, points[j]) <= eps]

    visited: set[int] = set()
    assigned: set[int] = set()
    clusters = []
    for i in range(len(points)):
        if i in visited:
            continue
        visited.add(i)
        neighbours = nearby(i)
        if len(neighbours) < min_samples:
            continue
        group = []
        pending = list(neighbours)
        queued = set(neighbours)
        while pending:
            current = pending.pop()
            if current not in visited:
                visited.add(current)
                neighbours = nearby(current)
                if len(neighbours) >= min_samples:
                    for other in neighbours:
                        if other not in queued:
                            queued.add(other)
                            pending.append(other)
            if current not in assigned:
                assigned.add(current)
                group.append(points[current].ref)
        clusters.append(sorted(group))
    return clusters


def route_distance(order: list[Point], start: Point, return_to_start: bool = True) -> float:
    path = [start, *order]
    if order and return_to_start:
        path.append(start)
    return sum(_distance(a, b) for a, b in zip(path, path[1:]))


@dataclass(frozen=True)
class Route:
    refs: tuple[str, ...]
    distance_km: float
    duration_min: float
    omitted: tuple[str, ...]


def plan_route(points: list[Point], start: Point, *, budget_min: float = 60,
               speed_kmh: float = 5, stop_min: float = 3,
               return_to_start: bool = True) -> Route:
    """Nearest neighbour, up to ten best-improvement 2-opt moves, then trim."""
    _points(points)
    _points([start])
    if start.ref in {p.ref for p in points} or type(return_to_start) is not bool:
        raise ValueError("start must have its own label; return_to_start must be bool")
    _number(budget_min, "budget")
    _number(speed_kmh, "speed", positive=True)
    _number(stop_min, "stop duration")
    remaining = list(points)
    ordered = []
    current = start
    while remaining:
        chosen = min(remaining, key=lambda p: (_distance(current, p), p.ref))
        ordered.append(chosen)
        remaining.remove(chosen)
        current = chosen
    length = route_distance(ordered, start, return_to_start)
    for _ in range(10):
        best_delta = -1e-9
        best_move = None
        for i in range(len(ordered) - 1):
            before = start if i == 0 else ordered[i - 1]
            first = ordered[i]
            for j in range(i + 1, len(ordered)):
                last = ordered[j]
                after = ordered[j + 1] if j + 1 < len(ordered) else (start if return_to_start else None)
                # Euclidean distances are symmetric; internal reversed edges cancel.
                delta = _distance(before, last) - _distance(before, first)
                if after is not None:
                    delta += _distance(first, after) - _distance(last, after)
                if delta < best_delta:
                    best_delta, best_move = delta, (i, j)
        if best_move is None:
            break
        i, j = best_move
        ordered[i:j + 1] = reversed(ordered[i:j + 1])
        length = route_distance(ordered, start, return_to_start)
    omitted = []
    while ordered and length / speed_kmh * 60 + len(ordered) * stop_min > budget_min:
        last = ordered.pop()
        previous = ordered[-1] if ordered else start
        length -= _distance(previous, last)
        if return_to_start:
            length += _distance(previous, start) - _distance(last, start)
        length = max(0.0, length)
        omitted.append(last.ref)
    # Recompute once so the reported duration uses the actual retained route.
    length = route_distance(ordered, start, return_to_start)
    return Route(tuple(p.ref for p in ordered), length,
                 length / speed_kmh * 60 + len(ordered) * stop_min, tuple(omitted))


if __name__ == "__main__":
    print("Bridges:", sorted(graph_bridges([("A", "B"), ("B", "C"), ("C", "A"), ("C", "D")])))
    demo = [Point("A", 1, 0), Point("B", 1, 1), Point("C", 2, 1), Point("D", 8, 8)]
    print("Clusters:", density_clusters(demo, eps=1.5, min_samples=2))
    print("Route:", plan_route(demo, Point("start", 0, 0), budget_min=65))
