"""Bounded, offline graph and routing examples using synthetic coordinates."""
from __future__ import annotations

from dataclasses import dataclass
from math import dist, isfinite

MAX_POINTS = 100
MAX_VERTICES = 200
MAX_EDGES = 2000


def graph_bridges(edges: list[tuple[str, str]]) -> set[tuple[str, str]]:
    """Bridges of a simple undirected graph; repeated pairs collapse to one edge."""
    if not isinstance(edges, list) or len(edges) > MAX_EDGES:
        raise ValueError("edges must be a list of at most 2000 pairs")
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
        raise ValueError("at most 200 vertices are supported")
    entered: dict[str, int] = {}
    low: dict[str, int] = {}
    bridges: set[tuple[str, str]] = set()

    def visit(vertex: str, parent: str | None) -> None:
        entered[vertex] = low[vertex] = len(entered)
        for other in sorted(adjacency[vertex]):
            if other == parent:
                continue
            if other not in entered:
                visit(other, vertex)
                low[vertex] = min(low[vertex], low[other])
                if low[other] > entered[vertex]:
                    bridges.add(tuple(sorted((vertex, other))))
            else:
                low[vertex] = min(low[vertex], entered[other])

    for vertex in sorted(adjacency):
        if vertex not in entered:
            visit(vertex, None)
    return bridges


@dataclass(frozen=True)
class Point:
    ref: str
    x: float
    y: float


def _points(points: list[Point]) -> None:
    if not isinstance(points, list) or len(points) > MAX_POINTS:
        raise ValueError("at most 100 points are supported")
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
    _points(points)
    _number(eps, "eps", positive=True)
    if type(min_samples) is not int or min_samples < 1:
        raise ValueError("min_samples must be a positive integer")
    neighbours = [[j for j, q in enumerate(points) if _distance(p, q) <= eps] for p in points]
    visited: set[int] = set()
    assigned: set[int] = set()
    clusters = []
    for i in range(len(points)):
        if i in visited:
            continue
        visited.add(i)
        if len(neighbours[i]) < min_samples:
            continue
        group = []
        pending = [i]
        queued = {i}
        while pending:
            current = pending.pop()
            if current not in assigned:
                assigned.add(current)
                group.append(points[current].ref)
            if current not in visited:
                visited.add(current)
            if len(neighbours[current]) >= min_samples:
                for other in neighbours[current]:
                    if other not in assigned and other not in queued:
                        queued.add(other)
                        pending.append(other)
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
    """Nearest neighbour, up to ten 2-opt passes, then trim the tail to budget."""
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
        improved = False
        for i in range(len(ordered) - 1):
            for j in range(i + 1, len(ordered)):
                candidate = ordered[:i] + ordered[i:j + 1][::-1] + ordered[j + 1:]
                candidate_length = route_distance(candidate, start, return_to_start)
                if candidate_length < length - 1e-9:
                    ordered, length, improved = candidate, candidate_length, True
        if not improved:
            break
    omitted = []
    while ordered and length / speed_kmh * 60 + len(ordered) * stop_min > budget_min:
        omitted.append(ordered.pop().ref)
        length = route_distance(ordered, start, return_to_start)
    return Route(tuple(p.ref for p in ordered), length,
                 length / speed_kmh * 60 + len(ordered) * stop_min, tuple(omitted))


if __name__ == "__main__":
    print("Bridges:", sorted(graph_bridges([("A", "B"), ("B", "C"), ("C", "A"), ("C", "D")])))
    demo = [Point("A", 1, 0), Point("B", 1, 1), Point("C", 2, 1), Point("D", 8, 8)]
    print("Clusters:", density_clusters(demo, eps=1.5, min_samples=2))
    print("Route:", plan_route(demo, Point("start", 0, 0), budget_min=65))
