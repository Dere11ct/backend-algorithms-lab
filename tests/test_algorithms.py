import random
import unittest
from math import hypot
from unittest.mock import patch
import algorithms
from algorithms import Point, density_clusters, graph_bridges, plan_route, route_distance


class GraphTests(unittest.TestCase):
    def test_cycle_bridge_duplicates_and_disconnected_components(self):
        edges = [("A", "B"), ("B", "C"), ("C", "A"), ("C", "D"), ("B", "A"), ("X", "Y")]
        self.assertEqual(graph_bridges(edges), {("C", "D"), ("X", "Y")})
        self.assertEqual(graph_bridges([]), set())

    def test_matches_independent_edge_removal_oracle(self):
        rng = random.Random(17)
        for _ in range(40):
            nodes = [str(i) for i in range(8)]
            edges = [(a, b) for i, a in enumerate(nodes) for b in nodes[i+1:] if rng.random() < .3]
            expected = set()
            for a, b in edges:
                adjacency = {node: set() for node in nodes}
                for x, y in edges:
                    if (x, y) != (a, b):
                        adjacency[x].add(y)
                        adjacency[y].add(x)
                reached = {a}
                queue = [a]
                while queue:
                    current = queue.pop()
                    for other in adjacency[current] - reached:
                        reached.add(other)
                        queue.append(other)
                if b not in reached:
                    expected.add((a, b))
            self.assertEqual(graph_bridges(edges), expected)

    def test_invalid_and_oversized_graphs(self):
        for edges in [[("A", "A")], [(True, "B")], [("A",)]]:
            with self.assertRaises(ValueError):
                graph_bridges(edges)
        with patch.object(algorithms, "MAX_EDGES", 2), self.assertRaises(ValueError):
            graph_bridges([("A", "B")] * 3)
        with patch.object(algorithms, "MAX_VERTICES", 2), self.assertRaises(ValueError):
            graph_bridges([("A", "B"), ("B", "C")])

    def test_long_chain_does_not_use_python_recursion(self):
        edges = [(str(i), str(i+1)) for i in range(10000)]
        expected = {tuple(sorted(edge)) for edge in edges}
        self.assertEqual(graph_bridges(edges), expected)
        self.assertEqual(graph_bridges(edges + [("0", "10000")]), set())


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.start = Point("start", 0, 0)

    def test_dbscan_noise_border_and_core(self):
        points = [Point("border", 0, 0), Point("core", 1, 0), Point("end", 2, 0), Point("noise", 9, 9)]
        self.assertEqual(density_clusters(points, 1.1, 3), [["border", "core", "end"]])
        self.assertEqual(density_clusters([], 1, 2), [])

    def test_dbscan_two_groups(self):
        points = [Point("A", 0, 0), Point("B", .1, 0), Point("C", 5, 5), Point("D", 5.1, 5)]
        self.assertEqual(density_clusters(points, .2, 2), [["A", "B"], ["C", "D"]])

    def test_dbscan_grid_matches_independent_brute_force(self):
        def brute(points, eps, minimum):
            neighbours = [[j for j, q in enumerate(points) if hypot(p.x-q.x, p.y-q.y) <= eps] for p in points]
            visited, assigned, groups = set(), set(), []
            for seed in range(len(points)):
                if seed in visited:
                    continue
                visited.add(seed)
                if len(neighbours[seed]) < minimum:
                    continue
                pending, group = [seed], set()
                while pending:
                    current = pending.pop()
                    if current in assigned:
                        continue
                    assigned.add(current)
                    visited.add(current)
                    group.add(points[current].ref)
                    if len(neighbours[current]) >= minimum:
                        pending.extend(j for j in neighbours[current] if j not in assigned)
                groups.append(tuple(sorted(group)))
            return sorted(groups)

        rng = random.Random(71)
        for _ in range(40):
            points = [Point(str(i), rng.uniform(-3, 3), rng.uniform(-3, 3)) for i in range(40)]
            for eps, minimum in ((.3, 2), (.8, 4), (2, 3)):
                self.assertEqual(sorted(map(tuple, density_clusters(points, eps, minimum))), brute(points, eps, minimum))
        self.assertEqual(density_clusters([Point("A", 0, 0), Point("B", 0, 0)], 1e-320, 2), [["A", "B"]])
        # hypot rounds this distance to 1.0 across a grid-cell boundary.
        self.assertEqual(density_clusters([Point("A", -1e-16, 0), Point("B", 1, 0)], 1, 2), [["A", "B"]])

    def test_sparse_dbscan_does_not_scan_all_pairs(self):
        points = [Point(str(i), i*2, 0) for i in range(1000)]
        with patch.object(algorithms, "_distance", wraps=algorithms._distance) as distance:
            self.assertEqual(density_clusters(points, .5, 2), [])
            self.assertEqual(distance.call_count, len(points))

    def test_2opt_delta_matches_full_reversal_open_and_closed(self):
        rng = random.Random(12)
        points = [Point(str(i), rng.random()*4, rng.random()*4) for i in range(12)]
        for closed in (False, True):
            initial = route_distance(points, self.start, closed)
            for i in range(len(points)-1):
                for j in range(i+1, len(points)):
                    before = self.start if i == 0 else points[i-1]
                    after = points[j+1] if j+1 < len(points) else (self.start if closed else None)
                    d = lambda a, b: hypot(a.x-b.x, a.y-b.y)
                    delta = d(before, points[j]) - d(before, points[i])
                    if after is not None:
                        delta += d(points[i], after) - d(points[j], after)
                    reversed_order = points[:i] + points[i:j+1][::-1] + points[j+1:]
                    self.assertAlmostEqual(delta, route_distance(reversed_order, self.start, closed) - initial)

    def test_2opt_distance_evaluations_are_quadratic(self):
        rng = random.Random(33)
        n = 50
        points = [Point(str(i), rng.random()*4, rng.random()*4) for i in range(n)]
        with patch.object(algorithms, "_distance", wraps=algorithms._distance) as distance:
            plan_route(points, self.start, budget_min=10000)
            # NN + ten candidate sweeps (four boundaries) + eleven full lengths.
            self.assertLessEqual(distance.call_count, n*(n+1)//2 + 10*2*n*(n-1) + 12*(n+1))

    def test_known_trip_includes_return_and_stop(self):
        points = [Point("A", 1, 0)]
        result = plan_route(points, self.start, budget_min=27, stop_min=3)
        self.assertEqual(result.refs, ("A",))
        self.assertEqual(result.distance_km, 2)
        self.assertEqual(result.duration_min, 27)
        self.assertEqual(plan_route(points, self.start, budget_min=26).refs, ())
        self.assertEqual(plan_route(points, self.start, return_to_start=False).duration_min, 15)

    def test_empty_and_zero_budget(self):
        self.assertEqual(plan_route([], self.start).duration_min, 0)
        self.assertEqual(plan_route([Point("A", 1, 0)], self.start, budget_min=0).refs, ())

    def test_trimmed_route_reports_actual_open_and_closed_distance(self):
        points = [Point("A", -2, 1), Point("B", 1, -1), Point("C", 3, 2), Point("D", 2, 0)]
        original = list(points)
        by_ref = {p.ref: p for p in points}
        for closed in (False, True):
            for budget in (0, 10, 40, 70, 120, 1000):
                result = plan_route(points, self.start, budget_min=budget, return_to_start=closed)
                kept = [by_ref[ref] for ref in result.refs]
                actual_distance = route_distance(kept, self.start, closed)
                self.assertAlmostEqual(result.distance_km, actual_distance)
                self.assertAlmostEqual(result.duration_min, actual_distance/5*60 + len(kept)*3)
                self.assertLessEqual(result.duration_min, budget + 1e-8)
        self.assertEqual(points, original)

    def test_route_budget_membership_and_2opt_non_regression(self):
        rng = random.Random(42)
        points = [Point(str(i), rng.random()*4, rng.random()*4) for i in range(12)]
        # Independent nearest-neighbour baseline; points have distinct distances.
        remaining = points.copy()
        baseline = []
        current = self.start
        while remaining:
            chosen = min(remaining, key=lambda p: hypot(current.x-p.x, current.y-p.y))
            baseline.append(chosen)
            remaining.remove(chosen)
            current = chosen
        full = plan_route(points, self.start, budget_min=10000)
        self.assertLessEqual(full.distance_km, route_distance(baseline, self.start) + 1e-8)
        for budget in (0, 15, 60, 120, 10000):
            result = plan_route(points, self.start, budget_min=budget)
            self.assertLessEqual(result.duration_min, budget + 1e-8)
            self.assertEqual(len(result.refs), len(set(result.refs)))
            self.assertEqual(set(result.refs) | set(result.omitted), {p.ref for p in points})
            self.assertFalse(set(result.refs) & set(result.omitted))
        self.assertEqual(len(points), 12)

    def test_rejects_invalid_parameters(self):
        for points in [[Point("A", float("nan"), 0)], [Point("A", 0, 0), Point("A", 1, 1)],
                       [Point(str(i), 0, 0) for i in range(algorithms.MAX_POINTS+1)], [Point("A", True, 0)]]:
            with self.assertRaises(ValueError):
                plan_route(points, self.start)
        for kwargs in ({"speed_kmh": 0}, {"budget_min": -1}, {"stop_min": float("inf")},
                       {"return_to_start": "yes"}):
            with self.assertRaises(ValueError):
                plan_route([], self.start, **kwargs)
        with self.assertRaises(ValueError):
            density_clusters([], 1, True)


if __name__ == "__main__":
    unittest.main()
