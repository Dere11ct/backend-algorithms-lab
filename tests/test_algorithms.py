import random
import unittest
from math import hypot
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
        for edges in [[("A", "A")], [(True, "B")], [("A",)], [("A", "B")] * 2001,
                      [(str(i), str(i+1)) for i in range(201)]]:
            with self.assertRaises(ValueError):
                graph_bridges(edges)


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
                       [Point(str(i), 0, 0) for i in range(101)], [Point("A", True, 0)]]:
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
