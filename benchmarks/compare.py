"""Compare trusted local Git baseline with current code; no third-party packages."""
from __future__ import annotations
import argparse
import importlib.util
import json
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def full_recompute_route(m, points, start):
    """Same best-improvement policy and ten-move budget, full path per candidate."""
    m._points(points)
    m._points([start])
    remaining, ordered, current = list(points), [], start
    while remaining:
        chosen = min(remaining, key=lambda p: (m._distance(current, p), p.ref))
        ordered.append(chosen)
        remaining.remove(chosen)
        current = chosen
    length = m.route_distance(ordered, start)
    for _ in range(10):
        best_length = length - 1e-9
        best_order = None
        for i in range(len(ordered)-1):
            for j in range(i+1, len(ordered)):
                candidate = ordered[:i] + ordered[i:j+1][::-1] + ordered[j+1:]
                candidate_length = m.route_distance(candidate, start)
                if candidate_length < best_length:
                    best_length, best_order = candidate_length, candidate
        if best_order is None:
            break
        ordered, length = best_order, best_length
    return tuple(p.ref for p in ordered), length


def measure(fn):
    fn()  # Warm-up excluded from timing.
    samples = []
    for _ in range(5):
        started = time.perf_counter()
        fn()
        samples.append((time.perf_counter()-started)*1000)
    tracemalloc.start()
    fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {"median_ms": round(statistics.median(samples), 3),
            "min_ms": round(min(samples), 3), "max_ms": round(max(samples), 3),
            "peak_kib": round(peak/1024, 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-ref', required=True, help='Trusted commit in this repository')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    # Load only code from a trusted commit. This deliberately executes that revision.
    content = subprocess.check_output(['git', 'show', f'{args.baseline_ref}:algorithms.py'], cwd=ROOT)
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)/'baseline.py'
        path.write_bytes(content)
        old = load(path, 'benchmark_baseline')
        new = load(ROOT/'algorithms.py', 'benchmark_current')
        # Raise only the old demo's input cap to compare 1000-point clustering.
        old.MAX_POINTS = 1000
        rng = random.Random(42)
        xy = [(rng.random()*50, rng.random()*50) for _ in range(1000)]
        route_xy = [(rng.random()*4, rng.random()*4) for _ in range(100)]
        old_sparse = [old.Point(str(i), *p) for i, p in enumerate(xy)]
        new_sparse = [new.Point(str(i), *p) for i, p in enumerate(xy)]
        old_dense = [old.Point(str(i), 0, 0) for i in range(1000)]
        new_dense = [new.Point(str(i), 0, 0) for i in range(1000)]
        route = [new.Point(str(i), *p) for i, p in enumerate(route_xy)]
        start = new.Point('start', 0, 0)
        edges = [(str(i), str(i+1)) for i in range(180)]
        canonical = lambda groups: sorted(map(tuple, groups))
        assert canonical(old.density_clusters(old_sparse, .3, 3)) == canonical(new.density_clusters(new_sparse, .3, 3))
        assert canonical(old.density_clusters(old_dense, 1, 3)) == canonical(new.density_clusters(new_dense, 1, 3))
        expected_refs, expected_length = full_recompute_route(new, route, start)
        actual = new.plan_route(route, start, budget_min=10000)
        assert actual.refs == expected_refs
        assert abs(actual.distance_km - expected_length) < 1e-8
        assert old.graph_bridges(edges) == new.graph_bridges(edges)
        tasks = {
            'dbscan_sparse_1000': (lambda: old.density_clusters(old_sparse, .3, 3), lambda: new.density_clusters(new_sparse, .3, 3)),
            'dbscan_dense_1000': (lambda: old.density_clusters(old_dense, 1, 3), lambda: new.density_clusters(new_dense, 1, 3)),
            '2opt_100_equal_policy': (lambda: full_recompute_route(new, route, start), lambda: new.plan_route(route, start, budget_min=10000)),
            'bridges_chain_180': (lambda: old.graph_bridges(edges), lambda: new.graph_bridges(edges)),
        }
        result = {'python': platform.python_version(), 'machine': platform.machine(),
                  'baseline_ref': args.baseline_ref, 'repetitions': 5, 'results': {}}
        for name, (before, after) in tasks.items():
            result['results'][name] = {'before': measure(before), 'after': measure(after)}
            print(name, result['results'][name], flush=True)
        if args.output:
            args.output.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
