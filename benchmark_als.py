"""Model-only benchmark using the dense regularized ALS updates from ouatu.ro/blog/als/."""

import argparse
import linecache
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as real_np

from preflight import ShapeMismatch, np as fake_np


def score(np, ratings, initial_item_factors, score_against, iterations, reg=0.1):
    """Fit the article's dense ALS update, then compute the residual's shape."""
    v = initial_item_factors
    eye = np.eye(v.shape[1], dtype=real_np.float32)
    for _ in range(iterations):
        u = np.linalg.solve(v.T @ v + reg * eye, v.T @ ratings.T).T
        v = np.linalg.solve(u.T @ u + reg * eye, u.T @ ratings).T
    residual = u @ v.T - score_against  # The intentionally late shape check.
    return residual.shape


def run_trial(np, ratings, factors, target, iterations, *, expect_failure):
    start = perf_counter()
    try:
        shape = score(np, ratings, factors, target, iterations)
    except (ValueError, ShapeMismatch) as exc:
        elapsed = perf_counter() - start
        # Reject any early solve/shape failure rather than timing the wrong error.
        tb = exc.__traceback__
        while tb and tb.tb_frame.f_code is not score.__code__:
            tb = tb.tb_next
        source = linecache.getline(__file__, tb.tb_lineno).strip() if tb else ""
        if not expect_failure or not source.startswith("residual ="):
            raise
        return elapsed, str(exc).splitlines()[0]
    elapsed = perf_counter() - start
    if expect_failure or shape != ratings.shape:
        raise AssertionError(f"unexpected success/output shape: {shape}")
    return elapsed, str(shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ratings", type=Path, help="MovieLens 100K u.data file")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--rank", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    if min(args.iterations, args.rank, args.repeats) < 1:
        parser.error("iterations, rank and repeats must be positive")

    rows = real_np.loadtxt(args.ratings, dtype=int, usecols=(0, 1, 2))
    user, item, rating = rows.T
    ratings = real_np.zeros((int(user.max()), int(item.max())), dtype=real_np.float32)
    ratings[user - 1, item - 1] = rating
    v = real_np.random.default_rng(42).standard_normal((ratings.shape[1], args.rank),
                                                       dtype=real_np.float32)
    backends = (("NumPy", real_np, ratings, v),
                ("Preflight", fake_np, fake_np.empty(ratings.shape), fake_np.empty(v.shape)))

    print(f"NumPy {real_np.__version__}; {len(rows):,} ratings; matrix {ratings.shape}; "
          f"rank {args.rank}; {args.iterations} iterations; {args.repeats} timed runs per case")
    for failure in (False, True):
        # A score matrix missing its last item is a deliberate shape error,
        # not a claim that the original article contains a bug.
        targets = {name: r[:, :-1] if failure else r for name, _, r, _ in backends}
        samples = {name: [] for name, *_ in backends}
        print("Late mismatch:" if failure else "Valid input:")
        for name, np, r, factors in backends:
            _, result = run_trial(np, r, factors, targets[name], args.iterations,
                                  expect_failure=failure)
            print(f"  {name}: {result}")
        for i in range(args.repeats):
            for name, np, r, factors in backends[::(-1 if i % 2 else 1)]:
                time, _ = run_trial(np, r, factors, targets[name], args.iterations,
                                    expect_failure=failure)
                samples[name].append(time)
        for name, times in samples.items():
            ms = [round(t * 1000, 3) for t in times]
            print(f"  {name}: median {median(times) * 1000:.3f} ms; runs {ms}")
        print(f"  NumPy / Preflight: {median(samples['NumPy']) / median(samples['Preflight']):.1f}x")


if __name__ == "__main__":
    main()
