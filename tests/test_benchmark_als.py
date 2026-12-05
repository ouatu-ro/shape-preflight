import unittest

import numpy as real_np

from benchmark_als import run_trial
from preflight import np as fake_np


class ALSBenchmarkTest(unittest.TestCase):
    def test_both_backends_reach_the_same_late_error(self):
        real_r = real_np.arange(20, dtype=float).reshape(4, 5)
        real_v = real_np.random.default_rng(42).standard_normal((5, 2))
        for np, ratings, factors in (
            (real_np, real_r, real_v),
            (fake_np, fake_np.empty(real_r.shape), fake_np.empty(real_v.shape)),
        ):
            with self.subTest(backend=np):
                _, result = run_trial(np, ratings, factors, ratings, 2, expect_failure=False)
                self.assertEqual(result, "(4, 5)")
                _, result = run_trial(np, ratings, factors, ratings[:, :-1], 2,
                                      expect_failure=True)
                self.assertIn("broadcast", result)
