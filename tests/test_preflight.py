import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest

import numpy as real_np

from preflight import CouldNotCheck, ShapeMismatch, np


MLP = textwrap.dedent("""\
    import numpy as np

    def mlp(x, w1, b, w2):
        h = np.maximum(x @ w1 + b, 0)
        return h @ w2

    x = np.zeros((32, 64))
    w1 = np.zeros((64, 16))
    b = np.zeros((16,))
    w2 = np.zeros((16, 8))
    print(mlp(x, w1, b, w2).shape)
    """)


class DryRunTest(unittest.TestCase):
    def run_script(self, source, *, no_site=False):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "nn.py"
            script.write_text(source)
            env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
            return subprocess.run(
                [sys.executable, *(["-S"] if no_site else []), str(script)],
                env=env, capture_output=True, text=True, timeout=15,
            )

    def test_change_only_the_import(self):
        real = self.run_script(MLP)
        # With site-packages disabled, there is no NumPy backend to fall back to.
        dry = self.run_script(MLP.replace("import numpy as np", "from preflight import np"),
                              no_site=True)
        self.assertEqual(real.returncode, 0, real.stderr)
        self.assertEqual(dry.returncode, 0, dry.stderr)
        self.assertEqual(real.stdout, "(32, 8)\n")
        self.assertEqual(dry.stdout, real.stdout)

    def test_bad_bias_points_to_mlp_source(self):
        dry = self.run_script(MLP.replace("np.zeros((16,))", "np.zeros((15,))")
                              .replace("import numpy as np", "from preflight import np"),
                              no_site=True)
        self.assertNotEqual(dry.returncode, 0)
        self.assertIn("nn.py:4: add: cannot broadcast (32, 16) and (15,) (16 != 15)", dry.stderr)
        self.assertIn("h = np.maximum(x @ w1 + b, 0)", dry.stderr)

    def test_broadcast_matches_numpy(self):
        for a, b in [((1,), (32,)), ((0,), (1,)), ((2, 1, 4), (3, 1)), ((), (3,))]:
            with self.subTest(a=a, b=b):
                self.assertEqual((np.empty(a) + np.empty(b)).shape,
                                 (real_np.empty(a) + real_np.empty(b)).shape)
        with self.assertRaises(ShapeMismatch):
            np.empty((2, 3)) + np.empty((2, 4))

    def test_inplace_cannot_expand_output(self):
        target = np.empty((1, 3))
        with self.assertRaisesRegex(ShapeMismatch, "in-place output cannot expand"):
            target += np.empty((2, 3))
        target += np.empty((3,))
        self.assertEqual(target.shape, (1, 3))

    def test_matmul_matches_numpy(self):
        for a, b in [((4,), (4,)), ((3, 4), (4,)), ((4,), (2, 4, 5)),
                     ((2, 1, 3, 4), (1, 7, 4, 5)), ((3, 0), (0, 5))]:
            with self.subTest(a=a, b=b):
                self.assertEqual((np.zeros(a) @ np.zeros(b)).shape,
                                 (real_np.zeros(a) @ real_np.zeros(b)).shape)
        with self.assertRaisesRegex(ShapeMismatch, "64 == 48"):
            np.empty((32, 64)) @ np.empty((48, 16))

    def test_reshape_transpose_and_slicing(self):
        real, fake = real_np.zeros((2, 3, 4)), np.zeros((2, 3, 4))
        for key in [(None, Ellipsis, slice(None, None, -2)),
                    (slice(None), 1, -1), (), (Ellipsis, None)]:
            with self.subTest(key=key):
                self.assertEqual(fake[key].shape, real[key].shape)
        self.assertEqual(fake.reshape(-1, 2).T.shape, real.reshape(-1, 2).T.shape)
        self.assertEqual(np.transpose(fake, (1, -1, 0)).shape, (3, 4, 2))
        with self.assertRaises(ShapeMismatch):
            fake.reshape(5, -1)
        with self.assertRaises(ShapeMismatch):
            fake[:, 3]

    def test_eye_and_solve_match_numpy_shapes(self):
        for m in (None, 5):
            self.assertEqual(np.eye(3, m, dtype=float).shape, real_np.eye(3, m).shape)
        for rhs in ((3,), (3, 5)):
            self.assertEqual(np.linalg.solve(np.eye(3), np.ones(rhs)).shape,
                             real_np.linalg.solve(real_np.eye(3), real_np.ones(rhs)).shape)
        with self.assertRaisesRegex(ShapeMismatch, "square"):
            np.linalg.solve(np.eye(3, 4), np.ones(3))
        with self.assertRaisesRegex(ShapeMismatch, "incompatible"):
            np.linalg.solve(np.eye(3), np.ones((4, 2)))
        with self.assertRaisesRegex(CouldNotCheck, "batched"):
            np.linalg.solve(np.zeros((2, 3, 3)), np.ones((2, 3, 1)))
        with self.assertRaisesRegex(CouldNotCheck, "np.linalg.norm"):
            np.linalg.norm(np.ones(3))

    def test_unsupported_is_not_a_pass(self):
        tensor = np.empty((5,))
        with self.assertRaisesRegex(CouldNotCheck, "np.sum"):
            np.sum(tensor)
        with self.assertRaises(CouldNotCheck):
            bool(tensor)
        with self.assertRaises(CouldNotCheck):
            real_np.asarray(tensor)
        with self.assertRaises(CouldNotCheck):
            tensor[[0, 2]]
        with self.assertRaises(CouldNotCheck):
            tensor == 0


if __name__ == "__main__":
    unittest.main()
