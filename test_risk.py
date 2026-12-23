import unittest
import numpy as np
from risk import solve, cvar


class RiskTest(unittest.TestCase):
    def test_fraction(self):
        self.assertAlmostEqual(cvar([-3, -1, 0, 0, 0], 0.7), 3.5 / 1.5)

    def test_constant(self):
        self.assertAlmostEqual(cvar(np.ones(20) * 0.001), -0.001)

    def test_diversified(self):
        x = np.tile([[0.03, -0.02], [-0.02, 0.03]], (25, 1))
        np.testing.assert_allclose(solve(x), [0.5, 0.5])

    def test_poor_mean(self):
        with self.assertRaises(AssertionError):
            solve(np.zeros((35, 2)))


if __name__ == "__main__":
    unittest.main()
