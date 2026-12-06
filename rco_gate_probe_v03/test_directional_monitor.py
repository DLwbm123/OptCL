"""Focused checks of geometry, singular behavior and the conditional null."""
import math
import unittest

import numpy as np
from scipy.stats import t as student_t

from directional_monitor import DirectionalMonitor, directional_statistic


class DirectionalMonitorTests(unittest.TestCase):
    def test_exact_geometry_and_reference_threshold(self):
        g = np.array([-3., 4., 0.])
        m = np.array([2., 0., 0.])
        monitor = DirectionalMonitor(dimension=3)
        out = monitor.observe(g, m, 5)
        self.assertEqual(out["x"], -3.)
        self.assertEqual(out["q"], 16.)
        self.assertAlmostEqual(out["score"], -3/math.sqrt(8))
        self.assertEqual(out["critical_value"], float(student_t.ppf(.05/32, 2)))
        self.assertEqual(out["alert"], out["score"] < out["critical_value"])

    def test_independent_positive_homogeneity_and_float32(self):
        rng = np.random.default_rng(101)
        g, m = rng.normal(size=(2, 64))
        base = directional_statistic(g, m)["score"]
        for gs, ms in ((.01, 12.), (40., .125), (1e5, 1e-5)):
            self.assertAlmostEqual(directional_statistic(gs*g, ms*m)["score"], base, places=12)
        self.assertAlmostEqual(directional_statistic(g.astype(np.float32), m.astype(np.float32))["score"], base, places=6)

    def test_zero_momentum_skips_and_zero_gradient_is_degenerate(self):
        monitor = DirectionalMonitor(4)
        out = monitor.observe(np.ones(4), np.zeros(4), 10)
        self.assertFalse(out["ready"])
        self.assertFalse(out["active"])
        self.assertFalse(out["alert"])
        out = monitor.observe(np.zeros(4), np.ones(4), 10)
        self.assertTrue(out["degenerate"])
        self.assertEqual(out["score"], 0.)
        self.assertFalse(out["alert"])

    def test_rank_one_failure_is_visible_not_vetoed(self):
        monitor = DirectionalMonitor(4)
        m = np.array([1., 0., 0., 0.])
        negative = monitor.observe(-2*m, m, 10)
        self.assertTrue(negative["degenerate"])
        self.assertEqual(negative["score"], -math.inf)
        self.assertTrue(negative["alert"])
        positive = monitor.observe(2*m, m, 10)
        self.assertEqual(positive["score"], math.inf)
        self.assertFalse(positive["alert"])

    def test_warmup_and_input_integrity_with_no_adaptive_state(self):
        monitor = DirectionalMonitor(4, warmup=50)
        g, m = np.array([-10., 1., 0., 0.]), np.array([1., 0., 0., 0.])
        original_g, original_m = g.copy(), m.copy()
        settings = tuple(getattr(monitor, key) for key in monitor.__slots__)
        self.assertFalse(monitor.observe(g, m, 49)["alert"])
        self.assertTrue(monitor.observe(g, m, 50)["alert"])
        np.testing.assert_array_equal(g, original_g)
        np.testing.assert_array_equal(m, original_m)
        self.assertEqual(settings, tuple(getattr(monitor, key) for key in monitor.__slots__))
        self.assertFalse(any(isinstance(v, np.ndarray) for v in settings))

    def test_invalid_dimensions_counts_and_nonfinite_inputs(self):
        for dimension in (0, 1, 2.5, True):
            with self.assertRaises(ValueError):
                DirectionalMonitor(dimension)
        monitor = DirectionalMonitor(3)
        with self.assertRaises(ValueError):
            monitor.observe(np.ones(4), np.ones(4), 10)
        with self.assertRaises(ValueError):
            monitor.observe(np.ones(3), np.ones(3), -1)
        with self.assertRaises(FloatingPointError):
            monitor.observe(np.array([np.nan, 1., 2.]), np.ones(3), 10)
        with self.assertRaises(TypeError):
            monitor.observe(np.ones(3, dtype=np.int64), np.ones(3), 10)

    def test_spherical_null_tail_across_scales(self):
        # A fixed, known direction avoids adaptive-direction/parameter effects.
        # This is a formula check with a conservative 5-SE tolerance, not tuning.
        d, n, alpha = 8, 100_000, .05/32
        samples = np.random.default_rng(98213).normal(size=(n, d))
        critical = float(student_t.ppf(alpha, d-1))
        rates = []
        for scale in (.1, 1., 4.):
            g = scale*samples
            score = g[:, 0]/np.sqrt(np.sum(g[:, 1:]**2, axis=1)/(d-1))
            rate = np.mean(score < critical)
            rates.append(rate)
            self.assertLess(abs(rate-alpha), 5*math.sqrt(alpha*(1-alpha)/n)+1/n)
        self.assertEqual(rates[0], rates[1])
        self.assertEqual(rates[1], rates[2])


if __name__ == "__main__":
    unittest.main()
