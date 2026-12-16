"""Analytic checks for the temperature-selection calculations."""

import unittest

import numpy as np

from notebook_design import design_weights, temperature_information


class TestTemperatureDesign(unittest.TestCase):
    def test_information_for_one_observable(self):
        def linear_model(temperature, parameters):
            return parameters[0] + parameters[1] * temperature

        matrices = temperature_information(linear_model, [1, 2], [3, 4])
        expected = np.array([[[1, 1], [1, 1]], [[1, 2], [2, 4]]])
        self.assertEqual(matrices.shape, expected.shape)
        self.assertTrue(np.isfinite(matrices).all())
        # The centered derivative of this linear observable is exact up to roundoff / step.
        np.testing.assert_allclose(matrices, expected, rtol=1e-9)

    def test_minimum_total_weight(self):
        # Each temperature measures a separate parameter with unit sensitivity.
        information = np.array([np.diag([1, 0]), np.diag([0, 1])])
        target = np.diag([2, 3])
        weights, total, status = design_weights(information, target, max_iters=10000)
        self.assertEqual(status, "optimal")
        self.assertEqual(weights.shape, (2,))
        self.assertTrue(np.isfinite(weights).all())
        # Allow for the SCS stopping tolerance (1e-10) on this unit-scale problem.
        np.testing.assert_allclose(weights, [2, 3], atol=1e-8, rtol=0)
        self.assertAlmostEqual(total, 5.0, delta=1e-8)
        slack = np.einsum("t,tij->ij", weights, information) - target
        self.assertGreaterEqual(np.linalg.eigvalsh(slack).min(), -1e-8)
