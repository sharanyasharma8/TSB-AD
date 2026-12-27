"""Regression tests for the MCD support-fraction retry path."""

import importlib
import unittest
from unittest.mock import patch

import numpy as np


mcd_module = importlib.import_module("TSB_AD.models.MCD")


class MCDSupportFractionTest(unittest.TestCase):
    def test_default_support_fraction_retries_from_minimum_valid_value(self):
        attempts = []

        class StubMinCovDet:
            def __init__(self, support_fraction=None, **kwargs):
                self.support_fraction = support_fraction

            def fit(self, X, y=None):
                attempts.append(self.support_fraction)
                if len(attempts) < 3:
                    raise ValueError("singular covariance")
                self.dist_ = np.arange(X.shape[0], dtype=float)
                return self

        X = np.arange(24, dtype=float).reshape(12, 2)
        detector = mcd_module.MCD(
            slidingWindow=1, normalize=False, random_state=0
        )

        with patch.object(mcd_module, "MinCovDet", StubMinCovDet):
            fitted = detector.fit(X)

        self.assertIsNone(attempts[0])
        np.testing.assert_allclose(attempts[1:], [0.625, 0.725])
        self.assertIs(fitted, detector)
        self.assertEqual(detector.decision_scores_.shape, (12,))

    def test_retry_stops_before_invalid_support_fraction(self):
        attempts = []

        class AlwaysFailMinCovDet:
            def __init__(self, support_fraction=None, **kwargs):
                self.support_fraction = support_fraction

            def fit(self, X, y=None):
                attempts.append(self.support_fraction)
                raise ValueError("singular covariance")

        X = np.arange(24, dtype=float).reshape(12, 2)
        detector = mcd_module.MCD(
            slidingWindow=1,
            normalize=False,
            support_fraction=0.8,
            random_state=0,
        )

        with patch.object(mcd_module, "MinCovDet", AlwaysFailMinCovDet):
            with self.assertRaisesRegex(ValueError, "singular covariance"):
                detector.fit(X)

        np.testing.assert_allclose(attempts, [0.8, 0.9])


if __name__ == "__main__":
    unittest.main()
