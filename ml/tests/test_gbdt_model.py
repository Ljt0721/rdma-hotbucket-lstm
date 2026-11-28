import unittest

import numpy as np

from ml.gbdt_model import flatten_sequences, predict_bundle


class _Booster:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float64)

    def predict(self, _features):
        return self.values


class _Estimator:
    def __init__(self, values):
        self.booster_ = _Booster(values)


class GbdtModelTests(unittest.TestCase):
    def test_flatten_sequences_preserves_sample_order(self):
        x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        flattened = flatten_sequences(x)
        self.assertEqual(flattened.shape, (2, 12))
        np.testing.assert_array_equal(flattened[1], np.arange(12, 24))

    def test_duration_prediction_keeps_zero_and_caps_the_horizon(self):
        bundle = {
            "classifier": _Estimator([0.2, 0.8]),
            "load_regressor": _Estimator([-0.1, 1.2]),
            "duration_regressor": _Estimator([-0.4, 4.5]),
            "prediction_horizon_windows": 3,
        }
        x = np.zeros((2, 6, 5), dtype=np.float32)
        probability, share, duration = predict_bundle(bundle, x)
        np.testing.assert_allclose(probability, [0.2, 0.8])
        np.testing.assert_allclose(share, [0.0, 1.0])
        np.testing.assert_allclose(duration, [0.0, 3.0])


if __name__ == "__main__":
    unittest.main()
