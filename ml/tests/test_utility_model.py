import unittest

import numpy as np

from ml.predict_utility_ensemble import aggregate_predictions
from ml.predict_utility_lstm import select_candidate_indices
from ml.train_utility_gbdt import calculate_binary_metrics, select_labeled_split
from ml.train_utility_lstm import select_labeled_samples
from ml.utility_model import (
    predict_compact_utility_bundle,
    predict_utility_bundle,
    recent_trend_gets,
    signed_expm1,
    signed_log1p,
)


class _Booster:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float64)

    def predict(self, _features):
        return self.values


class _Estimator:
    def __init__(self, values):
        self.booster_ = _Booster(values)


class UtilityModelTests(unittest.TestCase):
    def test_signed_log_transform_round_trips_negative_and_positive_values(self):
        values = np.asarray([-100.0, -1.0, 0.0, 1.0, 100.0])
        np.testing.assert_allclose(signed_expm1(signed_log1p(values)), values)

    def test_prediction_restores_utility_and_clips_auxiliary_outputs(self):
        utilities = np.asarray([-12.0, 24.0])
        bundle = {
            "benefit_classifier": _Estimator([0.2, 0.8]),
            "utility_regressor": _Estimator(signed_log1p(utilities)),
            "load_regressor": _Estimator([-0.2, 1.4]),
            "duration_regressor": _Estimator([-1.0, 5.0]),
            "prediction_horizon_windows": 3,
        }
        x = np.zeros((2, 6, 5), dtype=np.float32)
        probability, utility, share, duration = predict_utility_bundle(bundle, x)
        np.testing.assert_allclose(probability, [0.2, 0.8])
        np.testing.assert_allclose(utility, utilities)
        np.testing.assert_allclose(share, [0.0, 1.0])
        np.testing.assert_allclose(duration, [0.0, 3.0])

    def test_binary_metrics_use_probabilities_at_requested_threshold(self):
        metrics = calculate_binary_metrics(
            np.asarray([1.0, 1.0, 0.0, 0.0]),
            np.asarray([0.9, 0.4, 0.6, 0.1]),
            threshold=0.5,
        )
        self.assertEqual(metrics["true_positive"], 1)
        self.assertEqual(metrics["false_positive"], 1)
        self.assertEqual(metrics["false_negative"], 1)
        self.assertEqual(metrics["true_negative"], 1)
        self.assertAlmostEqual(metrics["f1"], 0.5)

    def test_compact_prediction_uses_one_regressor_and_latest_observed_gets(self):
        utilities = np.asarray([-5.0, 10.0])
        bundle = {
            "utility_regressor": _Estimator(signed_log1p(utilities)),
            "feature_names": ["get_count", "put_count"],
            "feature_mean": [100.0, 20.0],
            "feature_std": [10.0, 5.0],
        }
        x = np.zeros((2, 3, 2), dtype=np.float32)
        x[:, -1, 0] = [2.0, -3.0]
        utility, latest_gets = predict_compact_utility_bundle(bundle, x)
        np.testing.assert_allclose(utility, utilities)
        np.testing.assert_allclose(latest_gets, [120.0, 70.0])

    def test_recent_trend_extrapolates_the_last_two_observations(self):
        bundle = {
            "feature_names": ["get_count", "put_count"],
            "feature_mean": [100.0, 20.0],
            "feature_std": [10.0, 5.0],
        }
        x = np.zeros((2, 3, 2), dtype=np.float32)
        x[0, -2:, 0] = [1.0, 3.0]
        x[1, -2:, 0] = [2.0, -2.0]
        np.testing.assert_allclose(recent_trend_gets(bundle, x), [150.0, 40.0])

    def test_relative_get_features_are_restored_with_each_sample_threshold(self):
        bundle = {
            "feature_names": ["get_to_threshold_ratio", "read_ratio"],
            "feature_mean": [0.5, 0.8],
            "feature_std": [0.25, 0.1],
        }
        x = np.zeros((2, 3, 2), dtype=np.float32)
        x[0, -2:, 0] = [0.0, 2.0]
        x[1, -2:, 0] = [2.0, -2.0]
        thresholds = np.asarray([100.0, 200.0])
        np.testing.assert_allclose(
            recent_trend_gets(bundle, x, thresholds), [150.0, 0.0]
        )

    def test_partial_utility_labels_select_matching_samples(self):
        split = {
            "x": np.zeros((3, 2, 1), dtype=np.float32),
            "trace_id": np.asarray(["a", "a", "b"]),
            "target_window": np.asarray([5, 6, 5]),
            "bucket_id": np.asarray([1, 2, 1]),
            "threshold": np.asarray([10.0, 10.0, 20.0]),
        }
        selected, utility = select_labeled_samples(
            split, {("a", 6, 2): -3.0, ("b", 5, 1): 7.0}
        )
        self.assertEqual(selected["x"].shape[0], 2)
        np.testing.assert_array_equal(selected["target_window"], [6, 5])
        np.testing.assert_allclose(utility, [-3.0, 7.0])
        selected_tree, utility_tree = select_labeled_split(
            split, {("a", 6, 2): -3.0, ("b", 5, 1): 7.0}
        )
        np.testing.assert_array_equal(selected_tree["target_window"], [6, 5])
        np.testing.assert_allclose(utility_tree, [-3.0, 7.0])

    def test_utility_ensemble_penalizes_disagreement(self):
        probabilities = np.asarray([[0.9, 0.8], [0.7, 0.8]], dtype=np.float64)
        utilities = np.asarray([[10.0, 20.0], [-10.0, 20.0]], dtype=np.float64)

        probability, utility = aggregate_predictions(
            probabilities,
            utilities,
            utility_aggregation="mean",
            probability_penalty=1.0,
            utility_penalty=1.0,
        )

        np.testing.assert_allclose(probability, [0.7, 0.8])
        np.testing.assert_allclose(utility, [-10.0, 20.0])

    def test_candidate_selection_uses_trend_but_requires_minimum_current_load(self):
        rows = [
            {"trace_id": "a", "window_id": 7, "bucket_id": 0, "threshold": 100},
            {"trace_id": "a", "window_id": 7, "bucket_id": 1, "threshold": 100},
            {"trace_id": "a", "window_id": 7, "bucket_id": 2, "threshold": 100},
        ]
        selected = select_candidate_indices(
            rows,
            current_gets=np.asarray([80.0, 60.0, 20.0]),
            trend_gets=np.asarray([80.0, 110.0, 200.0]),
            top_k=1,
            minimum_current_ratio=0.25,
        )
        self.assertEqual(selected, [1])


if __name__ == "__main__":
    unittest.main()
