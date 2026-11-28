from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ml.dataset import FEATURE_NAMES, build_dataset, load_split


class DatasetTests(unittest.TestCase):
    def test_dataset_uses_future_targets_and_chronological_splits(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            trace_path = root / "trace.csv"
            columns = [
                "trace_id",
                "pattern",
                "window_id",
                "bucket_id",
                "requests_per_window",
                "severe_get_threshold",
                *FEATURE_NAMES,
            ]
            with trace_path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=columns)
                writer.writeheader()
                for window in range(20):
                    for bucket in (1, 2):
                        gets = window * 100 if bucket == 1 else 50
                        writer.writerow(
                            {
                                "trace_id": "test-trace",
                                "pattern": "ramp",
                                "window_id": window,
                                "bucket_id": bucket,
                                "requests_per_window": 2000,
                                "severe_get_threshold": 1200,
                                "get_count": gets,
                                "put_count": 20,
                                "read_ratio": gets / max(1, gets + 20),
                                "request_share": (gets + 20) / 2000,
                                "home_node_logical_load_ratio": (gets + 20) / 1000,
                            }
                        )

            output_dir = root / "dataset"
            metadata = build_dataset(
                paths=[trace_path],
                output_dir=output_dir,
                sequence_length=3,
                train_fraction=0.50,
                validation_fraction=0.25,
            )
            training = load_split(output_dir, "train")
            validation = load_split(output_dir, "validation")
            test = load_split(output_dir, "test")

            self.assertEqual(training["x"].shape[1:], (3, len(FEATURE_NAMES)))
            self.assertTrue(np.all(training["target_window"] < 10))
            self.assertTrue(np.all((validation["target_window"] >= 10) & (validation["target_window"] < 15)))
            self.assertTrue(np.all(test["target_window"] >= 15))
            hot_index = np.where(
                (test["bucket_id"] == 1) & (test["target_window"] == 15)
            )[0][0]
            self.assertEqual(test["target_get_count"][hot_index], 1500)
            self.assertEqual(test["y_hot"][hot_index], 1)
            self.assertEqual(metadata["trace_count"], 1)
            self.assertEqual(metadata["skipped_non_contiguous_samples"], 0)

    def test_persistence_mode_uses_observed_hotspots_and_future_horizon(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            trace_path = root / "trace.csv"
            columns = [
                "trace_id",
                "pattern",
                "window_id",
                "bucket_id",
                "requests_per_window",
                "severe_get_threshold",
                *FEATURE_NAMES,
            ]
            gets_by_window = [
                10, 10, 10, 10, 130, 140, 135, 20, 130, 20,
                20, 20, 130, 140, 150, 20, 20, 20, 20, 20,
            ]
            with trace_path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=columns)
                writer.writeheader()
                for window, gets in enumerate(gets_by_window):
                    writer.writerow(
                        {
                            "trace_id": "persistence-trace",
                            "pattern": "burst",
                            "window_id": window,
                            "bucket_id": 1,
                            "requests_per_window": 200,
                            "severe_get_threshold": 100,
                            "get_count": gets,
                            "put_count": 10,
                            "read_ratio": gets / (gets + 10),
                            "request_share": (gets + 10) / 200,
                            "home_node_logical_load_ratio": (gets + 10) / 100,
                        }
                    )

            output_dir = root / "dataset"
            metadata = build_dataset(
                paths=[trace_path],
                output_dir=output_dir,
                sequence_length=3,
                prediction_horizon_windows=3,
                minimum_persistent_hot_windows=2,
                require_current_hotspot=True,
                train_fraction=0.50,
                validation_fraction=0.25,
            )
            samples = [
                load_split(output_dir, name)
                for name in ("train", "validation", "test")
            ]
            current_flags = np.concatenate(
                [sample["current_is_severe"] for sample in samples]
            )
            future_counts = np.concatenate(
                [sample["future_severe_windows"] for sample in samples]
            )
            labels = np.concatenate([sample["y_hot"] for sample in samples])

            self.assertTrue(np.all(current_flags == 1))
            self.assertTrue(
                np.array_equal(labels, (future_counts >= 2).astype(np.float32))
            )
            self.assertEqual(metadata["prediction_horizon_windows"], 3)
            self.assertEqual(metadata["minimum_persistent_hot_windows"], 2)
            self.assertTrue(metadata["require_current_hotspot"])

    def test_dataset_can_hold_out_complete_traces(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            paths = []
            columns = [
                "trace_id", "pattern", "window_id", "bucket_id",
                "requests_per_window", "severe_get_threshold", "dataset_split",
                *FEATURE_NAMES,
            ]
            assignments = {
                "twitter-train": "train",
                "twitter-validation": "validation",
                "twitter-test": "test",
            }
            for trace_id, dataset_split in assignments.items():
                path = root / "{}.csv".format(trace_id)
                paths.append(path)
                with path.open("w", newline="", encoding="utf-8") as output:
                    writer = csv.DictWriter(output, fieldnames=columns)
                    writer.writeheader()
                    for window in range(12):
                        gets = 130 if window >= 3 else 20
                        writer.writerow(
                            {
                                "trace_id": trace_id,
                                "pattern": "twitter-production",
                                "window_id": window,
                                "bucket_id": 1,
                                "requests_per_window": 200,
                                "severe_get_threshold": 100,
                                "dataset_split": dataset_split,
                                "get_count": gets,
                                "put_count": 10,
                                "read_ratio": gets / (gets + 10),
                                "request_share": (gets + 10) / 200,
                                "home_node_logical_load_ratio": (gets + 10) / 100,
                            }
                        )

            output_dir = root / "dataset"
            metadata = build_dataset(
                paths=paths,
                output_dir=output_dir,
                sequence_length=3,
                prediction_horizon_windows=2,
                minimum_persistent_hot_windows=1,
                require_current_hotspot=True,
            )

            for split, trace_id in (
                ("train", "twitter-train"),
                ("validation", "twitter-validation"),
                ("test", "twitter-test"),
            ):
                stored = load_split(output_dir, split)
                self.assertGreater(stored["x"].shape[0], 0)
                self.assertEqual(set(stored["trace_id"].tolist()), {trace_id})
            self.assertEqual(
                metadata["split_rule"], "trace-level split from dataset_split column"
            )

    def test_robust_clipping_uses_training_split_only_and_preserves_raw_values(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            paths = []
            columns = [
                "trace_id", "pattern", "dataset_split", "window_id", "bucket_id",
                "requests_per_window", "severe_get_threshold", "get_count",
                "get_to_threshold_ratio",
            ]
            for trace_id, dataset_split in (
                ("train-trace", "train"),
                ("validation-trace", "validation"),
                ("test-trace", "test"),
            ):
                path = root / "{}.csv".format(trace_id)
                paths.append(path)
                with path.open("w", newline="", encoding="utf-8") as output:
                    writer = csv.DictWriter(output, fieldnames=columns)
                    writer.writeheader()
                    for window in range(12):
                        ratio = float(window + 1)
                        if dataset_split == "test" and window >= 4:
                            ratio = 1000.0
                        writer.writerow(
                            {
                                "trace_id": trace_id,
                                "pattern": "synthetic",
                                "dataset_split": dataset_split,
                                "window_id": window,
                                "bucket_id": 1,
                                "requests_per_window": 100,
                                "severe_get_threshold": 10,
                                "get_count": 20,
                                "get_to_threshold_ratio": ratio,
                            }
                        )

            output_dir = root / "dataset"
            metadata = build_dataset(
                paths=paths,
                output_dir=output_dir,
                sequence_length=3,
                feature_names=("get_to_threshold_ratio",),
                scaler="robust",
                clip_lower_quantile=0.10,
                clip_upper_quantile=0.90,
            )
            test = load_split(output_dir, "test")
            transform = metadata["feature_transform"]
            upper_bound = float(transform["upper_bounds"][0])
            restored = test["x"] * float(transform["scale"][0]) + float(
                transform["center"][0]
            )

            self.assertEqual(transform["scaler"], "robust")
            self.assertLess(upper_bound, 1000.0)
            self.assertEqual(float(test["x_raw"].max()), 1000.0)
            self.assertLessEqual(float(restored.max()), upper_bound + 1e-5)
            self.assertGreater(
                transform["clipped_values"]["test"]["get_to_threshold_ratio"][
                    "above_upper_bound"
                ],
                0,
            )


if __name__ == "__main__":
    unittest.main()
