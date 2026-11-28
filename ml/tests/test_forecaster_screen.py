import argparse
import csv
import json

import numpy as np
import pytest

from ml.screen_forecasters import Predictor, metrics, normalized, origins, prepare
from ml.screen_forecasters import digest, write_json
from scripts.summarize_forecaster_screen import audit_graph


def test_origin_selection_does_not_use_future_load():
    data = np.ones((2, 2, 30), dtype=np.float32)
    before = origins(data, 6, 3, 10, 13)
    data[:, :, 10:] *= 1000
    assert np.array_equal(before, origins(data, 6, 3, 10, 13))
    assert np.array_equal(before[:, 1], [10, 10])
    assert (origins(data, 6, 3, 10, 18)[:, 1] + 3 <= 18).all()


def test_metric_values_and_shape_checks():
    truth = np.array([[[10, 10, 0], [1, 2, 3]]], dtype=np.float32)
    result = metrics(truth, truth, np.array([5]), np.array(["a"]))
    assert result["get_wape_pct"] == 0
    assert result["persistent_hot_f1"] == 1
    assert metrics(truth, np.zeros_like(truth), np.array([5]), np.array(["a"]))["get_wape_pct"] == 100
    with pytest.raises(ValueError, match="shape"):
        metrics(truth, truth[:, :, :1], np.array([5]), np.array(["a"]))
    changed = truth.copy()
    changed[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        metrics(truth, changed, np.array([5]), np.array(["a"]))


def test_normalization_is_reversible_and_handles_zero_history():
    x = np.array([[[0, 4, 8], [0, 0, 0]]], dtype=np.float32)
    z, scale = normalized(x)
    np.testing.assert_allclose(np.expm1(z) * scale, x, atol=1e-6)
    assert (scale >= 1).all()


def test_short_toto_context_is_not_silently_padded(tmp_path):
    with pytest.raises(ValueError, match="refusing to invent"):
        Predictor("toto-4m", np.zeros((2, 2, 6), dtype=np.float32),
                  np.zeros((2, 2, 3), dtype=np.float32), 3, "cpu", tmp_path, 42)


def test_prepare_has_no_training_label_or_threshold_leakage(tmp_path):
    def build(root, alter_validation):
        root.mkdir()
        path = root / "example.csv"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["window_id", "bucket_id", "get_count", "put_count"])
            writer.writeheader()
            for t in range(40):
                for bucket in range(2):
                    writer.writerow({"window_id": t, "bucket_id": bucket,
                                     "get_count": 10000 if alter_validation and t >= 28 else 10 + t,
                                     "put_count": 1})
        manifest = root / "manifest.json"
        manifest.write_text(json.dumps([{"trace_id": "example", "bucket_count": 2, "window_count": 40}]))
        output = root / "prepared"
        prepare(argparse.Namespace(output_dir=output, manifest=manifest, context=6, horizon=3,
                                   train_cases_per_trace=128, validation_cases_per_trace=128, seed=42))
        return dict(np.load(output / "cases.npz", allow_pickle=False))
    original, changed = build(tmp_path / "a", False), build(tmp_path / "b", True)
    for name in ("train_x", "train_y", "train_threshold", "validation_threshold"):
        assert np.array_equal(original[name], changed[name])
    assert (original["train_origin"] + 3 <= 28).all()
    assert (original["validation_origin"] + 3 <= 34).all()
    assert not np.array_equal(original["validation_y"], changed["validation_y"])
    first = original["validation_origin"] == 28
    assert np.array_equal(original["validation_x"][first], changed["validation_x"][first])


def test_saved_graph_audit_checks_forecasts_and_serialized_files(tmp_path):
    graph = tmp_path / "graph"
    source = tmp_path / "source"
    model = source / "toto-4m"
    graph.mkdir()
    model.mkdir(parents=True)
    prediction = np.array([[[10., 11., 12.], [1., 1., 1.]]])
    data = {"validation_y": prediction, "validation_threshold": np.array([5.]),
            "validation_trace": np.array(["a"])}
    np.savez_compressed(graph / "predictions.npz", predictions=prediction)
    np.savez_compressed(model / "predictions.npz", predictions=prediction)
    write_json(model / "metrics.json", {"revision": "frozen-model"})
    binary = graph / "toto4m-batch1.pt"
    binary.write_bytes(b"test artifact, not a loadable model")
    settings = {"dataset_sha256": "test-data", "context": 32, "horizon": 3}
    result = {"status": "passed", "serialized_reload_verified": True, **settings,
              "checkpoint": {"revision": "frozen-model"}, "graph_sha256": {"1": digest(binary)},
              "accuracy": metrics(prediction, prediction, data["validation_threshold"], data["validation_trace"]),
              "eager_cpu_64": {"p50_ms": 2.}, "graph_cpu_64": {"p50_ms": 1.}, "paired_cpu_speedup": 2.}
    write_json(graph / "result.json", result)
    assert audit_graph(graph, data, settings, {"toto-4m": source})["identical_hotspot_classifications"]
    np.savez_compressed(graph / "predictions.npz", predictions=np.zeros_like(prediction))
    with pytest.raises(AssertionError):
        audit_graph(graph, data, settings, {"toto-4m": source})
    binary.write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash changed"):
        audit_graph(graph, data, settings, {"toto-4m": source})
