import json

import numpy as np

from ml.granularity_replay import count_workload, entity_workload, forecast_exports


def test_layouts_keep_identical_crud_bytes_and_primary_homes():
    rows = entity_workload(42, windows=16, payload_bytes=128)
    assert rows == entity_workload(42, windows=16, payload_bytes=128)
    assert rows != entity_workload(43, windows=16, payload_bytes=128)
    counts = [count_workload(rows, buckets, 16) for buckets in (20, 80)]
    np.testing.assert_array_equal(counts[1].reshape(16, 4, 20, 2).sum(axis=1), counts[0])
    assert all((row["key"] % 20) % 5 == (row["key"] % 80) % 5 for row in rows)
    assert {row["operation"] for row in rows} == {"CREATE", "UPDATE", "DELETE", "GET", "WINDOW"}

def test_no_hot_candidates_export_header_and_zero_charge(tmp_path):
    plan = {"models": ["recent-window"], "decision_windows": [6]}
    (tmp_path / "inputs").mkdir()
    (tmp_path / "inputs/plan.json").write_text(json.dumps(plan))
    (tmp_path / "training_history.json").write_text("{}")
    forecast_exports(tmp_path, tmp_path, plan, np.zeros((7, 80, 2)))
    folder = tmp_path / "forecasts/recent-window"
    assert (folder / "forecasts.csv").read_text().splitlines() == [
        "window,bucket,predicted_gets,confidence,prediction_ms"]
    assert json.loads((folder / "metadata.json").read_text())["total_prediction_ms"] == 0
