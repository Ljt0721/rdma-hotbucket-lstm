import csv
import json

import numpy as np

from ml.coalescing_unique_control import build
from ml.export_coalescing_study import utility_predict
from ml.granularity_replay import count_workload


def test_unique_control_is_unique_inside_existing_batches(tmp_path):
    parent = tmp_path / "parent/inputs"
    parent.mkdir(parents=True)
    (parent / "plan.json").write_text(json.dumps(dict(nodes=5, buckets=80, history=6, horizon=3,
        ttl=3, read_batch_size=32, threshold=20, route_aware_load=True)))
    root = tmp_path / "control"
    build(parent.parent, root)
    rows = list(csv.DictReader((root / "inputs/workload.csv").open()))
    batch, window = [], None
    for row in rows:
        if row["operation"] != "GET" or len(batch) == 32 or row["window"] != window:
            assert len(set(batch)) == len(batch)
            batch = []
        if row["operation"] == "GET":
            batch.append(row["key"]); window = row["window"]
    assert len(set(batch)) == len(batch)
    converted = [dict(r, window=int(r["window"]), key=int(r["key"])) for r in rows]
    expected = count_workload(converted, 80, 14)
    np.testing.assert_array_equal(expected, np.load(root / "inputs/offered_counts.npz")["counts"])
    assert {r["operation"] for r in rows} == {"CREATE", "GET", "UPDATE", "WINDOW"}


def test_utility_adapter_uses_selected_bucket_history_only():
    history = np.zeros((6, 4, 2))
    history[:, 2, 0] = 30
    state = dict(family="poisson-ewma", params=dict(prior_windows=1, prior_write_rate=.05))
    actual = utility_predict(state, history, [2], 3)
    assert actual.shape == (1,) and 0 < actual[0] <= 30
    history[:, 0, :] = 100000
    np.testing.assert_array_equal(actual, utility_predict(state, history, [2], 3))
