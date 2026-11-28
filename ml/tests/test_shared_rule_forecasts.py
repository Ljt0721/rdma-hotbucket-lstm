import numpy as np

from ml.shared_rule_forecasts import make_workload, select_candidates, causal_features


def test_same_trace_counts_and_all_crud_are_reproducible():
    rows, counts = make_workload(20261113)
    again, other = make_workload(20261113)
    assert rows == again and np.array_equal(counts, other)
    assert {r["operation"] for r in rows} == {"CREATE", "GET", "UPDATE", "DELETE", "WINDOW"}
    assert counts.shape == (48, 16, 2)
    assert len(rows) == 128 + 48 * 38
    assert (counts.sum(axis=(1, 2)) == 37).all()
    observed = np.zeros_like(counts)
    started = False
    for row in rows:
        if row["operation"] == "WINDOW": started = True; continue
        if started:
            observed[row["window"], row["key"] % 16, 0 if row["operation"] == "GET" else 1] += 1
    np.testing.assert_array_equal(observed, counts)


def test_candidate_selection_uses_observed_history_only():
    _, counts = make_workload(42)
    before = select_candidates(counts[:32])
    counts[32:] = 100000
    assert before == select_candidates(counts[:32])
    assert select_candidates(np.zeros((32, 16, 2))) == []


def test_relative_features_are_past_only_and_correctly_scaled():
    history = np.zeros((32, 16, 2), dtype=np.float32)
    history[:, 0, 0] = 40
    features = causal_features(history, [0], ["get_to_threshold_ratio", "read_ratio", "home_node_logical_load_ratio"])
    np.testing.assert_array_equal(features, np.tile([2, 1, 2], (1, 6, 1)))
