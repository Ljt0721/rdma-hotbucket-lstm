import numpy as np
import pytest

from ml.utility_screen import (
    COSTS,
    history_features,
    poisson_survival_reads,
    predict_model,
    prefix_table,
    purged_inner_split,
    score_domains,
)


def test_history_features_ignore_all_windows_at_or_after_origin():
    counts = np.zeros((2, 2, 11))
    counts[0, 0, :6] = [10, 15, 20, 25, 30, 35]
    counts[0, 1, :6] = [0, 0, 2, 0, 0, 0]
    counts[1, 0, :6] = 20
    origin = 6
    before = history_features(counts[:, :, origin - 6:origin])
    counts[:, :, origin:] = 1e6
    after = history_features(counts[:, :, origin - 6:origin])
    np.testing.assert_array_equal(before.matrix, after.matrix)
    np.testing.assert_array_equal(before.quiet_age, [3, 6])
    np.testing.assert_allclose(before.write_frequency, [1 / 6, 0])
    assert before.matrix.shape[1] == len(before.names) == len(set(before.names))
    assert before.matrix[0, before.names.index("get_short_minus_long_log")] > 0


def test_relative_and_absolute_features_have_different_scaling():
    history = np.array([[[10., 20., 30., 40.], [0., 2., 1., 0.]]])
    a, b = history_features(history), history_features(10 * history)
    relative = np.array([name.startswith("relative_") for name in a.names])
    absolute = a.names.index("log_get_lag1")
    np.testing.assert_allclose(a.matrix[:, relative], b.matrix[:, relative])
    np.testing.assert_allclose(b.matrix[:, absolute], [np.log1p(400)])
    np.testing.assert_allclose(b.get_ewma, 10 * a.get_ewma)
    np.testing.assert_allclose(a.get_ewma, [0.3 * 40 + 0.7 * (0.3 * 30 + 0.7 * (0.3 * 20 + 0.7 * 10))])
    with pytest.raises(ValueError):
        history_features(-history)


def test_public_inner_cut_is_per_source_and_purges_crossing_labels():
    trace = np.array(["a"] * 5 + ["b"] * 5)
    origin = np.array([9, 10, 11, 12, 13, 6, 7, 8, 9, 10])
    sources = {"a": {"train_end": 17}, "b": {"train_end": 13}, "empty": {"train_end": 8}}
    split = purged_inner_split(trace, origin, sources, horizon=3)
    np.testing.assert_array_equal(np.flatnonzero(split.fit), [0, 5])
    np.testing.assert_array_equal(np.flatnonzero(split.tune), [3, 4, 8, 9])
    np.testing.assert_array_equal(np.flatnonzero(split.purged), [1, 2, 6, 7])
    assert split.source_cuts["a"] == {"train_end": 17, "cut": 12, "fit": 1, "tune": 2, "purged": 2}
    assert split.source_cuts["b"]["cut"] == 9
    assert split.source_cuts["empty"]["tune"] == 0
    with pytest.raises(ValueError, match="past train_end"):
        purged_inner_split(["a"], [15], sources, horizon=3)
    with pytest.raises(ValueError, match="missing source boundaries"):
        purged_inner_split(["unknown"], [9], sources, horizon=3)


def test_synthetic_partition_keeps_whole_series_and_ignores_row_order():
    trace = np.array([f"synthetic-train-{series:04d}" for series in range(8)] * 3)
    origin = np.repeat([6, 12, 95], 8)
    split = purged_inner_split(trace, origin, {}, horizon=3)
    reversed_split = purged_inner_split(trace[::-1], origin[::-1], {}, horizon=3)
    np.testing.assert_array_equal(reversed_split.fit[::-1], split.fit)
    assert len(split.fit_series) == 6 and len(split.tune_series) == 2
    assert set(split.fit_series).isdisjoint(split.tune_series)
    assert set(split.fit_series + split.tune_series) == set(trace)
    assert not split.purged.any()
    for name in np.unique(trace):
        assert np.unique(split.fit[trace == name]).size == 1


def test_poisson_baseline_counts_partial_mutation_window():
    prediction = poisson_survival_reads(np.array([30., 30., 30.]), np.array([0., 0.5, 1.]), 3)
    np.testing.assert_allclose(prediction, [90, 60 * (1 - np.exp(-1.5)), 30 * (1 - np.exp(-3))])
    assert np.all(np.diff(prediction) < 0)


def test_prefix_table_uses_fit_labels_including_zeros_and_shrinks_empty_cells():
    history = np.zeros((3, 2, 6))
    history[:, 0] = [[30], [30], [150]]
    features = history_features(history)
    fit = np.array([True, True, False])
    table = prefix_table(features, np.array([0., 12.]), fit, prior=16)
    pred, _, _ = predict_model({"family": "prefix-mean", "params": {}, "table": table}, features, 3)
    np.testing.assert_allclose(pred, [6., 6., 6.])


def test_utility_scores_by_domain_keep_gate_wape_blank_and_account_for_regret():
    truth = np.array([0., 20., 40.])
    trace = np.array(["public-a", "public-a", "synthetic-val-0000"])
    copy = np.broadcast_to(np.array([[True], [False], [True]]), (3, len(COSTS)))
    rows = score_domains("gate", truth, trace, (None, copy, None))
    public, synthetic = [next(row for row in rows if row["domain"] == d and row["cost"] == 4)
                         for d in ("public", "synthetic")]
    assert public["wape_pct"] is None
    assert public["net_saved_read_equivalents"] == -4
    assert public["oracle_regret_read_equivalents"] == 10
    assert public["harmful_loss_read_equivalents"] == 4 and public["missed_gain_read_equivalents"] == 6
    assert synthetic["net_saved_read_equivalents"] == 16
    assert synthetic["oracle_regret_read_equivalents"] == 0
