import numpy as np
import pytest

from ml.replica_survival import usable_reads, features, candidate_origins, baseline_predictions, decision_scores
from ml.replica_survival import synthetic_count_series


def test_first_write_ends_useful_lifetime_including_its_window():
    future = np.array([[[10, 20, 30], [0, 0, 0]],
                       [[10, 20, 30], [0, 1, 0]],
                       [[10, 20, 30], [1, 0, 0]]], dtype=np.float32)
    np.testing.assert_array_equal(usable_reads(future), [60, 10, 0])
    with pytest.raises(ValueError): usable_reads(-future)


def test_relative_features_are_topology_free_and_scale_transfers():
    history = np.array([[[2, 4, 6], [0, 0, 0]]], dtype=np.float32)
    x, scale = features(history)
    changed, bigger = features(history * 100)
    np.testing.assert_allclose(x, changed)
    np.testing.assert_allclose(scale * 100, bigger)
    assert x.shape == (1, 3, 5)


def test_candidates_use_history_and_do_not_cross_split_boundaries():
    counts = np.zeros((2, 2, 20), dtype=np.float32)
    counts[:, 0] = 10
    before = candidate_origins(counts, 6, 3, 6, 12, 5)
    counts[:, :, 12:] = 1000
    np.testing.assert_array_equal(before, candidate_origins(counts, 6, 3, 6, 12, 5))
    assert (before[:, 1] + 3 <= 12).all()


def test_write_aware_baseline_reduces_but_does_not_invent_demand():
    history = np.ones((2, 2, 6), dtype=np.float32) * 10
    history[0, 1] = 0
    pred = baseline_predictions(history, 3)
    assert pred["write-aware-ewma"][0] > pred["write-aware-ewma"][1]
    assert (pred["write-aware-ewma"] <= pred["ewma"]).all()
    scores = decision_scores(np.array([100., 0.]), np.array([100., 100.]))
    assert scores[0]["copies"] == 2 and scores[0]["harmful_copies"] == 1
    assert scores[0]["net_saved_read_equivalents"] == 48


def test_synthetic_domains_are_reproducible_nonnegative_and_distinct():
    first = synthetic_count_series(42, 16)
    np.testing.assert_array_equal(first, synthetic_count_series(42, 16))
    assert not np.array_equal(first, synthetic_count_series(43, 16))
    assert first.shape == (16, 2, 96) and (first >= 0).all()
    assert (first[:, 1] == 0).any() and (first[:, 1] > 0).any()
