import numpy as np

from ml.tune_survival_baselines import (
    ALPHAS,
    CONTEXTS,
    PRIOR_RATES,
    candidate_grid,
    ewma_weights,
    predict_reads,
    tune_on_public,
)


def test_grid_stays_small_and_covers_all_survival_combinations():
    grid = candidate_grid()
    assert sum(map(len, grid.values())) == 88
    expected = {(w, a, r) for w in CONTEXTS for a in ALPHAS for r in PRIOR_RATES}
    for family in ("write-aware-ewma", "poisson-ewma"):
        assert {(c["context"], c["read_alpha"], c["prior_mutation_rate"]) for c in grid[family]} == expected


def test_ewma_trims_context_but_retains_three_window_horizon():
    history = np.array([[[900., 800., 700., 600., 10., 30.], [0., 0., 0., 0., 0., 0.]]])
    prediction = predict_reads(history, "ewma", {"context": 2, "read_alpha": 0.3})
    np.testing.assert_allclose(prediction, [3 * (0.7 * 10 + 0.3 * 30)])
    np.testing.assert_allclose(ewma_weights(6, 0.3).sum(), 1)


def test_last_window_trend_clips_negative_extrapolation():
    history = np.array([[[100., 20.], [0., 0.]], [[10., 20.], [0., 0.]]])
    pred = predict_reads(history, "last-window-trend", {"context": 2, "multiplier": 0.5})
    np.testing.assert_allclose(pred, [0, 75])


def test_survival_accounts_for_observed_mutations_and_prior():
    history = np.array([[[20., 20.], [0., 0.]], [[20., 20.], [1., 0.]]])
    params = {"context": 2, "read_alpha": 0.3, "prior_mutation_rate": 0}
    for family in ("write-aware-ewma", "poisson-ewma"):
        pred = predict_reads(history, family, params)
        np.testing.assert_allclose(pred[0], 60)
        assert 0 < pred[1] < pred[0]
        prior = predict_reads(history, family, {**params, "prior_mutation_rate": 0.2})
        assert (prior < pred).all()


def test_tune_freezes_one_candidate_per_family_and_breaks_ties_by_id():
    history = np.zeros((2, 2, 6))
    truth = np.array([0., 100.])
    scores, candidates, winners = tune_on_public(history, truth, np.array(["p1", "p2"]))
    assert len(scores) == 88 * 5
    assert len(winners) == 4
    assert all(name.endswith("__00") for name in winners)
    assert sum(c["frozen_for_validation"] for c in candidates) == len(winners)
