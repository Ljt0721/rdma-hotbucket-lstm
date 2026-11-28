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


def test_request_order_counts_only_reads_before_first_bucket_mutation():
    future = np.array([[[10, 20, 30], [0, 1, 0]],
                       [[10, 20, 30], [1, 0, 0]]], dtype=np.float32)
    prefix = np.array([[10, 7, 30], [3, 20, 30]], dtype=np.float32)
    np.testing.assert_array_equal(usable_reads(future, prefix), [17, 3])
    for bad in (prefix + 1, prefix[:, :2], -prefix):
        with pytest.raises(ValueError): usable_reads(future, bad)


def test_original_order_parser_checks_reads_writes_and_stably_orders_time(tmp_path):
    from ml.ordered_trace_labels import read_prefix_grid
    path = tmp_path / "requests"
    path.write_text("0,key,3,8,1,get,0\n0,key,3,8,1,get,0\n0,key,3,8,1,set,0\n"
                    "1,key,3,8,1,get,0\n30,key,3,8,1,get,0\n31,key,3,0,1,delete,0\n")
    counts, prefix, meta = read_prefix_grid(path, 1, 2, 30)
    np.testing.assert_array_equal(counts, [[[3, 1], [1, 1]]])
    np.testing.assert_array_equal(prefix, [[2, 1]])
    assert meta["accepted_rows"] == 6
    path.write_text("1,key,3,8,1,get,0\n3,key,3,8,1,set,0\n2,key,3,8,1,get,0\n")
    counts, prefix, meta = read_prefix_grid(path, 1, 2, 30)
    np.testing.assert_array_equal(prefix, [[2, 0]])
    assert meta["out_of_order_timestamp_pairs"] == 1
    with pytest.raises(ValueError, match="outside aggregate"):
        read_prefix_grid(path, 1, 1, 1)


def test_resident_runtime_preserves_matched_optimizer_updates():
    torch = pytest.importorskip("torch")
    import copy
    from ml.replica_survival import make_network
    from ml.training_runtime import epoch_order, train_epoch
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = make_network("mlp", 3)
    other = copy.deepcopy(model)
    x, y = torch.rand(31, 3, 5), torch.rand(31)
    optimizers = [torch.optim.AdamW(m.parameters(), lr=.003) for m in (model, other)]
    order = epoch_order(31, 42, 0)
    a = train_epoch(model, optimizers[0], x, y, order, 8, "ratio-mse", "streamed")
    b = train_epoch(other, optimizers[1], x, y, order, 8, "ratio-mse", "resident")
    assert a == pytest.approx(b, rel=1e-6)
    for left, right in zip(model.parameters(), other.parameters()):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert not torch.equal(order, epoch_order(31, 42, 1))


def test_device_selection_uses_gpu_only_for_suitable_small_models():
    from ml.training_runtime import select_device
    assert select_device("auto", "lstm", True) == "cuda"
    assert select_device("auto", "mlp", True) == "cpu"
    assert select_device("auto", "gru", False) == "cpu"
    assert select_device("cpu", "lstm", True) == "cpu"
    with pytest.raises(ValueError, match="unavailable"):
        select_device("cuda", "lstm", False)


def test_rehashed_grid_must_preserve_every_coarse_bucket_window_and_operation():
    from ml.ordered_trace_labels import verify_rehashed_counts
    fine = np.arange(24).reshape(4, 2, 3)
    coarse = fine.reshape(2, 2, 2, 3).sum(axis=0)
    verify_rehashed_counts(fine, coarse)
    with pytest.raises(ValueError, match="do not match"):
        verify_rehashed_counts(fine, coarse + 1)
    with pytest.raises(ValueError, match="multiple"):
        verify_rehashed_counts(fine[:3], coarse)
