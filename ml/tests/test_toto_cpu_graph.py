import numpy as np
import pytest
import torch

from ml.optimize_toto_cpu import GraphPredictor, forward_only_scaled_grad


def test_forward_only_scaling_refuses_training_and_preserves_forward():
    value = torch.tensor([2., 5.])
    with torch.enable_grad(), pytest.raises(RuntimeError, match="never be used for training"):
        forward_only_scaled_grad(value, 3., .1)
    with torch.inference_mode():
        torch.testing.assert_close(forward_only_scaled_grad(value, 3., .1), value * 3.)


def test_graph_microbatch_padding_does_not_change_or_add_cases():
    seen = []

    def forecast(value):
        seen.append(tuple(value.shape))
        return value[..., -3:]

    predictor = GraphPredictor({1: forecast, 16: forecast})
    data = np.arange(5 * 2 * 32, dtype=np.float32).reshape(5, 2, 32)
    np.testing.assert_array_equal(predictor.predict(data), data[..., -3:])
    np.testing.assert_array_equal(predictor.predict(data[:1]), data[:1, ..., -3:])
    assert seen == [(16, 2, 32), (1, 2, 32)]
    with pytest.raises(ValueError, match="nonempty"):
        predictor.predict(data[:0])
    with pytest.raises(ValueError, match="at most sixteen"):
        predictor.predict(np.zeros((17, 2, 32), dtype=np.float32))
