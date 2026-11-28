import importlib
from pathlib import Path

import numpy as np
import pytest


def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    return importlib.import_module("analyze_shared_model_kv"), importlib.import_module("run_shared_model_kv")


def test_reference_rule_matches_fixed_cpp_case_and_rejects_cost(monkeypatch):
    analysis, _ = modules(monkeypatch)
    plan = dict(nodes=2, buckets=2, threshold=20, read_cost_ms=1, write_cost_ms=1, copy_cost_ms=5, horizon=3)
    forecasts = [dict(bucket=0, predicted_gets=40, confidence=1)]
    result = analysis.shared_choice(plan, forecasts, [40, 0], [0, 0], [40, 0], [0, 0], {})
    assert result["target"] == 1 and result["net"] == 55
    assert analysis.shared_choice(plan, forecasts, [40, 0], [1, 0], [40, 0], [0, 0], {}) is None
    assert analysis.shared_choice(plan, forecasts, [40, 0], [0, 0], [40, 100], [0, 0], {}) is None
    plan["copy_cost_ms"] = 1000
    assert analysis.shared_choice(plan, forecasts, [40, 0], [0, 0], [40, 0], [0, 0], {}) is None


def test_candidate_and_timing_audit_rejects_extra_targets(tmp_path, monkeypatch):
    _, runner = modules(monkeypatch)
    counts = np.zeros((4, 2, 2))
    counts[1, 0, 0] = 40
    plan = dict(decision_windows=[2], threshold=20, buckets=2, candidate_top_k=2)
    path = tmp_path / "forecast.csv"
    runner.write_csv(path, [dict(window=2, bucket=0, predicted_gets=40, confidence=1, prediction_ms=.5)])
    assert runner.validate_forecasts(path, counts, plan) == .5
    runner.write_csv(path, [dict(window=2, bucket=1, predicted_gets=40, confidence=1, prediction_ms=.5)])
    with pytest.raises(ValueError, match="different candidate"):
        runner.validate_forecasts(path, counts, plan)


def test_graceful_close_must_follow_last_business_sequence(tmp_path, monkeypatch):
    _, runner = modules(monkeypatch)
    runner.write_csv(tmp_path / "rpc.csv", [dict(node=0, sequence=1)])
    log = tmp_path / "server-node-0.log"
    log.write_text("kv_session_close node=0 sequence=2\n")
    assert runner.audit_graceful_close(tmp_path, 1) == 1
    log.write_text("kv_session_close node=0 sequence=1\n")
    with pytest.raises(ValueError, match="inconsistent graceful"):
        runner.audit_graceful_close(tmp_path, 1)
