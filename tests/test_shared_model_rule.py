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


def test_servers_and_client_receive_the_same_bucket_count(monkeypatch):
    from types import SimpleNamespace
    _, runner = modules(monkeypatch)
    args = SimpleNamespace()
    runner.configure_cluster(args, dict(nodes=5, buckets=320))
    assert args.nodes == 5 and args.buckets == 320
    with pytest.raises(ValueError, match="dimensions"):
        runner.configure_cluster(args, dict(nodes=0, buckets=16))
    with pytest.raises(ValueError, match="horizon/TTL"):
        runner.configure_cluster(args, dict(nodes=5, buckets=320, horizon=4, ttl=4))


def test_graceful_close_must_follow_last_business_sequence(tmp_path, monkeypatch):
    _, runner = modules(monkeypatch)
    runner.write_csv(tmp_path / "rpc.csv", [dict(node=0, sequence=1)])
    log = tmp_path / "server-node-0.log"
    log.write_text("kv_session_close node=0 sequence=2\n")
    assert runner.audit_graceful_close(tmp_path, 1) == 1
    log.write_text("kv_session_close node=0 sequence=1\n")
    with pytest.raises(ValueError, match="inconsistent graceful"):
        runner.audit_graceful_close(tmp_path, 1)


def test_payback_gate_keeps_observed_severity_but_not_a_second_forecast_gate(monkeypatch):
    analysis, _ = modules(monkeypatch)
    plan = dict(nodes=2, buckets=2, threshold=20, read_cost_ms=1, write_cost_ms=1, copy_cost_ms=5, horizon=3)
    forecasts = [dict(bucket=0, predicted_gets=19, confidence=1)]
    assert analysis.shared_choice(plan, forecasts, [40, 0], [0, 0], [40, 0], [0, 0], {}) is None
    plan["forecast_min_gets"] = 0
    assert analysis.shared_choice(plan, forecasts, [40, 0], [0, 0], [40, 0], [0, 0], {})["net"] > 0
    assert analysis.shared_choice(plan, forecasts, [10, 0], [0, 0], [10, 0], [0, 0], {}) is None


def test_ablation_preserves_parent_forecast_bytes(tmp_path, monkeypatch):
    import json
    modules(monkeypatch)
    ablation = importlib.import_module("make_payback_ablation")
    parent = tmp_path / "parent"
    (parent / "inputs").mkdir(parents=True)
    folder = parent / "forecasts/recent-window"
    folder.mkdir(parents=True)
    plan = parent / "inputs/plan.json"
    plan.write_text(json.dumps(dict(models=["recent-window"], threshold=20)))
    forecast = folder / "forecasts.csv"
    forecast.write_bytes(b"window,bucket,predicted_gets,confidence,prediction_ms\r\n6,0,30,1,.1\r\n")
    original = forecast.read_bytes()
    metadata = dict(plan_sha256=ablation.sha256(plan), forecasts_sha256=ablation.sha256(forecast))
    (folder / "metadata.json").write_text(json.dumps(metadata))
    output = tmp_path / "ablation"
    monkeypatch.setattr("sys.argv", ["make_payback_ablation", "--parent", str(parent), "--output-dir", str(output)])
    ablation.main()
    assert forecast.read_bytes() == original == (output / "forecasts/recent-window/forecasts.csv").read_bytes()
    assert "forecast_min_gets" not in json.loads(plan.read_text())
    assert json.loads((output / "inputs/plan.json").read_text())["forecast_min_gets"] == 0


def test_physical_load_audit_scales_forecasts_before_the_copy_rule(tmp_path, monkeypatch):
    analysis, runner = modules(monkeypatch)
    plan = dict(nodes=2, buckets=2, threshold=20, forecast_min_gets=0, read_cost_ms=1,
        write_cost_ms=1, copy_cost_ms=5, horizon=3, ttl=3, physical_load=True, route_aware_load=True)
    rows = [dict(operation="WINDOW", window=0, key=0, node=0, replica=0, backend_get=0)]
    rows += [dict(operation="GET", window=0, key=2 * (i % 40), node=0, replica=0, backend_get=int(i < 40))
             for i in range(80)]
    rows.append(dict(operation="WINDOW", window=1, key=0, node=0, replica=0, backend_get=0))
    runner.write_csv(tmp_path / "operations.csv", rows)
    decision = dict(window=1, applied=1, bucket=0, target=1, predicted_gets=40, confidence=1,
                    estimated_benefit_ms=60, estimated_copy_ms=5, estimated_net_ms=55, prediction_ms=.1)
    runner.write_csv(tmp_path / "decisions.csv", [decision])
    runner.write_csv(tmp_path / "events.csv", [dict(window=1, bucket=0, target=1)])
    forecast = [dict(window=1, bucket=0, predicted_gets=80, confidence=1, prediction_ms=.1)]
    result = analysis.audit_decisions(tmp_path, forecast, plan)
    assert result["copies_recomputed"] == 1 and result["unserved_copies"] == 1
    decision["predicted_gets"] = 80
    runner.write_csv(tmp_path / "decisions.csv", [decision])
    with pytest.raises(ValueError, match="arithmetic differs"):
        analysis.audit_decisions(tmp_path, forecast, plan)
