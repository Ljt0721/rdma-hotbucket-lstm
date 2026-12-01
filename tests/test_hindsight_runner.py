import importlib
from pathlib import Path

import pytest


def test_hindsight_audit_checks_candidates_targets_and_positive_argmax(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    runner = importlib.import_module("run_hindsight_study")
    trace = tmp_path / "trace.csv"
    runner.write_csv(trace, [dict(window_id=w, bucket_id=b, get_count=100 if b == 0 else 0,
        bucket_count=2, node_count=2, severe_get_threshold=50) for w in range(3) for b in range(2)])
    names = runner.POLICIES[-2:]
    first = dict(window=2, bucket=0, target=1, no_copy_ms=10, copy_ms=11, copy_cost_ms=1, net_ms=-1)
    second = dict(window=2, bucket=1, target=0, no_copy_ms=10, copy_ms=8, copy_cost_ms=1, net_ms=2)
    runner.write_csv(tmp_path / (names[0] + "-candidates.csv"), [first])
    runner.write_csv(tmp_path / (names[1] + "-candidates.csv"), [first, second])
    runner.write_csv(tmp_path / (names[0] + ".csv"), [dict(window=2, copy_applied=0, bucket=-1,
        target=-1, lookahead_windows=1, local_net_ms=0)])
    runner.write_csv(tmp_path / (names[1] + ".csv"), [dict(window=2, copy_applied=1, bucket=1,
        target=0, lookahead_windows=1, local_net_ms=2)])
    assert runner.audit_hindsight(tmp_path, trace, 2, 3, 4, 3)["candidate_counterfactuals"] == 3
    second["target"] = 1
    runner.write_csv(tmp_path / (names[1] + "-candidates.csv"), [first, second])
    with pytest.raises(ValueError, match="invalid hindsight target"):
        runner.audit_hindsight(tmp_path, trace, 2, 3, 4, 3)
    runner.write_csv(tmp_path / (names[1] + "-candidates.csv"), [first])
    with pytest.raises(ValueError, match="candidate set differs"):
        runner.audit_hindsight(tmp_path, trace, 2, 3, 4, 3)
