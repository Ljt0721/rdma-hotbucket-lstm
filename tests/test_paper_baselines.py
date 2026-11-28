import csv
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "paper_baselines", Path(__file__).parents[1] / "scripts/run_paper_baselines.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_demand_signature_is_order_independent_and_detects_operation_changes():
    rows = [{"window_id": "0", "bucket_id": "0", "get_count": "5", "put_count": "2"},
            {"window_id": "0", "bucket_id": "1", "get_count": "2", "put_count": "1"}]
    assert module.demand_signature(rows) == module.demand_signature(rows[::-1])
    assert module.demand_signature(rows)[1:] == (7, 3)
    changed = [dict(r) for r in rows]
    changed[0]["get_count"] = "6"
    assert module.demand_signature(rows) != module.demand_signature(changed)
    with pytest.raises(ValueError, match="duplicate"):
        module.demand_signature(rows + rows)


def test_no_action_and_physical_copy_checks(tmp_path):
    row = {"policy": "no-action", "window_id": "0", "bucket_id": "0", "get_count": "5",
           "put_count": "2", "window_completion_ms": "10", "cluster_max_load_ratio": "1.2",
           "copy_applied": "0", "copy_cost_ms": "0", "copied_bytes": "0", "rdma_copy": "0",
           "rdma_write_ms": "0", "rdma_end_to_end_ms": "0", "replica_count": "0"}
    source = tmp_path / "run.csv"
    def write():
        module.write_csv(source, [row])
    write()
    expected = module.demand_signature([row])
    metrics, _ = module.read_run(source, expected, "no-action", "soft-roce")
    assert metrics["completion_ms"] == 10
    assert metrics["overloaded_windows"] == 1
    row["replica_count"] = "1"
    write()
    with pytest.raises(ValueError, match="control"):
        module.read_run(source, expected, "no-action", "soft-roce")
    row.update(policy="reactive", replica_count="1", copy_applied="1")
    write()
    with pytest.raises(ValueError, match="RDMA"):
        module.read_run(source, expected, "reactive", "soft-roce")


def test_window_measurements_are_counted_once_and_must_agree(tmp_path):
    row = {"policy": "reactive", "window_id": "0", "bucket_id": "0", "get_count": "5",
           "put_count": "2", "window_completion_ms": "10", "cluster_max_load_ratio": "1.2",
           "copy_applied": "1", "copy_cost_ms": "3", "copied_bytes": "100", "rdma_copy": "1",
           "rdma_write_ms": "1", "rdma_end_to_end_ms": "3", "replica_count": "1"}
    other = dict(row, bucket_id="1", copy_applied="0", copy_cost_ms="0", copied_bytes="0",
                 rdma_copy="0", rdma_write_ms="0", rdma_end_to_end_ms="0")
    source = tmp_path / "run.csv"
    module.write_csv(source, [row, other])
    expected = module.demand_signature([row, other])
    metrics, _ = module.read_run(source, expected, "reactive", "soft-roce")
    assert metrics["completion_ms"] == 10
    assert metrics["copy_cost_ms"] == 3
    assert metrics["rdma_copies"] == 1
    other["window_completion_ms"] = "11"
    module.write_csv(source, [row, other])
    with pytest.raises(ValueError, match="inconsistent"):
        module.read_run(source, expected, "reactive", "soft-roce")
