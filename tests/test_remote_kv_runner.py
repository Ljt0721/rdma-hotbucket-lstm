import csv
import importlib.util
from pathlib import Path

import pytest


def module(monkeypatch):
    scripts = Path(__file__).parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("remote_kv_runner", scripts / "run_remote_kv.py")
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_workload_is_deterministic_and_includes_all_crud(tmp_path, monkeypatch):
    m = module(monkeypatch)
    a, b, c = [tmp_path / name for name in ("a.csv", "b.csv", "c.csv")]
    m.make_workload(a, 42)
    m.make_workload(b, 42)
    m.make_workload(c, 43)
    assert a.read_bytes() == b.read_bytes()
    assert a.read_bytes() != c.read_bytes()
    rows = m.read_csv(a)
    assert [int(r["index"]) for r in rows] == list(range(len(rows)))
    assert {r["operation"] for r in rows} == {"CREATE", "GET", "UPDATE", "DELETE", "WINDOW"}
    assert sum(r["operation"] == "WINDOW" for r in rows) == 8
    assert m.checksum(b"hello") == 0x4f9f2cab


def test_audit_checks_remote_values_receiver_and_no_action(tmp_path, monkeypatch):
    m = module(monkeypatch)
    directory = tmp_path / "runs/repeat-00-no-action"
    directory.mkdir(parents=True)
    (tmp_path / "inputs").mkdir()
    workload = [{"index": "0", "window": "0", "operation": "CREATE", "key": "16", "value_hex": "6162"},
                {"index": "1", "window": "0", "operation": "GET", "key": "16", "value_hex": ""}]
    m.write_csv(tmp_path / "inputs/workload.csv", workload)
    operations = [dict(index=r["index"], window="0", operation=r["operation"], key="16", status="0",
                       value_checksum="0" if i == 0 else str(m.checksum(b"ab"))) for i, r in enumerate(workload)]
    calls = [dict(node="0", sequence=str(i + 1), operation=op, key="16", bucket="0", status="0",
                  request_bytes="82", response_bytes="82") for i, op in enumerate(("CREATE", "GET_PRIMARY"))]
    m.write_csv(directory / "operations.csv", operations)
    m.write_csv(directory / "rpc.csv", calls)
    (directory / "server-node-0.log").write_text("\n".join(
        f"kv_committed node=0 sequence={i + 1} op={code} key=16 bucket=0 status=0 request_bytes=82 response_bytes=82"
        for i, code in enumerate((1, 2))))
    assert m.audit_run(directory, workload, "no-action")["verified_gets"] == 1
    operations[1]["value_checksum"] = "0"
    m.write_csv(directory / "operations.csv", operations)
    with pytest.raises(ValueError, match="oracle"):
        m.audit_run(directory, workload, "no-action")


def test_read_heavy_workload_preserves_writes_and_has_long_read_batches(tmp_path, monkeypatch):
    m = module(monkeypatch)
    first, second = tmp_path / "first.csv", tmp_path / "second.csv"
    m.make_workload(first, 42, "read-heavy")
    m.make_workload(second, 42, "read-heavy")
    assert first.read_bytes() == second.read_bytes()
    rows = m.read_csv(first)
    assert sum(r["operation"] != "WINDOW" for r in rows) == 2216
    assert sum(r["operation"] == "UPDATE" for r in rows) == 16
    assert sum(r["operation"] == "DELETE" for r in rows) == 8
    assert sum(r["operation"] == "CREATE" for r in rows) == 136
    active, misses, consecutive, longest = {}, 0, 0, 0
    for row in rows:
        op, key = row["operation"], row["key"]
        if op == "CREATE":
            assert key not in active
            active[key] = row["value_hex"]
        elif op == "UPDATE":
            assert key in active
            active[key] = row["value_hex"]
        elif op == "DELETE":
            del active[key]
        if op == "GET":
            misses += key not in active
            consecutive += 1
            longest = max(longest, consecutive)
        else:
            consecutive = 0
    assert misses == 8 and longest == 256
    with pytest.raises(ValueError, match="unknown workload"):
        m.make_workload(first, 42, "invalid")


def test_overlap_audit_checks_per_node_session_safety(monkeypatch):
    m = module(monkeypatch)
    calls = [{"node": 0, "operation": "GET_PRIMARY", "start_ms": 1, "finish_ms": 4},
             {"node": 1, "operation": "GET_REPLICA", "start_ms": 2, "finish_ms": 3},
             {"node": 0, "operation": "UPDATE", "start_ms": 4, "finish_ms": 5}]
    assert m.peak_get_overlap(calls) == 2
    calls[1]["node"] = 0
    with pytest.raises(ValueError, match="one outstanding"):
        m.peak_get_overlap(calls)


def test_wait_mode_is_explicit_and_old_runner_stays_unchanged(monkeypatch):
    from types import SimpleNamespace
    m = module(monkeypatch)
    command = ["binary", "server"]
    assert m.transport_command(SimpleNamespace(), command) == command
    assert m.transport_command(SimpleNamespace(cq_wait="event"), command) == ["env", "HOTBUCKET_CQ_WAIT=event", *command]
    with pytest.raises(ValueError, match="wait mode"):
        m.transport_command(SimpleNamespace(cq_wait="invalid"), command)


def test_shared_get_audit_checks_physical_rpc_and_write_barriers(monkeypatch):
    m = module(monkeypatch)
    def get(index, batch, source, direct, version="1"):
        return dict(index=str(index), window="0", operation="GET", key="4", node="0", replica="0",
                    status="0", version=version, value_checksum="123", backend_get=str(direct),
                    read_batch=str(batch), shared_from_index=str(source))
    rows = [get(0, 0, 0, 1), get(1, 0, 0, 0), get(2, 2, 2, 1)]
    calls = [dict(node="0", operation="GET_PRIMARY", key="4", status="0")] * 2
    assert m.audit_read_sharing(rows, calls) == dict(logical_gets=3, backend_gets=2, coalesced_gets=1)
    with pytest.raises(ValueError, match="actual backend"):
        m.audit_read_sharing(rows, calls[:1])
    rows[1]["version"] = "2"
    with pytest.raises(ValueError, match="differs from its source"):
        m.audit_read_sharing(rows, calls)
    rows[1]["version"] = "1"
    rows.insert(1, dict(index="1", operation="UPDATE", backend_get="0"))
    with pytest.raises(ValueError, match="start at its first GET"):
        m.audit_read_sharing(rows, calls)
    assert m.audit_read_sharing([dict(operation="GET")], []) == {}
