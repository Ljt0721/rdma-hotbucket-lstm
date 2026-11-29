import importlib
from pathlib import Path
import sys

import pytest


@pytest.fixture
def analysis(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    return importlib.import_module("analyze_shared_model_kv")


def test_expired_reads_go_home_and_live_reads_keep_their_split(analysis):
    assert analysis.reproject_read_loads([50, 6], [[25, 25], [3, 3]], [False, True], 2) == [53, 3]


@pytest.mark.parametrize(
    "offered,routed,live,nodes,error",
    [
        ([0], [[]], [False], 0, "dimensions"),
        ([0, 0], [[0, 0]], [False, False], 2, "dimensions"),
        ([0], [[0, 0]], [], 2, "dimensions"),
        ([0], [[0]], [False], 2, "row dimensions"),
        ([-1], [[0, 0]], [False], 2, "offered GET count"),
        ([float("inf")], [[0, 0]], [True], 2, "offered GET count"),
        ([50], [[51, -1]], [False], 2, "routed GET count"),
        ([50], [[50, float("nan")]], [True], 2, "routed GET count"),
        ([49], [[25, 25]], [False], 2, "do not match"),
        ([sys.float_info.max] * 2, [[sys.float_info.max]] * 2, [True, True], 1, "overflow"),
    ],
)
def test_projection_rejects_malformed_counts(analysis, offered, routed, live, nodes, error):
    with pytest.raises(ValueError, match=error):
        analysis.reproject_read_loads(offered, routed, live, nodes)


@pytest.mark.parametrize("route_aware", [None, False, True])
def test_audit_projects_using_routes_live_after_the_window_boundary(analysis, tmp_path, route_aware):
    plan = dict(nodes=2, buckets=2, threshold=20, read_cost_ms=1, write_cost_ms=1, copy_cost_ms=5, horizon=3, ttl=3)
    if route_aware is not None:
        plan["route_aware_load"] = route_aware

    def marker(window):
        return dict(operation="WINDOW", window=window, key=0, node=0, replica=0)

    def reads(window, bucket, node, count):
        return [dict(operation="GET", window=window, key=bucket, node=node, replica=int(bucket != node))] * count

    operations = [
        marker(0), *reads(0, 0, 0, 50),
        marker(1), *reads(1, 1, 1, 50),
        marker(2), marker(3),
        *reads(3, 0, 0, 25), *reads(3, 0, 1, 25),
        *reads(3, 1, 1, 3), *reads(3, 1, 0, 3),
        marker(4),
    ]
    forecasts = [
        dict(window=window, bucket=bucket, predicted_gets=prediction, confidence=1, prediction_ms=.5)
        for window, bucket, prediction in [(1, 0, 50), (2, 1, 50), (4, 0, 26)]
    ]
    decisions, events = [], []
    for forecast in forecasts:
        window, bucket = forecast["window"], forecast["bucket"]
        apply = window != 4 or route_aware is True
        target = 1 - bucket
        benefit = 39 if window == 4 else 75
        decisions.append(dict(
            window=window, applied=int(apply), bucket=bucket if apply else 0, target=target if apply else 0,
            predicted_gets=forecast["predicted_gets"] if apply else 0, confidence=int(apply),
            estimated_benefit_ms=benefit if apply else 0, estimated_copy_ms=5 if apply else 0,
            estimated_net_ms=benefit - 5 if apply else 0, prediction_ms=.5,
        ))
        if apply:
            events.append(dict(window=window, bucket=bucket, target=target))
    for name, rows in (("operations", operations), ("decisions", decisions), ("events", events)):
        analysis.write_csv(tmp_path / f"{name}.csv", rows)

    result = analysis.audit_decisions(tmp_path, forecasts, plan)
    assert result["windows_recomputed"] == 3
    assert result["copies_recomputed"] == (3 if route_aware else 2)
    assert result["reads_served_by_copy"]["1:0:1"] == 25
    assert result["reads_served_by_copy"]["2:1:0"] == 3
