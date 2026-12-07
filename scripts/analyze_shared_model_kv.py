"""Audit shared-controller decisions independently and plot the measured replay."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics

from run_paper_baselines import sha256, write_csv
from run_remote_kv import read_csv, audit_run
from run_shared_model_kv import validate_forecasts, audit_graceful_close


def reproject_read_loads(offered_gets, bucket_node_reads, replicated, nodes):
    if nodes <= 0 or len(bucket_node_reads) != len(offered_gets) or len(replicated) != len(offered_gets):
        raise ValueError("invalid read projection dimensions")
    projected = [0.] * nodes
    for bucket, (offered, reads, live) in enumerate(zip(offered_gets, bucket_node_reads, replicated)):
        if len(reads) != nodes:
            raise ValueError("invalid read projection row dimensions")
        if not math.isfinite(offered) or offered < 0:
            raise ValueError("invalid offered GET count")
        total = 0.
        for count in reads:
            if not math.isfinite(count) or count < 0:
                raise ValueError("invalid routed GET count")
            total += count
        if total != offered:
            raise ValueError("routed GET counts do not match offered GETs")
        if live:
            for node, count in enumerate(reads):
                projected[node] += count
        else:
            projected[bucket % nodes] += offered
    if not all(map(math.isfinite, projected)):
        raise ValueError("projected GET count overflow")
    return projected


def shared_choice(plan, forecasts, gets, puts, reads, writes, live, threshold_only=False):
    costs = [reads[n] * plan["read_cost_ms"] + writes[n] * plan["write_cost_ms"] for n in range(plan["nodes"])]
    best = None
    best_net = 0.0
    for row in forecasts:
        bucket, prediction, confidence = int(row["bucket"]), float(row["predicted_gets"]), float(row["confidence"])
        if bucket in live or gets[bucket] < plan["threshold"] or puts[bucket] or prediction < plan.get("forecast_min_gets", plan["threshold"]) or confidence < .5:
            continue
        home = bucket % plan["nodes"]
        before = costs.copy()
        before[home] = max(0., before[home] - gets[bucket] * plan["read_cost_ms"]) + prediction * plan["read_cost_ms"]
        original = max(before)
        for target in range(plan["nodes"]):
            if target == home: continue
            after = before.copy()
            moved = prediction * plan["read_cost_ms"] * .5
            after[home] -= moved; after[target] += moved
            benefit = confidence * plan["horizon"] * (original - max(after))
            net = benefit - plan["copy_cost_ms"]
            if (threshold_only and best is None) or net > best_net:
                best_net = net
                best = dict(bucket=bucket, target=target, benefit=benefit, net=net,
                            predicted_gets=prediction, confidence=confidence)
        if threshold_only and best is not None:
            break
    return best


def audit_decisions(directory, forecast_rows, plan, threshold_only=False):
    forecasts = defaultdict(list)
    for row in forecast_rows: forecasts[int(row["window"])].append(row)
    if threshold_only:
        for window in plan["decision_windows"]:
            forecasts[window]  # The threshold controller also logs windows with zero candidates.
    records = read_csv(directory / "decisions.csv")
    if len({int(r["window"]) for r in records}) != len(records): raise ValueError("duplicate window decision")
    recorded = {int(row["window"]): row for row in records}
    if set(recorded) != set(forecasts): raise ValueError("missing or extra controller decision")
    events = read_csv(directory / "events.csv")
    if len({int(r["window"]) for r in events}) != len(events): raise ValueError("multiple copies in one window")
    applied = {int(row["window"]): row for row in events}
    live, replica_reads = {}, {}
    gets, puts = [0.] * plan["buckets"], [0.] * plan["buckets"]
    logical_gets = [0.] * plan["buckets"]
    reads, writes = [0.] * plan["nodes"], [0.] * plan["nodes"]
    route_aware = plan.get("route_aware_load", False)
    bucket_node_reads = [[0.] * plan["nodes"] for _ in gets] if route_aware else None
    started, checked, copied = False, 0, 0
    for row in read_csv(directory / "operations.csv"):
        op, window, key = row["operation"], int(row["window"]), int(row["key"])
        if op == "WINDOW":
            live = {b: route for b, route in live.items() if route[1] > window}
            if window in forecasts:
                decision_reads = reads
                if bucket_node_reads is not None:
                    replicated = [bucket in live for bucket in range(plan["buckets"])]
                    decision_reads = reproject_read_loads(gets, bucket_node_reads, replicated, plan["nodes"])
                if threshold_only:
                    candidates = sorted((b for b, count in enumerate(logical_gets) if count >= plan["threshold"]),
                                        key=lambda b: (-logical_gets[b], b))[:plan["candidate_top_k"]]
                    adjusted = [dict(bucket=b, predicted_gets=logical_gets[b], confidence=1.) for b in candidates]
                else:
                    adjusted = forecasts[window]
                if plan.get("physical_load"):
                    adjusted = [dict(r, predicted_gets=float(r["predicted_gets"]) *
                        (gets[int(r["bucket"])] / logical_gets[int(r["bucket"])] if logical_gets[int(r["bucket"])] else 0))
                        for r in adjusted]
                chosen = shared_choice(plan, adjusted, gets, puts, decision_reads, writes, live, threshold_only)
                actual = recorded[window]
                if int(actual["applied"]) != int(chosen is not None): raise ValueError("shared-rule apply gate differs")
                if chosen:
                    for field in ("bucket", "target"):
                        if int(actual[field]) != chosen[field] or int(applied[window][field]) != chosen[field]:
                            raise ValueError("shared placement differs from independent calculation")
                    for field, expected in (("estimated_benefit_ms", chosen["benefit"]), ("estimated_net_ms", chosen["net"]),
                                            ("estimated_copy_ms", plan["copy_cost_ms"]),
                                            ("predicted_gets", chosen["predicted_gets"]), ("confidence", chosen["confidence"])):
                        if not math.isclose(float(actual[field]), expected, rel_tol=1e-7, abs_tol=.00001): raise ValueError("shared cost arithmetic differs")
                    live[chosen["bucket"]] = chosen["target"], window + plan["ttl"]
                    replica_reads[window, chosen["bucket"], chosen["target"]] = 0
                    copied += 1
                elif window in applied:
                    raise ValueError("copy without positive shared-controller decision")
                if not math.isclose(float(actual["prediction_ms"]), (0.0 if threshold_only else float(forecasts[window][0]["prediction_ms"])), abs_tol=.00001):
                    raise ValueError("wrong predictor timing attached to decision")
                checked += 1
            elif window in applied: raise ValueError("copy without a forecast")
            gets, puts = [0.] * plan["buckets"], [0.] * plan["buckets"]
            logical_gets = [0.] * plan["buckets"]
            reads, writes = [0.] * plan["nodes"], [0.] * plan["nodes"]
            if route_aware:
                bucket_node_reads = [[0.] * plan["nodes"] for _ in gets]
            started = True
        elif started:
            bucket, node = key % plan["buckets"], int(row["node"])
            if op == "GET":
                if int(row["replica"]):
                    if bucket not in live or node != live[bucket][0]: raise ValueError("GET used an unpublished replica route")
                    born = live[bucket][1] - plan["ttl"]
                    replica_reads[born, bucket, node] += 1
                elif node != bucket % plan["nodes"]: raise ValueError("primary GET used wrong home")
                logical_gets[bucket] += 1
                weight = int(row["backend_get"]) if plan.get("physical_load") else 1
                gets[bucket] += weight; reads[node] += weight
                if bucket_node_reads is not None:
                    bucket_node_reads[bucket][node] += weight
            else:
                live.pop(bucket, None)
                puts[bucket] += 1; writes[node] += 1
    if copied != len(events): raise ValueError("unexplained replica event")
    return {"windows_recomputed": checked, "copies_recomputed": copied,
            "unserved_copies": sum(n == 0 for n in replica_reads.values()),
            "reads_served_by_copy": {f"{w}:{b}:{n}": count for (w, b, n), count in replica_reads.items()}}


def rpc_envelopes(directory, plan):
    calls = read_csv(directory / "rpc.csv")
    markers = [r for r in calls if r["operation"] == "WINDOW"]
    if len(markers) != plan["windows"] * plan["nodes"]:
        raise ValueError("window-control RPC grid differs")
    if [int(r["node"]) for r in markers] != list(range(plan["nodes"])) * plan["windows"]:
        raise ValueError("window control order differs")
    boundary = float(markers[plan["history"] * plan["nodes"]]["start_ms"])
    first = min(float(r["start_ms"]) for r in calls)
    last = max(float(r["finish_ms"]) for r in calls)
    return {"common_no_copy_prefix_rpc_envelope_ms": boundary - first,
            "post_prefix_rpc_envelope_ms": last - boundary}


def rpc_work_signature(directory):
    fields = ("node", "sequence", "operation", "key", "bucket", "status", "request_bytes", "response_bytes")
    calls = sorted(read_csv(directory / "rpc.csv"), key=lambda r: (int(r["node"]), int(r["sequence"])))
    signature = [[row[k] for k in fields] for row in calls]
    return hashlib.sha256(json.dumps(signature, separators=(",", ":")).encode()).hexdigest()


def main():
    import numpy as np
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.input_dir.resolve()
    settings = json.loads((root / "settings.json").read_text())
    if settings["status"] != "complete": raise ValueError("unfinished experiment")
    plan = settings["plan"]
    inputs = root / "inputs"
    if json.loads((inputs / "plan.json").read_text()) != plan:
        raise ValueError("execution settings differ from the frozen plan")
    if sha256(inputs / "workload.csv") != plan["workload_sha256"] or sha256(inputs / "offered_counts.npz") != plan["counts_sha256"]:
        raise ValueError("input hashes changed")
    counts = np.load(inputs / "offered_counts.npz", allow_pickle=False)["counts"]
    workload = read_csv(inputs / "workload.csv")
    rows = read_csv(root / "summary.csv")
    if [row for row in rows if row["model"] == "no-action"] != read_csv(root / "no_action_summary.csv"):
        raise ValueError("missing no-action controls")
    start = settings.get("repetition_offset", 0)
    expected = {(m, r) for m in ["no-action"] + settings["models"] for r in range(start, start + settings["repeat"])}
    observed = Counter((r["model"], int(r["repetition"])) for r in rows)
    if set(observed) != expected or any(n != 1 for n in observed.values()): raise ValueError("incomplete model/repeat grid")
    rpcs, decision_count, equivalent = 0, 0, defaultdict(list)
    for row in rows:
        model, repeat = row["model"], int(row["repetition"])
        directory = root / "runs" / f"repeat-{repeat:02d}-{model}"
        for name in ("rpc", "operations", "decisions", "events"):
            if sha256(directory / (name + ".csv")) != row[name + "_sha256"]: raise ValueError("saved output changed")
        audit = audit_run(directory, workload, "no-action" if model == "no-action" else "shared-forecast")
        audit_graceful_close(directory, plan["nodes"])
        if int(row["verified_gets"]) != audit["verified_gets"] or int(row["rpc_calls"]) != audit["receiver_matched_rpcs"]:
            raise ValueError("summary counts disagree with raw logs")
        prediction_path = inputs / "predictions" / model / "forecasts.csv"
        forecast_rows = [] if model == "no-action" else read_csv(prediction_path)
        if model != "no-action":
            metadata = json.loads((prediction_path.parent / "metadata.json").read_text())
            if metadata["forecasts_sha256"] != sha256(prediction_path) or metadata["plan_sha256"] != sha256(inputs / "plan.json"):
                raise ValueError("frozen model output or plan changed")
        charge = 0 if model == "no-action" else validate_forecasts(prediction_path, counts, plan)
        if not math.isclose(charge, float(row["offline_prediction_charge_ms"]), abs_tol=.001): raise ValueError("changed forecast charge")
        if not math.isclose(float(row["actual_rdma_batch_ms"]) + charge, float(row["accounted_stage_total_ms"]), abs_tol=.001):
            raise ValueError("incorrect stage accounting")
        result = audit_decisions(directory, forecast_rows, plan)
        row["unserved_copies"] = result["unserved_copies"]
        (directory / "shared_rule_audit.json").write_text(json.dumps(result, indent=2))
        row.update(rpc_envelopes(directory, plan))
        row["rpc_work_sha256"] = rpc_work_signature(directory)
        equivalent[row["rpc_work_sha256"]].append({"model": model, "repetition": repeat,
            "actual_rdma_batch_ms": float(row["actual_rdma_batch_ms"])})
        decision_count += result["windows_recomputed"]
        rpcs += audit["receiver_matched_rpcs"]
        command = json.loads((directory / "command.json").read_text())
        if settings.get("memory_nodes"):
            expected_endpoints = [f"{ip}:{int(port)}" for _, ip, port in settings["memory_nodes"]]
            actual_endpoints = [command[i + 1] for i, arg in enumerate(command) if arg == "--endpoint"]
            if actual_endpoints != expected_endpoints:
                raise ValueError("replay endpoint mapping differs from settings")
        for flag, value in (("--nodes", plan["nodes"]), ("--buckets", plan["buckets"]), ("--read-batch-size", plan["read_batch_size"]),
                            ("--copy-threshold", plan["threshold"]), ("--read-cost-ms", plan["read_cost_ms"]),
                            ("--write-cost-ms", plan["write_cost_ms"]), ("--copy-cost-ms", plan["copy_cost_ms"])):
            if float(command[command.index(flag) + 1]) != value: raise ValueError("different rule parameter across methods")
        if "forecast_min_gets" in plan and float(command[command.index("--forecast-min-gets") + 1]) != plan["forecast_min_gets"]:
            raise ValueError("different forecast gate across methods")
        if plan.get("route_aware_load", False) and command[command.index("--route-aware-load") + 1] != "1":
            raise ValueError("route projection flag missing or inconsistent")
        for field, flag in (("coalesce_reads", "--coalesce-reads"), ("physical_load", "--physical-load")):
            enabled = flag in command and command[command.index(flag) + 1] == "1"
            if enabled != bool(plan.get(field)): raise ValueError("read optimization flag differs from plan")
    controls = [r for r in rows if r["model"] == "no-action"]
    result = {"status": "passed", "models_plus_control": len(settings["models"]) + 1, "runs": len(rows),
        "receiver_matched_rpcs": rpcs, "controller_windows_independently_recomputed": decision_count,
        "same_rule_parameters": True, "scope": settings["scope"], "inference": settings["inference"]}
    (root / "audit.json").write_text(json.dumps(result, indent=2))
    equivalence = [{"rpc_work_sha256": signature, "members": members,
        "min_actual_rdma_batch_ms": min(m["actual_rdma_batch_ms"] for m in members),
        "max_actual_rdma_batch_ms": max(m["actual_rdma_batch_ms"] for m in members)} for signature, members in equivalent.items()]
    (root / "rpc_work_equivalence.json").write_text(json.dumps({"groups": equivalence,
        "scope": "Same recorded per-node operation/status/byte-count sequence, excluding timestamps. Timing differences in these groups cannot be attributed to different replication work alone."}, indent=2))
    output = root / "plots"
    output.mkdir(exist_ok=True)
    table = []
    baseline = statistics.fmean(float(r["accounted_stage_total_ms"]) for r in controls)
    for model in ["no-action"] + settings["models"]:
        selected = [r for r in rows if r["model"] == model]
        actual = [float(r["actual_rdma_batch_ms"]) for r in selected]
        accounted = statistics.fmean(float(r["accounted_stage_total_ms"]) for r in selected)
        table.append({"model": model, "runs": len(selected), "actual_rdma_batch_ms": statistics.fmean(actual),
            "common_no_copy_prefix_rpc_envelope_ms": statistics.fmean(float(r["common_no_copy_prefix_rpc_envelope_ms"]) for r in selected),
            "post_prefix_rpc_envelope_ms": statistics.fmean(float(r["post_prefix_rpc_envelope_ms"]) for r in selected),
            "sample_sd_ms": statistics.stdev(actual) if len(actual) > 1 else None,
            "offline_prediction_charge_ms": statistics.fmean(float(r["offline_prediction_charge_ms"]) for r in selected),
            "accounted_stage_total_ms": accounted, "copies": statistics.fmean(int(r["copies"]) for r in selected),
            "replica_gets": statistics.fmean(int(r["replica_gets"]) for r in selected),
            "unserved_copies": statistics.fmean(int(r["unserved_copies"]) for r in selected),
            "rpc_work_sha256": selected[0]["rpc_work_sha256"],
            "descriptive_change_vs_no_action_pct": (baseline - accounted) / baseline * 100})
    write_csv(output / "comparison.csv", table)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 8))
    y = np.arange(len(table))
    ax.barh(y, [r["actual_rdma_batch_ms"] / 1000 for r in table], color="#536E7E", label="Measured RDMA replay")
    ax.barh(y, [r["offline_prediction_charge_ms"] / 1000 for r in table],
            left=[r["actual_rdma_batch_ms"] / 1000 for r in table], color="#C8863E", label="Separately measured offline prediction")
    ax.set_yticks(y, [r["model"] for r in table]); ax.invert_yaxis()
    ax.set(xlabel="Stage accounting (s), NOT measured online end-to-end inference",
           title="One shared rule; exploratory repeated replay" if settings["repeat"] > 1
                 else "One shared rule; single-run timings are not a stable ranking")
    ax.legend(loc="lower right"); ax.spines[["top", "right"]].set_visible(False)
    topology = (f'{len(settings["memory_nodes"])} configured memory endpoints' if settings.get("memory_nodes")
                else "one configured memory host")
    fig.text(.02, .02, f'{settings["repeat"]} run(s) per method on a synthetic workload with {topology}. '
             'Forecast time measured separately.', fontsize=9)
    fig.tight_layout(rect=(0, .07, 1, 1)); fig.savefig(output / "shared_rule_comparison.png", dpi=180); plt.close(fig)
    print(json.dumps(result, indent=2))
    print(json.dumps(table, indent=2))


if __name__ == "__main__": main()
