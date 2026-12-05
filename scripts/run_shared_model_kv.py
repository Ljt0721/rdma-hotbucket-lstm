"""Replay frozen past-only model forecasts through exactly one remote-KV controller."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import shlex
import shutil
import subprocess
import tarfile

from run_paper_baselines import ROOT, remote, sha256, ssh_config_options, write_csv
from run_remote_kv import services, read_csv, audit_run, transport_command, configure_memory_nodes


def validate_forecasts(path, counts, plan):
    rows = read_csv(path)
    expected = set()
    for window in plan["decision_windows"]:
        values = counts[window - 1, :, 0]
        selected = sorted([b for b in range(plan["buckets"]) if values[b] >= plan["threshold"]],
                          key=lambda b: (-values[b], b))[:plan["candidate_top_k"]]
        expected.update((window, bucket) for bucket in selected)
    observed, costs = set(), {}
    for row in rows:
        key = int(row["window"]), int(row["bucket"])
        if key in observed: raise ValueError("duplicate model forecast")
        observed.add(key)
        gets, probability, cost = [float(row[k]) for k in ("predicted_gets", "confidence", "prediction_ms")]
        if not all(math.isfinite(x) for x in (gets, probability, cost)) or gets < 0 or cost < 0 or not 0 <= probability <= 1:
            raise ValueError("invalid model forecast value")
        if key[0] in costs and costs[key[0]] != cost: raise ValueError("inconsistent per-window forecast cost")
        costs[key[0]] = cost
    if observed != expected: raise ValueError("model used a different candidate set or observed time range")
    return sum(costs.values())


def audit_graceful_close(directory, nodes):
    calls = read_csv(directory / "rpc.csv")
    for node in range(nodes):
        text = (directory / f"server-node-{node}.log").read_text()
        if "remote_kv_error=" in text or "kv_close_failed" in text:
            raise ValueError("server reported a KV transport error")
        closes = [dict(item.split("=", 1) for item in line.split()[1:])
                  for line in text.splitlines() if line.startswith("kv_session_close ")]
        last = max(int(r["sequence"]) for r in calls if int(r["node"]) == node)
        if len(closes) != 1 or int(closes[0]["node"]) != node or int(closes[0]["sequence"]) != last + 1:
            raise ValueError("missing or inconsistent graceful KV close")
    return nodes


def configure_cluster(args, plan):
    args.nodes = int(plan["nodes"])
    args.buckets = int(plan["buckets"])
    if not 2 <= args.nodes <= 64 or not 1 <= args.buckets <= 65536:
        raise ValueError("unsupported experiment dimensions")
    if plan.get("horizon", 3) != 3 or plan.get("ttl", 3) != 3:
        raise ValueError("current replay supports horizon/TTL three only")
    if plan.get("physical_load") and not plan.get("coalesce_reads"):
        raise ValueError("physical-load accounting requires read coalescing")


def main():
    import numpy as np
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--forecasts", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--repetition-offset", type=int, default=0)
    parser.add_argument("--remote-root", default="/home/ljt/rdma-shared-rule-20261113")
    parser.add_argument("--memory-node", action="append", nargs=3, metavar=("SSH_HOST", "IPV4", "PORT"),
                        help="Repeat in node-ID order for a multi-host deployment")
    parser.add_argument("--memory-host", default="rdma-memory")
    parser.add_argument("--client-host", default="rdma-client")
    parser.add_argument("--memory-ip", default="192.168.64.128")
    parser.add_argument("--port-base", type=int, default=7860)
    parser.add_argument("--cq-wait", choices=("sleep", "event"))
    args = parser.parse_args()
    if args.repeat < 1 or args.repetition_offset < 0: parser.error("positive repetition count and nonnegative offset required")
    plan = json.loads((args.inputs / "plan.json").read_text())
    configure_cluster(args, plan)
    endpoints = configure_memory_nodes(parser, args)
    models = args.models or plan["models"]
    if len(set(models)) != len(models) or not set(models) <= set(plan["models"]): parser.error("invalid model set")
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "runs").mkdir()
    shutil.copytree(args.inputs, root / "inputs")
    inputs = root / "inputs"
    counts = np.load(inputs / "offered_counts.npz", allow_pickle=False)["counts"]
    if sha256(inputs / "workload.csv") != plan["workload_sha256"] or sha256(inputs / "offered_counts.npz") != plan["counts_sha256"]:
        raise ValueError("frozen workload changed")
    expected_costs = {}
    for name in models:
        folder = args.forecasts / name
        metadata = json.loads((folder / "metadata.json").read_text())
        if metadata["status"] != "complete" or metadata["plan_sha256"] != sha256(inputs / "plan.json") or metadata["forecasts_sha256"] != sha256(folder / "forecasts.csv"):
            raise ValueError("unverified or mismatched model forecasts")
        expected_costs[name] = validate_forecasts(folder / "forecasts.csv", counts, plan)
        if not math.isclose(expected_costs[name], metadata["total_prediction_ms"], abs_tol=1e-6): raise ValueError("model timing mismatch")
        shutil.copytree(folder, inputs / "predictions" / name)
    with tarfile.open(root / "inputs.tar.gz", "w:gz") as bundle:
        bundle.add(inputs, arcname="inputs")
    settings = {"status": "running", "repeat": args.repeat, "repetition_offset": args.repetition_offset, "models": models, "plan": plan,
        "remote_root": args.remote_root, "port_base": args.port_base, "cq_wait": args.cq_wait,
        "inference": "Offline frozen past-only predictions; separately accounted actual export call costs. NOT live VM model inference.",
        "scope": "Exploratory fixed-workload replay with randomized model order.",
        "memory_nodes": args.memory_node,
        "source_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in [Path(__file__).resolve(),
            ROOT / "rdma/rdma_kv_main.cpp", ROOT / "rdma/rdma_replication.cpp",
            ROOT / "include/hotbucket/shared_forecast_rule.hpp", ROOT / "src/remote_kv.cpp"]}}
    def save_settings(): (root / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    for relative in settings["source_sha256"]:
        destination = root / "source" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, destination)
    save_settings()
    workload = read_csv(inputs / "workload.csv")
    summaries = []
    remote_inputs = args.remote_root + "/shared-inputs/" + root.name
    try:
        memory_hosts = [node[0] for node in args.memory_node] if endpoints else [args.memory_host]
        for host in dict.fromkeys([*memory_hosts, args.client_host]):
            settings[host] = remote(host, f"hostname && rdma link && sha256sum {args.remote_root}/build/hotbucket_rdma_kv").stdout
        remote(args.client_host, f"mkdir -p {shlex.quote(args.remote_root + '/shared-inputs')} && mkdir {shlex.quote(remote_inputs)}")
        subprocess.run(["scp", *ssh_config_options(), "-q", str(root / "inputs.tar.gz"), f"{args.client_host}:{remote_inputs}/inputs.tar.gz"], check=True)
        remote(args.client_host, f"cd {shlex.quote(remote_inputs)} && tar -xzf inputs.tar.gz")

        def run(mode, model, repetition):
            label = "verification" if mode == "verify" else f"repeat-{repetition:02d}-{model}"
            directory = root / "runs" / label
            directory.mkdir()
            destination = remote_inputs + "/" + label
            policy = "no-action" if model == "no-action" else "shared-forecast"
            command = [args.remote_root + "/build/hotbucket_rdma_kv", mode, "--server", args.memory_ip,
                "--nodes", str(plan["nodes"]), "--buckets", str(plan["buckets"]), "--port-base", str(args.port_base),
                "--output-dir", destination, "--trace", remote_inputs + "/inputs/workload.csv", "--policy", policy,
                "--read-batch-size", str(plan["read_batch_size"]), "--copy-threshold", str(plan["threshold"]),
                "--read-cost-ms", str(plan["read_cost_ms"]), "--write-cost-ms", str(plan["write_cost_ms"]),
                "--copy-cost-ms", str(plan["copy_cost_ms"])]
            for address, port in endpoints:
                command.extend(["--endpoint", f"{address}:{port}"])
            if policy == "shared-forecast": command.extend(["--forecast-file", remote_inputs + f"/inputs/predictions/{model}/forecasts.csv"])
            if "forecast_min_gets" in plan: command.extend(["--forecast-min-gets", str(plan["forecast_min_gets"])])
            if plan.get("route_aware_load", False): command.extend(["--route-aware-load", "1"])
            for field, flag in (("coalesce_reads", "--coalesce-reads"), ("physical_load", "--physical-load")):
                if plan.get(field): command.extend([flag, "1"])
            command = transport_command(args, command)
            (directory / "command.json").write_text(json.dumps(command, indent=2))
            with services(args, directory):
                try:
                    result = remote(args.client_host, shlex.join(command), timeout=600)
                except subprocess.CalledProcessError as error:
                    (directory / "stdout.log").write_text(error.stdout or "")
                    (directory / "stderr.log").write_text(error.stderr or "")
                    raise
                (directory / "stdout.log").write_text(result.stdout)
                (directory / "stderr.log").write_text(result.stderr)
                for filename in ("rpc.csv", "operations.csv", "events.csv", "decisions.csv"):
                    subprocess.run(["scp", *ssh_config_options(), "-q", f"{args.client_host}:{destination}/{filename}", str(directory / filename)], check=True)
            if "kv_close_failed" in result.stderr: raise ValueError("KV graceful-close handshake failed")
            audit_graceful_close(directory, plan["nodes"])
            summary = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
            return directory, summary

        _, verification = run("verify", "no-action", 0)
        if verification.get("verification_passed") != "1": raise ValueError("remote verification failed")
        print("Remote CRUD, parallel-read and coherence verification passed", flush=True)
        settings["orders"] = []
        for repetition in range(args.repetition_offset, args.repetition_offset + args.repeat):
            order = ["no-action"] + list(models)
            random.Random(plan["seed"] + repetition).shuffle(order)
            settings["orders"].append(order)
            save_settings()
            for model in order:
                directory, summary = run("replay", model, repetition)
                if int(summary["failures"]) != 0: raise ValueError("failed operation in timing comparison")
                audit = audit_run(directory, workload, "no-action" if model == "no-action" else "shared-forecast")
                for field in ("logical_gets", "backend_gets", "coalesced_gets"):
                    if field in audit and int(summary[field]) != audit[field]: raise ValueError("incorrect GET accounting")
                charged = float(summary["prediction_charge_ms"])
                expected = expected_costs.get(model, 0)
                if not math.isclose(charged, expected, abs_tol=.001): raise ValueError("incorrect model-call accounting")
                elapsed, total = float(summary["batch_elapsed_ms"]), float(summary["accounted_total_ms"])
                if not math.isclose(elapsed + charged, total, abs_tol=.001): raise ValueError("incorrect stage total")
                (directory / "audit.json").write_text(json.dumps(audit, indent=2))
                row = {"model": model, "repetition": repetition, "actual_rdma_batch_ms": elapsed,
                    "offline_prediction_charge_ms": charged, "accounted_stage_total_ms": total,
                    "setup_ms": float(summary["setup_ms"]),
                    **{field: int(summary[field]) for field in ("application_operations", "verified_gets", "copies", "rpc_calls", "replica_gets")},
                    "peak_overlapping_get_rpcs": audit["peak_overlapping_get_rpcs"], "audit_passed": True,
                    "workload_sha256": plan["workload_sha256"], "operations_sha256": sha256(directory / "operations.csv"),
                    "rpc_sha256": sha256(directory / "rpc.csv"), "events_sha256": sha256(directory / "events.csv"),
                    "decisions_sha256": sha256(directory / "decisions.csv")}
                row.update({field: audit[field] for field in ("logical_gets", "backend_gets", "coalesced_gets") if field in audit})
                summaries.append(row)
                write_csv(root / "summary.csv", summaries)
                write_csv(root / "no_action_summary.csv", [r for r in summaries if r["model"] == "no-action"])
                print(f"{model}: RDMA batch={elapsed:.2f} ms, forecast={charged:.2f} ms, copies={row['copies']}", flush=True)
        settings["status"] = "complete"
    except Exception as error:
        settings.update(status="failed", error=repr(error))
        raise
    finally:
        save_settings()


if __name__ == "__main__": main()
