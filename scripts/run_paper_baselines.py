#!/usr/bin/env python3
"""Save paired paper-policy replays, always including an unoptimized control."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shlex
import shutil
import statistics
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ("no-action", "reactive", "kvswitch", "netkv-inspired", "recent-window", "lstm")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def demand_signature(rows: list[dict]) -> tuple[str, int, int]:
    records = sorted((int(r["window_id"]), int(r["bucket_id"]),
                      int(r["get_count"]), int(r["put_count"])) for r in rows)
    if len({(r[0], r[1]) for r in records}) != len(records):
        raise ValueError("duplicate window/bucket records")
    encoded = "".join(f"{w},{b},{g},{p}\n" for w, b, g, p in records).encode()
    return hashlib.sha256(encoded).hexdigest(), sum(r[2] for r in records), sum(r[3] for r in records)


def read_run(path: Path, expected: tuple[str, int, int], policy: str, transport: str):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or demand_signature(rows) != expected:
        raise ValueError(f"request replay differs from immutable input: {path}")
    windows = {}
    for row in rows:
        if row["policy"] != policy:
            raise ValueError("unexpected policy in output")
        window = windows.setdefault(int(row["window_id"]), {
            "window_id": int(row["window_id"]),
            "completion_ms": float(row["window_completion_ms"]),
            "max_load_ratio": float(row["cluster_max_load_ratio"]),
            "copies": 0, "copy_cost_ms": 0.0, "copied_bytes": 0,
            "rdma_copies": 0, "rdma_write_ms": 0.0, "rdma_end_to_end_ms": 0.0,
        })
        if (window["completion_ms"] != float(row["window_completion_ms"]) or
                window["max_load_ratio"] != float(row["cluster_max_load_ratio"])):
            raise ValueError("inconsistent repeated window-level measurements")
        for name in ("copies", "rdma_copies", "copied_bytes"):
            field = {"copies": "copy_applied", "rdma_copies": "rdma_copy"}.get(name, name)
            window[name] += int(row[field])
        for name in ("copy_cost_ms", "rdma_write_ms", "rdma_end_to_end_ms"):
            window[name] += float(row[name])
    points = [windows[k] for k in sorted(windows)]
    copies = sum(w["copies"] for w in points)
    rdma_copies = sum(w["rdma_copies"] for w in points)
    if policy == "no-action" and (copies or rdma_copies or any(int(r["replica_count"]) for r in rows)):
        raise ValueError("unoptimized control unexpectedly replicated data")
    if transport == "soft-roce" and copies != rdma_copies:
        raise ValueError("a claimed VM copy was not backed by an RDMA transfer")
    metrics = {
        "completion_ms": sum(w["completion_ms"] for w in points),
        "copies": copies, "rdma_copies": rdma_copies,
        "copy_cost_ms": sum(w["copy_cost_ms"] for w in points),
        "copied_bytes": sum(w["copied_bytes"] for w in points),
        "rdma_write_ms": sum(w["rdma_write_ms"] for w in points),
        "rdma_end_to_end_ms": sum(w["rdma_end_to_end_ms"] for w in points),
        "overloaded_windows": sum(w["max_load_ratio"] > 1 for w in points),
        "windows": len(points), "get_requests": expected[1], "put_requests": expected[2],
        "demand_sha256": expected[0],
    }
    return metrics, points


def ssh_config_options() -> list[str]:
    config = os.environ.get("HOTBUCKET_SSH_CONFIG")
    return ["-F", config] if config else []


def ssh(host: str, command: str) -> list[str]:
    return ["ssh", *ssh_config_options(), "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", host, command]


def remote(host: str, command: str, timeout=300):
    return subprocess.run(ssh(host, command), check=True, capture_output=True,
                          text=True, encoding="utf-8", errors="replace", timeout=timeout)


@contextmanager
def replica_services(args, nodes: int, log_dir: Path):
    processes = []
    try:
        for node in range(nodes):
            log_path = log_dir / f"server-node-{node}.log"
            log = log_path.open("w", encoding="utf-8")
            command = shlex.join([
                f"{args.remote_root}/build/hotbucket_rdma_replica", "server", "--port",
                str(args.port_base + node), "--node-id", str(node),
                "--max-replications", "0", "--max-bundle-bytes", str(64 * 1024 * 1024),
            ])
            command = "printf 'experiment_server_pid=%s\\n' \"$$\"; exec " + command
            proc = subprocess.Popen(ssh(args.memory_host, command), stdout=log, stderr=subprocess.STDOUT)
            processes.append((proc, log, log_path))
            deadline = time.monotonic() + 30
            while "replica_server_ready" not in log_path.read_text(encoding="utf-8", errors="replace"):
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"replica server not ready: {log_path.read_text()}")
                time.sleep(0.1)
        yield
    finally:
        for proc, log, log_path in processes:
            if proc.poll() is None:
                lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                pids = [x.split("=", 1)[1] for x in lines if x.startswith("experiment_server_pid=")]
                if pids and pids[0].isdigit():
                    try:
                        remote(args.memory_host, f"kill -TERM {pids[0]}", timeout=15)
                    except subprocess.SubprocessError:
                        pass
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            log.close()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transport", choices=("simulation", "soft-roce"), default="simulation")
    parser.add_argument("--executable", type=Path, default=ROOT / "build-paper-baselines/hotbucket_sim.exe")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/traces/twitter/confirmation-long/manifest.json")
    parser.add_argument("--prediction-file", type=Path, default=ROOT / "data/predictions/twitter-utility-lstm-confirmation-long.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--trace-ids", nargs="+")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--entities", type=int, default=1024)
    parser.add_argument("--bucket-size-mib", type=float, default=4.0)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--threshold-settings", type=Path)
    parser.add_argument("--percentile", choices=("p50", "p95"), default="p50")
    parser.add_argument("--memory-host", default="rdma-memory")
    parser.add_argument("--client-host", default="rdma-client")
    parser.add_argument("--memory-ip", default="192.168.64.128")
    parser.add_argument("--remote-root", default="/home/ljt/rdma-paper-baselines-20261108")
    parser.add_argument("--port-base", type=int, default=7780)
    parser.add_argument("--crud-create-count", type=int, default=1000)
    parser.add_argument("--crud-delete-count", type=int, default=100)
    args = parser.parse_args()
    if args.repeat < 1 or args.warmup < 0 or args.entities < 64:
        parser.error("repeat >= 1, warmup >= 0 and entities >= 64 are required")
    if not 0 <= args.crud_delete_count <= args.crud_create_count:
        parser.error("delete count must not exceed create count")
    if args.transport == "soft-roce" and args.bucket_size_mib != 0:
        parser.error("VM runs use actual bundle bytes: specify --bucket-size-mib 0")
    return args


def main():
    args = parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    inputs = output / "inputs"
    inputs.mkdir()
    manifest_path = args.manifest.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    traces = [r for r in manifest if not args.trace_ids or r["trace_id"] in args.trace_ids]
    if not traces or (args.trace_ids and set(args.trace_ids) != {r["trace_id"] for r in traces}):
        raise ValueError("requested trace IDs are missing")
    prediction_path = inputs / "predictions.csv"
    shutil.copyfile(args.prediction_file, prediction_path)
    shutil.copyfile(manifest_path, inputs / "manifest.json")
    shutil.copyfile(args.calibration, inputs / "calibration.json")
    cost = json.loads(args.calibration.read_text())["cost_models"][f"{args.percentile}_end_to_end"]
    thresholds = {}
    if args.threshold_settings:
        shutil.copyfile(args.threshold_settings, inputs / "threshold-settings.json")
        thresholds = json.loads(args.threshold_settings.read_text())["selected_scales"]
    base = {
        "transport": args.transport, "status": "running", "policies": POLICIES,
        "trace_ids": [r["trace_id"] for r in traces], "repeat": args.repeat, "warmup": args.warmup,
        "entities": args.entities, "bucket_size_mib_floor": args.bucket_size_mib,
        "prediction_sha256": sha256(prediction_path), "calibration": cost,
        "paper_threshold_scales": thresholds,
        "data_scope": "Existing previously inspected development corpus; bucket-window counts replayed in deterministic bucket order, not original per-key order. GET/PUT use representative keys. CREATE/DELETE are synthetic.",
        "measurement_scope": "Service completion is modeled; Soft-RoCE mode substitutes actual acknowledged copy latency. CRUD is local C++ CPU work, not remote KV operations. Frozen prediction lookup plus a 0.09815 ms inference charge is not live neural inference.",
        "baseline_scope": "KVSwitch bucket adaptation and NetKV-inspired fixed-threshold frequency/virtual-key placement. One copy per window, common routing/TTL; not original switch/DPDK systems.",
        "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in
                          [ROOT / "src/policies.cpp", ROOT / "src/main.cpp", Path(__file__).resolve()]},
        "trace_sha256": {},
    }
    settings = output / "settings.json"
    results, points = [], []
    write_settings = lambda: settings.write_text(json.dumps(base, indent=2), encoding="utf-8")
    write_settings()
    remote_input = f"{args.remote_root}/experiment-inputs"
    if args.transport == "soft-roce":
        for host in (args.memory_host, args.client_host):
            base[f"health_{host}"] = remote(host, "hostname && rdma link").stdout
        remote(args.client_host, f"mkdir -p {shlex.quote(remote_input)}")
        subprocess.run(["scp", "-q", str(prediction_path), f"{args.client_host}:{remote_input}/predictions.csv"], check=True)
    try:
        for trace in traces:
            trace_id = trace["trace_id"]
            frozen_trace = inputs / f"{trace_id}.csv"
            shutil.copyfile(manifest_path.parent / f"{trace_id}.csv", frozen_trace)
            base["trace_sha256"][trace_id] = sha256(frozen_trace)
            with frozen_trace.open(newline="", encoding="utf-8") as stream:
                expected = demand_signature(list(csv.DictReader(stream)))
            if args.transport == "soft-roce":
                subprocess.run(["scp", "-q", str(frozen_trace), f"{args.client_host}:{remote_input}/{trace_id}.csv"], check=True)
            trace_dir = output / "runs" / trace_id
            trace_dir.mkdir(parents=True)
            for repetition in range(-args.warmup, args.repeat):
                order = list(POLICIES)
                random.Random(f"{trace_id}:{repetition}:20261108").shuffle(order)
                for policy in order:
                    name = f"{'warmup' if repetition < 0 else 'repeat'}-{abs(repetition):02d}-{policy}"
                    run_dir = trace_dir / name
                    run_dir.mkdir()
                    csv_path = run_dir / "windows.csv"
                    prefix = [str(args.executable.resolve())]
                    # MinGW narrow file streams need ASCII relative arguments on this Chinese-named workspace.
                    trace_argument, prediction_argument, output_argument = (
                        str(p.relative_to(ROOT)) for p in (frozen_trace, prediction_path, csv_path))
                    if args.transport == "soft-roce":
                        prefix = [f"{args.remote_root}/build/hotbucket_rdma_sim"]
                        trace_argument = f"{remote_input}/{trace_id}.csv"
                        prediction_argument = f"{remote_input}/predictions.csv"
                        output_argument = f"{remote_input}/{trace_id}-{name}.csv"
                    command = prefix + [
                        "--policy", policy, "--workload-trace", trace_argument,
                        "--nodes", str(trace["node_count"]), "--buckets", str(trace["bucket_count"]),
                        "--node-capacity", str(trace["node_capacity"]), "--entities", str(args.entities),
                        "--evaluation-start-window", "0", "--evaluation-end-window", str(trace["window_count"]),
                        "--replica-ttl", "3", "--bucket-size-mib", str(args.bucket_size_mib),
                        "--copy-bandwidth-mib-per-ms", str(cost["copy_bandwidth_mib_per_ms"]),
                        "--metadata-cost-ms", str(cost["fixed_cost_ms"]),
                        "--crud-replay", "--crud-create-count", str(args.crud_create_count),
                        "--crud-delete-count", str(args.crud_delete_count), "--output", output_argument,
                    ]
                    if policy == "lstm":
                        command += ["--prediction-file", prediction_argument, "--lstm-min-probability", "0.50",
                                    "--lstm-min-predicted-get-ratio", "0", "--lstm-inference-cost-ms", "0.09815",
                                    "--lstm-hybrid-mode", "guarded-residual", "--lstm-min-placement-utility-ms", "100"]
                    if policy in thresholds:
                        command += ["--paper-threshold-scale", str(thresholds[policy])]
                    if args.transport == "soft-roce":
                        command += ["--rdma-server", args.memory_ip, "--rdma-port-base", str(args.port_base)]
                    (run_dir / "command.json").write_text(json.dumps(command, indent=2), encoding="utf-8")
                    started = time.perf_counter()
                    try:
                        if args.transport == "soft-roce":
                            with replica_services(args, int(trace["node_count"]), run_dir):
                                completed = remote(args.client_host, shlex.join(command))
                                subprocess.run(["scp", "-q", f"{args.client_host}:{output_argument}", str(csv_path)], check=True)
                        else:
                            completed = subprocess.run(command, cwd=ROOT, check=True, capture_output=True,
                                                       text=True, encoding="utf-8", timeout=300)
                    except subprocess.CalledProcessError as exc:
                        (run_dir / "stdout.log").write_text(exc.stdout or "", encoding="utf-8")
                        (run_dir / "stderr.log").write_text(exc.stderr or str(exc), encoding="utf-8")
                        raise
                    (run_dir / "stdout.log").write_text(completed.stdout, encoding="utf-8")
                    (run_dir / "stderr.log").write_text(completed.stderr, encoding="utf-8")
                    (run_dir / "command.json").write_text(json.dumps(command, indent=2), encoding="utf-8")
                    summary = dict(line.split("=", 1) for line in completed.stdout.splitlines() if "=" in line)
                    if int(summary["crud_failures"]):
                        raise ValueError("CRUD operation failures must not count as a completed batch")
                    if (int(summary["crud_gets"]), int(summary["crud_updates"]),
                        int(summary["crud_creates"]), int(summary["crud_deletes"])) != (
                            expected[1], expected[2], args.crud_create_count, args.crud_delete_count):
                        raise ValueError("actual local CRUD counts differ from the fixed batch")
                    metrics, run_points = read_run(csv_path, expected, policy, args.transport)
                    if metrics["copies"] != int(summary["copies"]):
                        raise ValueError("copy telemetry disagrees with summary")
                    row = {
                        "trace_id": trace_id, "policy": policy, "repetition": repetition,
                        "warmup": repetition < 0, "transport": args.transport,
                        **metrics, "crud_actual_ms": float(summary["crud_actual_ms"]),
                        "crud_failures": int(summary["crud_failures"]),
                        "creates": int(summary["crud_creates"]), "deletes": int(summary["crud_deletes"]),
                        "policy_decision_ms": float(summary["policy_decision_ms"]),
                        "completion_with_decision_ms": metrics["completion_ms"] + float(summary["policy_decision_ms"]),
                        "program_elapsed_ms": float(summary["program_elapsed_ms"]),
                        "harness_wall_ms": (time.perf_counter() - started) * 1000,
                        "raw_csv": str(csv_path.relative_to(output)), "raw_sha256": sha256(csv_path),
                    }
                    results.append(row)
                    points.extend({"trace_id": trace_id, "policy": policy, "repetition": repetition,
                                   "warmup": repetition < 0, **point} for point in run_points)
                    write_csv(output / "summary.csv", results)
                    write_csv(output / "window_summary.csv", points)
                    write_csv(output / "no_action_summary.csv", [r for r in results
                              if r["policy"] == "no-action" and not r["warmup"]])
                    print(f"{args.transport} {trace_id} {name}: completion={metrics['completion_ms']:.2f} ms copies={metrics['copies']} rdma={metrics['rdma_copies']}", flush=True)
        base["status"] = "complete"
    except Exception as exc:
        base["status"] = "failed"
        base["error"] = repr(exc)
        raise
    finally:
        write_settings()
    measured = [r for r in results if not r["warmup"]]
    controls = [r for r in measured if r["policy"] == "no-action"]
    write_csv(output / "no_action_summary.csv", controls)
    aggregate = []
    for policy in POLICIES:
        rows = [r for r in measured if r["policy"] == policy]
        aggregate.append({"policy": policy, "runs": len(rows),
                          "mean_completion_ms": statistics.fmean(r["completion_ms"] for r in rows),
                          "mean_copies": statistics.fmean(r["copies"] for r in rows),
                          "mean_crud_actual_ms": statistics.fmean(r["crud_actual_ms"] for r in rows),
                          "mean_rdma_end_to_end_ms": statistics.fmean(r["rdma_end_to_end_ms"] for r in rows),
                          "mean_program_elapsed_ms": statistics.fmean(r["program_elapsed_ms"] for r in rows)})
    write_csv(output / "aggregate.csv", aggregate)
    print(f"Saved controls and all raw runs under {output}", flush=True)


if __name__ == "__main__":
    main()
