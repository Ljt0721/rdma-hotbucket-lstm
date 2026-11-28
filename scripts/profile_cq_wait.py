"""Paired, no-copy negative control for RDMA completion-wait overhead."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import shlex
import statistics
import subprocess

from run_remote_kv import make_workload, read_csv, services, audit_run, transport_command
from run_paper_baselines import ROOT, remote, sha256, write_csv
from run_shared_model_kv import audit_graceful_close


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--remote-root", default="/home/ljt/rdma-event-wait-20261129")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--memory-host", default="rdma-memory")
    parser.add_argument("--client-host", default="rdma-client")
    parser.add_argument("--memory-ip", default="192.168.64.128")
    parser.add_argument("--port-base", type=int, default=7900)
    args = parser.parse_args()
    if args.repeat < 2: parser.error("at least two measured pairs required")
    args.nodes, args.buckets = 5, 16
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "inputs").mkdir(); (root / "runs").mkdir()
    trace = root / "inputs/workload.csv"
    make_workload(trace, args.seed, "read-heavy")
    workload = read_csv(trace)
    settings = {"status": "running", "repeat": args.repeat, "seed": args.seed,
        "workload_sha256": sha256(trace), "policy": "no-action", "read_batch_size": 32,
        "scope": "Transport-only, interleaved paired negative control; not model improvement.",
        "remote_root": args.remote_root,
        "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in
            [Path(__file__).resolve(), ROOT / "rdma/rdma_replication.cpp", ROOT / "scripts/run_remote_kv.py"]}}
    rows = []
    def save():
        (root / "settings.json").write_text(json.dumps(settings, indent=2))
    save()
    remote_input = args.remote_root + "/profile-inputs/" + root.name
    try:
        for host in (args.memory_host, args.client_host):
            settings[host] = remote(host, f"hostname; rdma link; sha256sum {args.remote_root}/build/hotbucket_rdma_kv").stdout
        remote(args.client_host, f"mkdir -p {shlex.quote(remote_input)}")
        subprocess.run(["scp", "-q", str(trace), f"{args.client_host}:{remote_input}/workload.csv"], check=True)
        for repetition in range(-2, args.repeat):
            order = ["sleep", "event"]
            random.Random(f"{args.seed}:{repetition}").shuffle(order)
            for mode in order:
                args.cq_wait = mode
                verify = repetition == -2
                directory = root / "runs" / f"{'verify' if verify else 'warmup' if repetition < 0 else 'repeat'}-{abs(repetition):02d}-{mode}"
                directory.mkdir()
                dest = remote_input + "/" + directory.name
                command = transport_command(args, [args.remote_root + "/build/hotbucket_rdma_kv",
                    "verify" if verify else "replay", "--server", args.memory_ip, "--nodes", "5", "--buckets", "16",
                    "--port-base", str(args.port_base), "--policy", "no-action", "--read-batch-size", "32",
                    "--trace", remote_input + "/workload.csv", "--output-dir", dest])
                (directory / "command.json").write_text(json.dumps(command, indent=2))
                with services(args, directory):
                    (directory / "resources-before.txt").write_text(remote(args.memory_host, "cat /proc/loadavg; head -9 /proc/stat").stdout)
                    result = remote(args.client_host, shlex.join(command), timeout=600)
                    (directory / "stdout.log").write_text(result.stdout)
                    (directory / "stderr.log").write_text(result.stderr)
                    for name in ("rpc.csv", "operations.csv", "events.csv"):
                        subprocess.run(["scp", "-q", f"{args.client_host}:{dest}/{name}", str(directory / name)], check=True)
                    (directory / "resources-after.txt").write_text(remote(args.memory_host, "cat /proc/loadavg; head -9 /proc/stat").stdout)
                if "kv_close_failed" in result.stderr: raise ValueError("failed close")
                audit_graceful_close(directory, 5)
                summary = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
                if verify:
                    if summary.get("verification_passed") != "1": raise ValueError("verification failed")
                    continue
                audit = audit_run(directory, workload, "no-action")
                (directory / "audit.json").write_text(json.dumps(audit, indent=2))
                calls = read_csv(directory / "rpc.csv")
                # Order within a node is fixed even when cross-node completion order varies.
                import hashlib
                signature = sorted((int(c["node"]), int(c["sequence"]), *(c[k] for k in
                    ("operation", "key", "bucket", "status", "request_bytes", "response_bytes"))) for c in calls)
                row = {"mode": mode, "repeat": repetition, "warmup": repetition < 0,
                    "batch_ms": float(summary["batch_elapsed_ms"]), "rpc_calls": len(calls),
                    "verified_gets": int(summary["verified_gets"]), "audit_passed": True,
                    "work_sha256": hashlib.sha256(json.dumps(signature).encode()).hexdigest(),
                    "median_rpc_ms": statistics.median(float(c["rpc_ms"]) for c in calls)}
                rows.append(row)
                write_csv(root / "summary.csv", rows)
                print(json.dumps(row), flush=True)
        measured = [r for r in rows if not r["warmup"]]
        if len({r["work_sha256"] for r in rows}) != 1: raise ValueError("different network work in negative controls")
        aggregates = []
        for mode in ("sleep", "event"):
            times = [r["batch_ms"] for r in measured if r["mode"] == mode]
            aggregates.append({"mode": mode, "runs": len(times), "mean_ms": statistics.mean(times),
                "sd_ms": statistics.stdev(times), "cv_pct": 100 * statistics.stdev(times) / statistics.mean(times),
                "median_ms": statistics.median(times), "minimum_ms": min(times), "maximum_ms": max(times)})
        write_csv(root / "aggregate.csv", aggregates)
        settings.update(status="complete", measured_rpc_matches=sum(r["rpc_calls"] for r in measured), aggregates=aggregates)
    except Exception as exc:
        settings.update(status="failed", error=repr(exc))
        raise
    finally:
        save()


if __name__ == "__main__": main()
