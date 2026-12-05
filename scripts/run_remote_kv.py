#!/usr/bin/env python3
"""Verify and time actual remote CRUD, retaining a no-copy control and all logs."""

from __future__ import annotations

import argparse
import csv
import ipaddress
import json
import math
import random
import shlex
import subprocess
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from run_paper_baselines import ROOT, remote, sha256, ssh, ssh_config_options, write_csv


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def checksum(value):
    result = 2166136261
    for byte in value:
        result = ((result ^ byte) * 16777619) & 0xffffffff
    return result


def make_workload(path, seed, kind="mixed"):
    if kind not in ("mixed", "read-heavy"):
        raise ValueError("unknown workload kind")
    rng = random.Random(seed)
    rows, active = [], list(range(1000, 1128))

    def value(key, tick):
        return json.dumps({"EntityID": key, "EntityType": "Tank", "attributes": {
            "health": 100 - tick % 100, "position": [tick, key % 97, 0],
            "payload": "x" * rng.choice([128, 256, 512, 1024])}}, separators=(",", ":")).encode().hex()

    def add(window, operation, key=0, payload=""):
        rows.append({"index": len(rows), "window": window, "operation": operation,
                     "key": key, "value_hex": payload})

    for key in active:
        add(0, "CREATE", key, value(key, 0))
    for window in range(8):
        add(window, "WINDOW")
        hot = [key for key in active if key % 16 == window // 3]
        if kind == "read-heavy":
            for _ in range(2):
                key = rng.choice(active)
                add(window, "UPDATE", key, value(key, window))
        for i in range(256 if kind == "read-heavy" else 100):
            key = rng.choice(hot if i % 10 < 8 else active)
            if kind == "mixed" and i % 10 == 8:
                add(window, "UPDATE", key, value(key, window * 100 + i))
            else:
                add(window, "GET", key)
        victim = active.pop(rng.randrange(len(active)))
        add(window, "DELETE", victim)
        add(window, "GET", victim)
        key = 10000 + window
        active.append(key)
        add(window, "CREATE", key, value(key, window))
    write_csv(path, rows)


@contextmanager
def services(args, directory):
    processes = []
    try:
        for node in range(args.nodes):
            mapping = getattr(args, "memory_node", None)
            host, address, port = (mapping[node] if mapping else
                                   (args.memory_host, None, args.port_base + node))
            path = directory / f"server-node-{node}.log"
            log = path.open("w", encoding="utf-8")
            command = [f"{args.remote_root}/build/hotbucket_rdma_kv", "server", "--port",
                       str(port), "--node-id", str(node), "--nodes", str(args.nodes),
                       "--buckets", str(getattr(args, "buckets", 16))]
            if mapping:
                command.extend(["--bind-ip", address])
            command = transport_command(args, command)
            shell = "printf 'experiment_server_pid=%s\\n' \"$$\"; exec " + shlex.join(command)
            process = subprocess.Popen(ssh(host, shell), stdout=log, stderr=subprocess.STDOUT)
            processes.append((host, process, log, path))
            deadline = time.monotonic() + 30
            while "kv_server_ready" not in path.read_text(encoding="utf-8", errors="replace"):
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"KV service did not start: {path.read_text()}")
                time.sleep(0.1)
        yield
    finally:
        for host, process, log, path in processes:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            pids = [line.split("=", 1)[1] for line in lines if line.startswith("experiment_server_pid=")]
            if process.poll() is None:
                if pids and pids[0].isdigit():
                    try:
                        remote(host, f"kill -TERM {pids[0]}", timeout=15)
                    except subprocess.SubprocessError:
                        pass
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            log.close()


def transport_command(args, command):
    mode = getattr(args, "cq_wait", None)
    if mode is None:
        return command
    if mode not in ("sleep", "event"):
        raise ValueError("unknown completion wait mode")
    return ["env", f"HOTBUCKET_CQ_WAIT={mode}", *command]


def peak_get_overlap(calls):
    if not calls or "start_ms" not in calls[0]:
        return None
    events = []
    for index, call in enumerate(calls):
        start, finish = float(call["start_ms"]), float(call["finish_ms"])
        if not (math.isfinite(start) and math.isfinite(finish) and finish > start >= 0):
            raise ValueError("invalid RPC timing interval")
        events.extend([(start, 1, index), (finish, -1, index)])
    nodes, gets, peak = set(), 0, 0
    for _, change, index in sorted(events):
        call = calls[index]
        node = int(call["node"])
        is_get = call["operation"] in ("GET_PRIMARY", "GET_REPLICA")
        if change > 0:
            if node in nodes:
                raise ValueError("more than one outstanding RPC on a persistent node session")
            nodes.add(node)
        else:
            nodes.remove(node)
        gets += change * is_get
        peak = max(peak, gets)
    return peak


def audit_run(directory, workload, policy):
    operations, calls = read_csv(directory / "operations.csv"), read_csv(directory / "rpc.csv")
    expected, verified = {}, 0
    if len(operations) != len(workload):
        raise ValueError("application operation count differs from frozen trace")
    for source, actual in zip(workload, operations):
        if any(str(source[k]) != actual[k] for k in ("index", "window", "key")) or source["operation"] != actual["operation"]:
            raise ValueError("operation order/key differs from frozen trace")
        key, op = int(source["key"]), source["operation"]
        status = 0
        if op == "CREATE":
            status = 2 if key in expected else 0
            if not status:
                expected[key] = bytes.fromhex(source["value_hex"])
        elif op == "UPDATE":
            status = 0 if key in expected else 1
            if not status:
                expected[key] = bytes.fromhex(source["value_hex"])
        elif op == "DELETE":
            status = 0 if key in expected else 1
            expected.pop(key, None)
        elif op == "GET":
            status = 0 if key in expected else 1
            if not status:
                if int(actual["value_checksum"]) != checksum(expected[key]):
                    raise ValueError("remote GET disagrees with workload oracle")
                verified += 1
        if int(actual["status"]) != status:
            raise ValueError("unexpected application status")
    read_audit = audit_read_sharing(operations, calls)
    receiver = {}
    for path in directory.glob("server-node-*.log"):
        for line in path.read_text().splitlines():
            if line.startswith("kv_committed "):
                record = dict(part.split("=", 1) for part in line.split()[1:])
                key = int(record["node"]), int(record["sequence"])
                if key in receiver:
                    raise ValueError("duplicate receiver sequence")
                receiver[key] = record
    if len(receiver) != len(calls):
        raise ValueError("RPC count differs from receiver commit count")
    op_codes = {"CREATE": 1, "GET_PRIMARY": 2, "UPDATE": 3, "DELETE": 4, "SNAPSHOT": 5,
                "INSTALL": 6, "GET_REPLICA": 7, "DROP": 8, "WINDOW": 9}
    sequences = {}
    for call in calls:
        node, sequence = int(call["node"]), int(call["sequence"])
        sequences[node] = sequences.get(node, 0) + 1
        if sequence != sequences[node]:
            raise ValueError("RPC sequence not contiguous")
        commit = receiver[node, sequence]
        for field in ("key", "bucket", "status", "request_bytes", "response_bytes"):
            if call[field] != commit[field]:
                raise ValueError(f"sender/receiver disagreement: {field}")
        if op_codes[call["operation"]] != int(commit["op"]):
            raise ValueError("sender/receiver operation mismatch")
    if policy == "no-action" and any(r["operation"] in ("SNAPSHOT", "INSTALL", "GET_REPLICA", "DROP") for r in calls):
        raise ValueError("unoptimized control made a replica operation")
    return {"status": "passed", "rows": len(operations), "verified_gets": verified,
            **read_audit,
            "peak_overlapping_get_rpcs": peak_get_overlap(calls),
            "receiver_matched_rpcs": len(calls), "workload_sha256": sha256(directory.parent.parent / "inputs/workload.csv")}


def audit_read_sharing(operations, calls):
    if not operations or "backend_get" not in operations[0]:
        return {}  # Historical evidence predates this explicit provenance schema.
    representatives, expected, logical, physical = {}, Counter(), 0, 0
    batch = None
    for row in operations:
        index, flag = int(row["index"]), int(row["backend_get"])
        if flag not in (0, 1): raise ValueError("invalid backend GET flag")
        if row["operation"] != "GET":
            if flag: raise ValueError("non-GET counted as a backend GET")
            representatives.clear(); batch = None
            continue
        current = int(row["window"]), int(row["read_batch"])
        if batch != current:
            if current[1] != index: raise ValueError("read batch must start at its first GET")
            representatives.clear(); batch = current
        logical += 1
        source = int(row["shared_from_index"])
        if flag:
            if source != index: raise ValueError("direct GET has a foreign source")
            representatives.setdefault(row["key"], row)
            physical += 1
            expected[(row["node"], "GET_REPLICA" if int(row["replica"]) else "GET_PRIMARY", row["key"], row["status"])] += 1
        else:
            original = representatives.get(row["key"])
            if original is None or source != int(original["index"]) or source >= index:
                raise ValueError("shared GET has no earlier direct source in the same batch")
            for field in ("status", "node", "replica", "version", "value_checksum"):
                if row[field] != original[field]: raise ValueError("shared GET differs from its source")
    actual = Counter((r["node"], r["operation"], r["key"], r["status"]) for r in calls
                     if r["operation"] in ("GET_PRIMARY", "GET_REPLICA"))
    if actual != expected: raise ValueError("logical GET provenance differs from actual backend GETs")
    return dict(logical_gets=logical, backend_gets=physical, coalesced_gets=logical - physical)


def configure_memory_nodes(parser, args):
    if args.memory_node:
        try:
            endpoints = [(str(ipaddress.IPv4Address(ip)), int(port)) for _, ip, port in args.memory_node]
        except ValueError as exc:
            parser.error(str(exc))
        if (len(set(endpoints)) != len(endpoints) or any(not 1 <= port <= 65535 for _, port in endpoints)
                or any(not host or host.startswith("-") for host, _, _ in args.memory_node)):
            parser.error("invalid or duplicate memory endpoint")
        if args.nodes is not None and args.nodes != len(endpoints):
            parser.error("--nodes disagrees with --memory-node count")
        args.nodes = len(endpoints)
    elif args.nodes is None:
        args.nodes = 5
    return endpoints if args.memory_node else []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--remote-root", default="/home/ljt/rdma-remote-kv-20261113")
    parser.add_argument("--memory-host", default="rdma-memory")
    parser.add_argument("--client-host", default="rdma-client")
    parser.add_argument("--memory-ip", default="192.168.64.128")
    parser.add_argument("--nodes", type=int)
    parser.add_argument("--memory-node", action="append", nargs=3, metavar=("SSH_HOST", "IPV4", "PORT"),
                        help="Repeat in node-ID order to use explicit memory endpoints")
    parser.add_argument("--port-base", type=int, default=7800)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--read-batch-size", type=int, default=1)
    parser.add_argument("--workload-kind", choices=("mixed", "read-heavy"), default="mixed")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    endpoints = configure_memory_nodes(parser, args)
    if not 2 <= args.nodes <= 64 or args.repeat < 1 or args.warmup < 0 or not 0 < args.port_base <= 65536 - args.nodes or not 1 <= args.read_batch_size <= 1024:
        parser.error("invalid nodes, repetition or port range")
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "inputs").mkdir()
    (root / "runs").mkdir()
    trace = root / "inputs/workload.csv"
    make_workload(trace, args.seed, args.workload_kind)
    workload = read_csv(trace)
    settings = {"status": "running", "nodes": args.nodes, "buckets": 16, "repeat": args.repeat,
                "warmup": args.warmup, "seed": args.seed, "workload_sha256": sha256(trace),
                "scope": "Synthetic deterministic CRUD, actual remote RDMA request AND response. Bounded concurrent GETs across nodes, one outstanding RPC per node, writes/control behind read barriers. No live LSTM inference.",
                "read_batch_size": args.read_batch_size, "workload_kind": args.workload_kind,
                "remote_root": args.remote_root, "verify_only": args.verify_only, "policies": ["no-action", "reactive-copy"],
                "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in [ROOT / "src/remote_kv.cpp", ROOT / "rdma/rdma_replication.cpp", ROOT / "rdma/rdma_kv_main.cpp", Path(__file__).resolve()]}}
    summaries = []
    (root / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    settings["memory_nodes"] = args.memory_node
    inputs_parent = args.remote_root + "/crud-inputs"
    remote_inputs = inputs_parent + "/" + root.name
    memory_hosts = [row[0] for row in args.memory_node] if args.memory_node else [args.memory_host]
    try:
        for host in dict.fromkeys([*memory_hosts, args.client_host]):
            settings[host] = remote(host, "hostname && rdma link").stdout
        remote(args.client_host, f"mkdir -p {shlex.quote(inputs_parent)} && mkdir {shlex.quote(remote_inputs)}")
        subprocess.run(["scp", *ssh_config_options(), "-q", str(trace), f"{args.client_host}:{remote_inputs}/workload.csv"], check=True)

        def run(name, mode, policy):
            directory = root / "runs" / name
            directory.mkdir()
            destination = remote_inputs + "/" + root.name + "-" + name
            command = [args.remote_root + "/build/hotbucket_rdma_kv", mode,
                       "--server", args.memory_ip, "--nodes", str(args.nodes), "--buckets", "16",
                       "--port-base", str(args.port_base), "--output-dir", destination,
                       "--trace", remote_inputs + "/workload.csv", "--policy", policy,
                       "--read-batch-size", str(args.read_batch_size)]
            if args.memory_node:
                for address, port in endpoints:
                    command.extend(["--endpoint", f"{address}:{port}"])
            (directory / "command.json").write_text(json.dumps(command, indent=2))
            with services(args, directory):
                try:
                    result = remote(args.client_host, shlex.join(command), timeout=600)
                except subprocess.CalledProcessError as exc:
                    (directory / "stdout.log").write_text(exc.stdout or "")
                    (directory / "stderr.log").write_text(exc.stderr or "")
                    raise
                (directory / "stdout.log").write_text(result.stdout)
                (directory / "stderr.log").write_text(result.stderr)
                for filename in ("rpc.csv", "operations.csv", "events.csv"):
                    subprocess.run(["scp", *ssh_config_options(), "-q", f"{args.client_host}:{destination}/{filename}", str(directory / filename)], check=True)
            return directory, dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)

        _, verification = run("verification", "verify", "no-action")
        if verification.get("verification_passed") != "1":
            raise ValueError("remote verification failed")
        print("Remote CRUD/coherence/physical-expiry/binary verification passed", flush=True)
        if not args.verify_only:
            for repetition in range(-args.warmup, args.repeat):
                policies = ["no-action", "reactive-copy"]
                random.Random(f"{args.seed}:{repetition}").shuffle(policies)
                for policy in policies:
                    name = f"{'warmup' if repetition < 0 else 'repeat'}-{abs(repetition):02d}-{policy}"
                    directory, summary = run(name, "replay", policy)
                    if int(summary["failures"]):
                        raise ValueError("failed run cannot enter timing comparison")
                    audit = audit_run(directory, workload, policy)
                    (directory / "audit.json").write_text(json.dumps(audit, indent=2))
                    row = {"policy": policy, "repetition": repetition, "warmup": repetition < 0,
                           **{k: float(summary[k]) for k in ("setup_ms", "batch_elapsed_ms", "program_elapsed_ms")},
                           **{k: int(summary[k]) for k in ("application_operations", "verified_gets", "copies", "rpc_calls",
                              "request_bytes", "response_bytes", "replica_installs", "replica_drops", "replica_gets",
                              "read_batch_size", "parallel_read_batches", "max_read_batch")},
                           "workload_sha256": sha256(trace), "audit_passed": True,
                           "peak_overlapping_get_rpcs": audit["peak_overlapping_get_rpcs"],
                           "operations_sha256": sha256(directory / "operations.csv"),
                           "rpc_sha256": sha256(directory / "rpc.csv")}
                    summaries.append(row)
                    write_csv(root / "summary.csv", summaries)
                    write_csv(root / "no_action_summary.csv", [r for r in summaries if r["policy"] == "no-action" and not r["warmup"]])
                    print(f"{name}: actual batch={row['batch_elapsed_ms']:.2f} ms, copies={row['copies']}, replica GETs={row['replica_gets']}", flush=True)
        settings["status"] = "complete"
    except Exception as exc:
        settings["status"] = "failed"
        settings["error"] = repr(exc)
        raise
    finally:
        (root / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(f"Saved raw remote CRUD data at {root}", flush=True)


if __name__ == "__main__":
    main()
