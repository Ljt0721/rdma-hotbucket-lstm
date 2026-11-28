#!/usr/bin/env python3
"""Independently verify saved inputs, operation counts and unoptimized controls."""

from __future__ import annotations

import argparse
import csv
import json
import hashlib
import tarfile
from collections import Counter
from pathlib import Path

from run_paper_baselines import POLICIES, demand_signature, read_run, sha256


def load_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def check(root: Path) -> dict:
    settings = json.loads((root / "settings.json").read_text())
    if settings["status"] != "complete":
        raise ValueError("experiment is not complete")
    summary = load_csv(root / "summary.csv")
    expected = {}
    for trace in settings["trace_ids"]:
        source = root / "inputs" / f"{trace}.csv"
        if sha256(source) != settings["trace_sha256"][trace]:
            raise ValueError(f"input checksum changed: {trace}")
        expected[trace] = demand_signature(load_csv(source))
    if sha256(root / "inputs/predictions.csv") != settings["prediction_sha256"]:
        raise ValueError("prediction checksum changed")
    calibration = json.loads((root / "inputs/calibration.json").read_text())
    if settings["calibration"] not in calibration["cost_models"].values():
        raise ValueError("recorded cost model differs from frozen calibration input")
    if settings["paper_threshold_scales"]:
        thresholds = json.loads((root / "inputs/threshold-settings.json").read_text())
        if thresholds["selected_scales"] != settings["paper_threshold_scales"]:
            raise ValueError("recorded thresholds differ from frozen input")
        if thresholds["calibration_sha256"] != sha256(root / "inputs/calibration.json"):
            raise ValueError("threshold selection used a different calibration input")
    snapshot = root.parent / "source-tuned.tar.gz"
    snapshot_verified = False
    if snapshot.exists():
        with tarfile.open(snapshot) as archive:
            for path, expected_hash in settings["source_sha256"].items():
                with archive.extractfile(path.replace("\\", "/")) as stream:
                    if hashlib.sha256(stream.read()).hexdigest() != expected_hash:
                        raise ValueError(f"run-time source snapshot disagrees with recorded hash: {path}")
        snapshot_verified = True
    expected_keys = {(trace, policy, repetition)
                     for trace in settings["trace_ids"] for policy in POLICIES
                     for repetition in range(-settings["warmup"], settings["repeat"])}
    observed = Counter((r["trace_id"], r["policy"], int(r["repetition"])) for r in summary)
    if set(observed) != expected_keys or any(n != 1 for n in observed.values()):
        raise ValueError("missing or duplicate policy/repetition runs")
    measured, controls, actual_copies = 0, 0, 0
    action_schedules = {}
    for row in summary:
        trace, policy = row["trace_id"], row["policy"]
        repetition = int(row["repetition"])
        if (row["warmup"].lower() == "true") != (repetition < 0):
            raise ValueError("warm-up flag disagrees with repetition")
        raw = root / row["raw_csv"]
        if sha256(raw) != row["raw_sha256"]:
            raise ValueError(f"output checksum changed: {raw}")
        metrics, _ = read_run(raw, expected[trace], policy, settings["transport"])
        if settings["transport"] == "soft-roce":
            commits = []
            for server_log in sorted(raw.parent.glob("server-node-*.log")):
                server_commits = [dict(item.split("=", 1) for item in line.split()[1:])
                                  for line in server_log.read_text().splitlines()
                                  if line.startswith("replica_committed ")]
                if [int(r["sequence"]) for r in server_commits] != list(range(1, len(server_commits) + 1)):
                    raise ValueError("receiver session sequence is not contiguous")
                commits.extend((int(r["bucket"]), int(r["bytes"]), int(r["sequence"]))
                               for r in server_commits)
            copied = [r for r in load_csv(raw) if int(r["rdma_copy"])]
            if Counter(commits) != Counter((int(r["bucket_id"]), int(r["copied_bytes"]),
                                            int(r["rdma_sequence"])) for r in copied):
                raise ValueError("sender telemetry differs from receiver commit logs")
            if repetition >= 0 and policy in ("lstm", "recent-window"):
                action_schedules[trace, repetition, policy] = [(int(r["window_id"]), int(r["bucket_id"])) for r in copied]
        for field in ("copies", "rdma_copies", "get_requests", "put_requests"):
            if metrics[field] != int(row[field]):
                raise ValueError(f"summary disagrees with raw output: {field}")
        log = dict(line.split("=", 1) for line in
                   (raw.parent / "stdout.log").read_text().splitlines() if "=" in line)
        command = json.loads((raw.parent / "command.json").read_text())
        argument = lambda name: command[command.index(name) + 1]
        expected_counts = (expected[trace][1], expected[trace][2],
                           int(argument("--crud-create-count")), int(argument("--crud-delete-count")))
        if tuple(int(log[f"crud_{key}"]) for key in ("gets", "updates", "creates", "deletes")) != expected_counts:
            raise ValueError(f"actual local CRUD counts changed: {raw}")
        if int(log["crud_failures"]) or int(row["crud_failures"]):
            raise ValueError(f"CRUD failure: {raw}")
        if int(log["copies"]) != metrics["copies"]:
            raise ValueError("copy count differs between log and CSV")
        if repetition >= 0:
            measured += 1
            controls += policy == "no-action"
            actual_copies += metrics["rdma_copies"]
    saved_controls = load_csv(root / "no_action_summary.csv")
    expected_controls = [r for r in summary if r["policy"] == "no-action" and int(r["repetition"]) >= 0]
    if saved_controls != expected_controls:
        raise ValueError("dedicated no-action summary is incomplete or changed")
    schedule_comparison = None
    if action_schedules:
        paired = [(action_schedules[t, r, "lstm"], action_schedules[t, r, "recent-window"])
                  for t in settings["trace_ids"] for r in range(settings["repeat"])]
        schedule_comparison = {"pairs": len(paired), "same_window_and_bucket_copy_schedule": sum(a == b for a, b in paired),
                               "boundary": "Compares copy windows and bucket IDs, not target nodes or elapsed times."}
    checks = ["input and output SHA256", "complete paired policy/repetition grid",
              "same bucket-window GET/PUT demand", "actual local CRUD counts and zero failures",
              "zero replicas in no-action", "dedicated no-action summary matches raw-run index"]
    if settings["transport"] == "soft-roce":
        checks.extend(["all claimed VM copies backed by RDMA telemetry",
                       "VM sender copies match receiver commit logs and contiguous session sequences"])
    return {"status": "passed", "transport": settings["transport"],
            "total_runs_including_warmup": len(summary), "measured_runs": measured,
            "no_action_controls": controls, "verified_measured_rdma_copies": actual_copies,
            "checks": checks, "run_time_source_snapshot_verified": snapshot_verified,
            "lstm_recent_schedule_comparison": schedule_comparison,
            "boundary": "This audit checks recorded telemetry and local CRUD, not remote mutable-KV correctness or full-system speedup."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.input_dir.resolve()
    result = check(root)
    (root / "audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
