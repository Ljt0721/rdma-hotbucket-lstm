#!/usr/bin/env python3
"""Recheck saved remote CRUD results without contacting VMs or rerunning requests."""
import argparse
import json
from collections import Counter

from run_paper_baselines import sha256
from run_remote_kv import audit_run, read_csv


def main():
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.input_dir.resolve()
    settings = json.loads((root / "settings.json").read_text())
    if settings["status"] != "complete" or settings["verify_only"]:
        raise ValueError("requires a completed paired experiment")
    trace = root / "inputs/workload.csv"
    if sha256(trace) != settings["workload_sha256"]:
        raise ValueError("frozen input changed")
    workload = read_csv(trace)
    rows = read_csv(root / "summary.csv")
    expected = {(p, r) for p in settings["policies"] for r in range(-settings["warmup"], settings["repeat"])}
    observed = Counter((row["policy"], int(row["repetition"])) for row in rows)
    if set(observed) != expected or any(n != 1 for n in observed.values()):
        raise ValueError("missing or duplicate policy/repetition")
    operations = sum(r["operation"] != "WINDOW" for r in workload)
    measured = 0
    rpc_total = 0
    for row in rows:
        repetition = int(row["repetition"])
        if (row["warmup"].lower() == "true") != (repetition < 0):
            raise ValueError("warm-up flag mismatch")
        name = f"{'warmup' if repetition < 0 else 'repeat'}-{abs(repetition):02d}-{row['policy']}"
        directory = root / "runs" / name
        for filename, field in (("rpc.csv", "rpc_sha256"), ("operations.csv", "operations_sha256")):
            if sha256(directory / filename) != row[field]:
                raise ValueError("recorded output changed")
        audit = audit_run(directory, workload, row["policy"])
        if (int(row["application_operations"]), int(row["verified_gets"]), int(row["rpc_calls"])) != (
                operations, audit["verified_gets"], audit["receiver_matched_rpcs"]):
            raise ValueError("summary differs from raw operations")
        if "read_batch_size" in row:
            if int(row["read_batch_size"]) != settings["read_batch_size"] or not 0 <= int(row["max_read_batch"]) <= settings["read_batch_size"]:
                raise ValueError("read-batch configuration differs from recorded execution")
            peak = audit["peak_overlapping_get_rpcs"]
            if peak != int(row["peak_overlapping_get_rpcs"]) or not 1 <= peak <= min(settings["nodes"], settings["read_batch_size"]):
                raise ValueError("RPC concurrency differs from configured bound")
        if repetition >= 0:
            measured += 1
            rpc_total += audit["receiver_matched_rpcs"]
    controls = [r for r in rows if r["policy"] == "no-action" and int(r["repetition"]) >= 0]
    if controls != read_csv(root / "no_action_summary.csv"):
        raise ValueError("dedicated control file incomplete or changed")
    result = {"status": "passed", "measured_runs": measured, "no_action_controls": len(controls),
              "business_operations_per_run": operations, "measured_remote_rpcs": rpc_total,
              "read_batch_size": settings.get("read_batch_size", 1),
              "boundary": "Single deterministic synthetic trace, bounded per-node request concurrency, shared-host Soft-RoCE. Not proof of multi-host overload mitigation or LSTM superiority."}
    (root / "audit.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
