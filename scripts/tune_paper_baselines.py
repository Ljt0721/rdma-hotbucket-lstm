#!/usr/bin/env python3
"""Select adaptation thresholds on the existing chronological validation segment only."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from run_paper_baselines import ROOT, sha256, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, default=ROOT / "build-paper-baselines/hotbucket_sim.exe")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/traces/twitter/raw/manifest.json")
    parser.add_argument("--validation-settings", type=Path, default=ROOT / "results/real-trace-utility-validation/guarded-residual-p50-margin100/settings.json")
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--bucket-size-mib", type=float, default=4)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scales", type=float, nargs="+", default=[0.5, 1, 2, 4, 8])
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = json.loads(args.validation_settings.read_text())
    manifest = json.loads(args.manifest.read_text())
    cost = json.loads(args.calibration.read_text())["cost_models"]["p50_end_to_end"]
    traces = [r for r in manifest if r["trace_id"] in config["traces"]]
    if len(traces) != len(config["traces"]):
        raise ValueError("validation manifest is incomplete")
    rows = []
    for policy in ("kvswitch", "netkv-inspired"):
        for scale in args.scales:
            for trace in traces:
                name = f"{trace['trace_id']}-{policy}-scale-{scale:g}"
                run = output / name
                run.mkdir()
                command = [
                    str(args.executable.resolve()), "--policy", policy,
                    "--paper-threshold-scale", str(scale), "--entities", "1024",
                    "--workload-trace", str((args.manifest.parent / f"{trace['trace_id']}.csv").relative_to(ROOT)),
                    "--nodes", str(trace["node_count"]), "--buckets", str(trace["bucket_count"]),
                    "--node-capacity", str(trace["node_capacity"]),
                    "--evaluation-start-window", str(int(trace["window_count"] * config["evaluation_start_fraction"])),
                    "--evaluation-end-window", str(int(trace["window_count"] * config["evaluation_end_fraction"])),
                    "--replica-ttl", "3", "--bucket-size-mib", str(args.bucket_size_mib),
                    "--copy-bandwidth-mib-per-ms", str(cost["copy_bandwidth_mib_per_ms"]),
                    "--metadata-cost-ms", str(cost["fixed_cost_ms"]),
                    "--output", str((run / "windows.csv").relative_to(ROOT)),
                ]
                result = subprocess.run(command, cwd=ROOT, check=True, capture_output=True,
                                        text=True, encoding="utf-8", timeout=120)
                (run / "stdout.log").write_text(result.stdout, encoding="utf-8")
                (run / "command.json").write_text(json.dumps(command, indent=2), encoding="utf-8")
                summary = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
                rows.append({"trace_id": trace["trace_id"], "policy": policy, "scale": scale,
                             "completion_ms": float(summary["total_completion_ms"]), "copies": int(summary["copies"])})
            print(f"validated {policy} scale={scale:g}", flush=True)
    selected = {}
    for policy in ("kvswitch", "netkv-inspired"):
        scores = {scale: sum(r["completion_ms"] for r in rows if r["policy"] == policy and r["scale"] == scale) for scale in args.scales}
        selected[policy] = min(scores, key=lambda scale: (scores[scale], -scale))
    write_csv(output / "validation.csv", rows)
    settings = {"selected_scales": selected, "objective": "sum modeled completion time on chronological validation only; ties prefer fewer actions via larger scale",
                "evaluation_start_fraction": config["evaluation_start_fraction"],
                "evaluation_end_fraction": config["evaluation_end_fraction"], "trace_ids": config["traces"],
                "scales": args.scales, "bucket_size_mib": args.bucket_size_mib,
                "calibration_sha256": sha256(args.calibration), "executable_sha256": sha256(args.executable),
                "claim_boundary": "Threshold tuning for two bucket-level adaptations, not faithful original-system reproduction. This is already inspected development data."}
    (output / "selected.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(json.dumps(selected))


if __name__ == "__main__":
    main()
