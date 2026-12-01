"""Check every causal policy against the regular simulator with ample representative RAM."""
import argparse
import json
import math
from pathlib import Path
import subprocess

from run_hindsight_study import ROOT, read_csv, write_csv, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--executable", type=Path, required=True)
    args = parser.parse_args()
    root = args.input_dir.resolve()
    settings = json.loads((root / "settings.json").read_text())
    if settings["status"] != "complete": raise ValueError("unfinished experiment")
    expected = {(r["trace_id"], r["policy"]): r for r in read_csv(root / "summary.csv")}
    output = root / "regular-simulator-checks"; output.mkdir(exist_ok=False)
    records = []
    for job in settings["inputs"]:
        for policy in ("no-action", "recent-window", "lstm"):
            target = output / (job["trace_id"] + "-" + policy + ".csv")
            command = [str(args.executable.resolve()), "--policy", policy, "--nodes", "5", "--buckets", "64",
                "--node-capacity", str(job["capacity"]), "--evaluation-start-window", str(job["start"]),
                "--evaluation-end-window", str(job["end"]), "--replica-ttl", "3", "--bucket-size-mib", "4",
                "--copy-bandwidth-mib-per-ms", ".012051368554152328", "--metadata-cost-ms", "2.33723710530255",
                "--node-memory-bytes", "65536", "--output", str(target.relative_to(ROOT))]
            if "synthetic" in job:
                s = job["synthetic"]
                command += ["--entities", "10", "--windows", str(job["end"]), "--trace-id", job["trace_id"],
                    "--workload-pattern", s["pattern"], "--seed", s["seed"], "--requests", s["requests"],
                    "--read-ratio", s["read_ratio"], "--hotspot-share", s["hotspot_share"], "--hotspot-duration", s["duration"]]
            else: command += ["--workload-trace", str(Path(job["trace"]).relative_to(ROOT))]
            if policy == "lstm":
                command += ["--prediction-file", str(Path(job["predictions"]).relative_to(ROOT)),
                    "--lstm-min-probability", str(job["probability"]), "--lstm-min-predicted-get-ratio", "0",
                    "--lstm-hybrid-mode", job["mode"], "--lstm-min-placement-utility-ms", str(job["margin"]),
                    "--lstm-inference-cost-ms", str(job["inference"])]
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True, timeout=120)
            values = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
            wanted = expected[job["trace_id"], policy]
            delta = float(values["total_completion_ms"]) - float(wanted["total_completion_ms"])
            passed = abs(delta) <= .0006 and int(values["copies"]) == int(wanted["copies"])
            records.append(dict(trace_id=job["trace_id"], policy=policy, passed=passed, difference_ms=delta,
                copies=int(values["copies"]), regular_output_sha256=digest(target)))
            if not passed: raise ValueError(f"regular simulator differs: {records[-1]}")
        print(job["trace_id"] + " regular-simulator comparison passed", flush=True)
        write_csv(output / "checks.csv", records)
    (output / "audit.json").write_text(json.dumps(dict(status="passed", causal_replays=len(records),
        executable_sha256=digest(args.executable), scope="Exact modeled totals to printed rounding and copy counts match the regular simulator. Representative node RAM fixed at 64 KiB to remove the legacy 2 KiB display-allocator constraint, not a physical capacity/performance claim."), indent=2))


if __name__ == "__main__": main()
