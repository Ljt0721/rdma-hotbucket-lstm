#!/usr/bin/env python3
"""Plot measured remote CRUD batch times, not simulator service estimates."""
import argparse
import csv
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run_paper_baselines import write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.input_dir.resolve()
    settings = json.loads((root / "settings.json").read_text())
    if settings["status"] != "complete" or settings["verify_only"]:
        raise ValueError("requires a completed paired timing experiment")
    with (root / "summary.csv").open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["warmup"].lower() != "true"]
    output = root / "plots"
    output.mkdir(exist_ok=True)
    data = []
    for policy in ("no-action", "reactive-copy"):
        chosen = [r for r in rows if r["policy"] == policy]
        if len(chosen) != settings["repeat"] or any(r["audit_passed"].lower() != "true" for r in chosen):
            raise ValueError("missing repetitions or failed integrity audit")
        values = [float(r["batch_elapsed_ms"]) for r in chosen]
        data.append({"policy": policy, "runs": len(chosen), "mean_batch_ms": statistics.fmean(values),
                     "stdev_batch_ms": statistics.stdev(values) if len(values) > 1 else 0,
                     "mean_setup_ms": statistics.fmean(float(r["setup_ms"]) for r in chosen),
                     "mean_rpc_calls": statistics.fmean(int(r["rpc_calls"]) for r in chosen),
                     "mean_copies": statistics.fmean(int(r["copies"]) for r in chosen),
                     "mean_replica_gets": statistics.fmean(int(r["replica_gets"]) for r in chosen)})
    for row in data:
        row["time_reduction_vs_no_action_pct"] = 100 * (data[0]["mean_batch_ms"] - row["mean_batch_ms"]) / data[0]["mean_batch_ms"]
    write_csv(output / "comparison.csv", data)
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = ["No copying", "Reactive copying"]
    bars = ax.bar(labels, [r["mean_batch_ms"] / 1000 for r in data], color=["#444444", "#397D98"], width=0.55,
                  yerr=[r["stdev_batch_ms"] / 1000 for r in data], capsize=5)
    ax.bar_label(bars, fmt="%.3f", padding=8)
    for index, policy in enumerate(("no-action", "reactive-copy")):
        values = [float(r["batch_elapsed_ms"]) / 1000 for r in rows if r["policy"] == policy]
        ax.scatter([index + (i - (len(values) - 1) / 2) * .03 for i in range(len(values))], values,
                   color="black", s=20, zorder=3)
    ax.set(ylabel="Actual remote CRUD batch wall time (s)", title="Identical synthetic workload; copying and invalidation included")
    ax.spines[["top", "right"]].set_visible(False)
    batch = settings.get("read_batch_size", 1)
    fig.text(.02, .02, f"{settings['nodes']} logical nodes on one VM; GET batch <= {batch}, one RPC per node; {settings['repeat']} measured repeats.\nSynthetic shared-host experiment, not physical-RNIC scaling or LSTM results. Setup excluded; bars show mean +/- SD.", fontsize=8)
    fig.tight_layout(rect=(0, .09, 1, 1))
    fig.savefig(output / "actual_batch_time.png", dpi=180)
    plt.close(fig)
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
