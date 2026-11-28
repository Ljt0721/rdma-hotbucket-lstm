#!/usr/bin/env python3
"""Plot saved baseline data without rerunning or modifying any experiment."""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run_paper_baselines import POLICIES, write_csv

LABELS = {
    "no-action": "No balancing", "reactive": "Reactive",
    "kvswitch": "KVSwitch-style", "netkv-inspired": "NetKV-inspired",
    "recent-window": "Recent-window", "lstm": "Utility-LSTM",
}
COLORS = ["#333333", "#8C6D31", "#3B7C9C", "#3D8861", "#BA5B52", "#78629A"]


def prepare_rows(summary: Path) -> list[dict]:
    with summary.open(newline="", encoding="utf-8") as stream:
        measured = [r for r in csv.DictReader(stream) if r["warmup"].lower() != "true"]
    grouped = defaultdict(list)
    for row in measured:
        grouped[row["trace_id"], row["policy"]].append(row)
    output = []
    for trace in sorted({r["trace_id"] for r in measured}):
        if any((trace, policy) not in grouped for policy in POLICIES):
            raise ValueError(f"missing policy or no-action control for {trace}")
        baselines = {p: statistics.fmean(float(r["completion_with_decision_ms"])
                                       for r in grouped[trace, p]) for p in ("no-action", "recent-window")}
        for policy in POLICIES:
            rows = grouped[trace, policy]
            cost = statistics.fmean(float(r["completion_with_decision_ms"]) for r in rows)
            output.append({
                "trace_id": trace, "policy": policy, "repetitions": len(rows),
                "mean_completion_with_decision_ms": cost,
                "improvement_vs_no_action_pct": 100 * (baselines["no-action"] - cost) / baselines["no-action"],
                "improvement_vs_recent_pct": 100 * (baselines["recent-window"] - cost) / baselines["recent-window"],
                **{f"mean_{field}": statistics.fmean(float(r[field]) for r in rows) for field in
                   ("copies", "crud_actual_ms", "rdma_end_to_end_ms", "program_elapsed_ms", "policy_decision_ms")},
            })
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.input_dir.resolve()
    settings = json.loads((root / "settings.json").read_text())
    if settings["status"] != "complete":
        raise ValueError("refusing to present an incomplete experiment as complete")
    data = prepare_rows(root / "summary.csv")
    output = root / "plots"
    output.mkdir(exist_ok=True)
    write_csv(output / "plot_data.csv", data)
    paired = []
    for policy in POLICIES:
        rows = [r for r in data if r["policy"] == policy]
        reference = [r for r in data if r["policy"] == "recent-window"]
        changes = [r["improvement_vs_recent_pct"] for r in rows]
        generator = random.Random(20261108)
        draws = sorted(statistics.fmean(generator.choice(changes) for _ in changes)
                       for _ in range(5000))
        reference_sum = sum(r["mean_completion_with_decision_ms"] for r in reference)
        paired.append({"policy": policy, "trace_count": len(rows),
                       "mean_paired_change_pct": statistics.fmean(changes),
                       "weighted_time_reduction_pct": 100 * (reference_sum - sum(
                           r["mean_completion_with_decision_ms"] for r in rows)) / reference_sum,
                       "bootstrap_95pct_lower": draws[125], "bootstrap_95pct_upper": draws[4874]})
    (output / "paired_statistics.json").write_text(json.dumps({
        "scope": "Exploratory trace-level bootstrap on already inspected development traces. Repetitions are averaged within traces, not treated as new independent traces.",
        "comparisons": paired}, indent=2), encoding="utf-8")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    traces = sorted({r["trace_id"] for r in data})
    subtitle = f"{settings['transport']}; {len(traces)} development traces; repeats={settings['repeat']}"

    def save(fig, name):
        fig.text(0.01, 0.01, subtitle + "; modeled KV service, not full remote CRUD", fontsize=8)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        fig.savefig(output / name, dpi=180)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    values = [statistics.fmean(r["mean_completion_with_decision_ms"] for r in data if r["policy"] == p) / 1000 for p in POLICIES]
    bars = ax.bar([LABELS[p] for p in POLICIES], values, color=COLORS, width=0.65)
    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.set_ylabel("Mean per-trace accounted time (s)")
    ax.set_title("Service-time model + copying + decision costs")
    ax.tick_params(axis="x", rotation=15)
    save(fig, "completion_comparison.png")

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, policy in enumerate(POLICIES):
        changes = [r["improvement_vs_recent_pct"] for r in data if r["policy"] == policy]
        jitter = [(j - (len(changes) - 1) / 2) * 0.025 for j in range(len(changes))]
        ax.scatter([i + x for x in jitter], changes, color=COLORS[i], s=30)
        ax.plot([i - 0.22, i + 0.22], [statistics.median(changes)] * 2, color=COLORS[i], linewidth=3)
    ax.axhline(0, color="#999999", linestyle="--", linewidth=1)
    ax.set_xticks(range(len(POLICIES)), [LABELS[p] for p in POLICIES], rotation=15)
    ax.set_ylabel("Time reduction vs Recent-window (%)")
    ax.set_title("Each point is one trace; line is the median; positive is better")
    save(fig, "paired_trace_changes.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, field, label in [
        (axes[0], "mean_copies", "Mean copies per trace"),
        (axes[1], "mean_rdma_end_to_end_ms", "Measured RDMA copy time per trace (ms)"),
    ]:
        values = [statistics.fmean(r[field] for r in data if r["policy"] == p) for p in POLICIES]
        ax.bar([LABELS[p] for p in POLICIES], values, color=COLORS)
        ax.set_ylabel(label)
        ax.tick_params(axis="x", rotation=35)
    save(fig, "replication_costs.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, field, label in [
        (axes[0], "mean_program_elapsed_ms", "Measured replay process wall time (ms)"),
        (axes[1], "mean_crud_actual_ms", "Measured local CRUD calls and copies (ms)"),
    ]:
        values = [statistics.fmean(r[field] for r in data if r["policy"] == p) for p in POLICIES]
        ax.bar([LABELS[p] for p in POLICIES], values, color=COLORS)
        ax.set_ylabel(label)
        ax.tick_params(axis="x", rotation=35)
    fig.suptitle("Actual process measurements; neither is a remote-KV benchmark")
    save(fig, "measured_runtime.png")

    with (root / "window_summary.csv").open(newline="", encoding="utf-8") as stream:
        windows = [r for r in csv.DictReader(stream) if r["warmup"].lower() != "true"
                   and r["trace_id"] == traces[0] and int(r["repetition"]) == 0]
    fig, ax = plt.subplots(figsize=(10, 5))
    for policy, color in zip(POLICIES, COLORS):
        rows = sorted((r for r in windows if r["policy"] == policy), key=lambda r: int(r["window_id"]))
        ax.plot([int(r["window_id"]) for r in rows], [float(r["max_load_ratio"]) for r in rows],
                color=color, label=LABELS[policy], linestyle="--" if policy == "no-action" else "-")
    ax.axhline(1, color="#999999", linestyle=":")
    ax.set(xlabel="Observation window", ylabel="Maximum modeled node load / capacity", title=traces[0])
    ax.legend(ncol=3, fontsize=8)
    save(fig, "node_load_timeline.png")
    print(f"Saved plots and exact plotting data: {output}")


if __name__ == "__main__":
    main()
