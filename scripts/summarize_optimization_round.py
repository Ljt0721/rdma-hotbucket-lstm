"""Plot paired transport controls and independently audited model pilots."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

from run_remote_kv import read_csv, audit_run
from run_paper_baselines import write_csv
from run_shared_model_kv import audit_graceful_close


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transport", type=Path, required=True)
    parser.add_argument("--pilots", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    settings = json.loads((args.transport / "settings.json").read_text())
    if settings["status"] != "complete": raise ValueError("unfinished transport control")
    rows = [r for r in read_csv(args.transport / "summary.csv") if r["warmup"] == "False"]
    workload = read_csv(args.transport / "inputs/workload.csv")
    matched = 0
    for row in rows:
        folder = args.transport / "runs" / f"repeat-{int(row['repeat']):02d}-{row['mode']}"
        checked = audit_run(folder, workload, "no-action")
        audit_graceful_close(folder, 5)
        if int(row["rpc_calls"]) != checked["receiver_matched_rpcs"]:
            raise ValueError("transport summary disagrees with raw RPCs")
        matched += checked["receiver_matched_rpcs"]
    pairs = []
    for i in range(settings["repeat"]):
        chosen = {r["mode"]: r for r in rows if int(r["repeat"]) == i}
        if set(chosen) != {"event", "sleep"} or chosen["event"]["work_sha256"] != chosen["sleep"]["work_sha256"]:
            raise ValueError("unmatched transport pair")
        a, b = float(chosen["sleep"]["batch_ms"]), float(chosen["event"]["batch_ms"])
        pairs.append(dict(repeat=i, sleep_ms=a, event_ms=b, reduction_pct=100 * (a - b) / a))
    write_csv(out / "transport_pairs.csv", pairs)
    (args.transport / "audit.json").write_text(json.dumps(dict(status="passed", runs=len(rows),
        receiver_matched_rpcs=matched, paired_identical_work=True, all_pairs_faster=all(r["reduction_pct"] > 0 for r in pairs)), indent=2))
    fig, ax = plt.subplots(figsize=(7, 5))
    for row in pairs:
        ax.plot([0, 1], [row["sleep_ms"] / 1000, row["event_ms"] / 1000], "o-", color="#4F7B70", alpha=.7)
    ax.set_xticks([0, 1], ["50-us sleep polling", "CQ event waiting"])
    ax.set(ylabel="Measured no-copy replay time (s)", title="Same binary, same RPC work: paired transport control")
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(.03, .02, "Five pairs on one synthetic workload; transport improvement, not a learned-model gain.", fontsize=9)
    fig.tight_layout(rect=(0, .06, 1, 1)); fig.savefig(out / "transport_pairs.png", dpi=180); plt.close(fig)
    comparisons = []
    for pilot in args.pilots:
        audit = json.loads((pilot / "audit.json").read_text())
        if audit["status"] != "passed": raise ValueError("unaudited model pilot")
        raw = read_csv(pilot / "summary.csv")
        table = read_csv(pilot / "plots/comparison.csv")
        baseline = {int(r["repetition"]): float(r["accounted_stage_total_ms"])
                    for r in raw if r["model"] == "recent-window"}
        label = pilot.parent.name
        fig, ax = plt.subplots(figsize=(11, 6))
        for row in table:
            name = row["model"]
            samples = [r for r in raw if r["model"] == name]
            changes = [100 * (baseline[int(r["repetition"])] - float(r["accounted_stage_total_ms"])) /
                       baseline[int(r["repetition"])] for r in samples]
            comparisons.append(dict(pilot=label, model=name, measured_runs=len(samples),
                actual_mean_ms=float(row["actual_rdma_batch_ms"]), actual_sd_ms=float(row["sample_sd_ms"]),
                offline_prediction_ms=float(row["offline_prediction_charge_ms"]),
                stage_accounted_mean_ms=float(row["accounted_stage_total_ms"]),
                paired_mean_change_vs_recent_pct=statistics.mean(changes),
                paired_min_change_vs_recent_pct=min(changes), paired_max_change_vs_recent_pct=max(changes),
                copies=float(row["copies"]), replica_gets=float(row["replica_gets"]),
                unserved_copies=float(row["unserved_copies"])))
        y = np.arange(len(table))
        means = [float(r["actual_rdma_batch_ms"]) / 1000 for r in table]
        ax.barh(y, means, xerr=[float(r["sample_sd_ms"]) / 1000 for r in table], capsize=4,
                color=["#777777" if r["model"] == "no-action" else "#447C71" if r["model"].startswith("survival") else "#5A7691" for r in table])
        for index, row in enumerate(table):
            times = [float(r["actual_rdma_batch_ms"]) / 1000 for r in raw if r["model"] == row["model"]]
            ax.scatter(times, [index] * len(times), color="#222222", s=15, zorder=3)
        ax.set_yticks(y, [r["model"] for r in table]); ax.invert_yaxis()
        ax.set(xlabel="Measured remote CRUD and replication time (s), mean +/- SD",
               title=label + ": identical requests and controller")
        ax.spines[["top", "right"]].set_visible(False)
        fig.text(.02, .02, "Three repeats of one synthetic trace; two VMs share one host. Neural forecasts are offline.\nInference-call costs and paired differences are saved separately; no universal SOTA claim.", fontsize=9)
        fig.tight_layout(rect=(0, .08, 1, 1)); fig.savefig(out / (label + ".png"), dpi=180); plt.close(fig)
    write_csv(out / "model_comparisons.csv", comparisons)
    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__": main()
