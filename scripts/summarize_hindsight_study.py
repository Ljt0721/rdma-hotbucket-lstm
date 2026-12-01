"""Report observed hindsight gains, without representing a greedy reference as a bound."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics

from run_hindsight_study import ROOT, POLICIES, read_csv, write_csv, digest


def summarize(root):
    settings = json.loads((root / "settings.json").read_text())
    if settings["status"] != "complete": raise ValueError("unfinished study")
    rows = read_csv(root / "summary.csv")
    groups = defaultdict(dict)
    checks = []
    for row in rows:
        trace, policy = row["trace_id"], row["policy"]
        if policy in groups[trace]: raise ValueError("duplicate trace-policy pair")
        groups[trace][policy] = row
        path = root / "runs" / trace / (policy + ".csv")
        if digest(path) != row["result_sha256"]: raise ValueError("changed output")
        audit = json.loads((path.parent / "audit.json").read_text())
        if audit["status"] != "passed": raise ValueError("unverified trace")
    expected = {j["trace_id"] for j in settings["inputs"]}
    if set(groups) != expected or any(set(g) != set(POLICIES) for g in groups.values()): raise ValueError("incomplete comparison")
    table = []
    for corpus in sorted({r["corpus"] for r in rows}):
        traces = [g for g in groups.values() if g["no-action"]["corpus"] == corpus]
        baseline = sum(float(g["recent-window"]["total_completion_ms"]) for g in traces)
        for policy in POLICIES:
            selected = [g[policy] for g in traces]
            total = sum(float(r["total_completion_ms"]) for r in selected)
            changes = [float(r["change_vs_recent_pct"]) for r in selected]
            table.append(dict(corpus=corpus, policy=policy, traces=len(traces), total_modeled_ms=total,
                weighted_change_vs_recent_pct=100 * (baseline - total) / baseline,
                paired_mean_change_pct=statistics.fmean(changes), median_change_pct=statistics.median(changes),
                min_change_pct=min(changes), max_change_pct=max(changes),
                wins=sum(x > 1e-7 for x in changes), losses=sum(x < -1e-7 for x in changes),
                copies=sum(int(r["copies"]) for r in selected),
                inference_charge_ms=sum(float(r["inference_charge_ms"]) for r in selected),
                diagnostic_search_ms=sum(float(r["diagnostic_search_ms"]) for r in selected)))
    historical = {"synthetic": ROOT / "results/model-comparison/prehot-confirmation-corrected-p50/summary.csv",
        "twitter": ROOT / "results/real-trace-utility-confirmation/unseen-long-frozen/summary.csv"}
    for corpus, path in historical.items():
        old = {(r["trace_id"], r["policy"]): r for r in read_csv(path)}
        for row in rows:
            if row["corpus"] != corpus or row["policy"] not in ("no-action", "recent-window", "lstm"): continue
            if corpus == "twitter" and settings.get("common_history", 0): continue
            previous = old[row["trace_id"], row["policy"]]
            delta = float(row["total_completion_ms"]) - float(previous["total_completion_ms"])
            checks.append(dict(corpus=corpus, trace_id=row["trace_id"], policy=row["policy"], historical_delta_ms=delta,
                same_copy_count=int(row["copies"]) == int(previous["copies"]),
                matches_historical_rounding=abs(delta) <= .0006))
    output = root / "aggregate"; output.mkdir(exist_ok=True)
    write_csv(output / "comparison.csv", table)
    if checks: write_csv(output / "historical_checks.csv", checks)
    diagnostic = dict(status="passed", traces=len(groups), policy_replays=len(rows),
        historical_checks=len(checks), historical_same_copy_count=all(r["same_copy_count"] for r in checks) if checks else None,
        historical_time_matches_rounding=all(r["matches_historical_rounding"] for r in checks) if checks else None,
        scope="Observed greedy local-reference gains in an already-inspected mathematical simulator, NOT a global optimum, prediction attainability guarantee or physical RDMA speedup.")
    (output / "audit.json").write_text(json.dumps(diagnostic, indent=2))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    corpora = sorted({r["corpus"] for r in table})
    fig, axes = plt.subplots(1, len(corpora), figsize=(12, 5), squeeze=False)
    names = {"no-action": "No copy", "recent-window": "Recent-window", "lstm": "Frozen LSTM",
        "hindsight-rw-candidate": "Hindsight: RW candidate", "hindsight-all-buckets": "Hindsight: all buckets"}
    for ax, corpus in zip(axes[0], corpora):
        selected = [r for r in table if r["corpus"] == corpus]
        ax.barh(np.arange(len(selected)), [r["total_modeled_ms"] / 1000 for r in selected],
            color=["#747d85", "#366c8b", "#427d63", "#a2723c", "#9f4545"])
        ax.set_yticks(np.arange(len(selected)), [names[r["policy"]] for r in selected]); ax.invert_yaxis()
        ax.set_title(f"{corpus}: {selected[0]['traces']} previously inspected traces")
        ax.set_xlabel("Sum of modeled completion seconds")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Finite-horizon hindsight diagnostics (not theoretical upper bounds)")
    fig.text(.02, .015, "Legacy simulator: writes update all replicas. Offline hindsight search cost is excluded and reported separately.\nSame workload per policy; no VM timing, online inference or new final-test claim.", fontsize=9)
    fig.tight_layout(rect=(0, .08, 1, .94)); fig.savefig(output / "comparison.png", dpi=170); plt.close(fig)
    print(json.dumps(diagnostic, indent=2)); print(json.dumps(table, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    summarize(parser.parse_args().input_dir.resolve())
