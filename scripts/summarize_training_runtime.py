"""Summarize hardware timings separately from common-truth forecast quality."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from ml.screen_forecasters import write_json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    out = root / "plots"
    out.mkdir(exist_ok=False)
    timing = pd.concat([pd.read_csv(root / cohort / "timings.csv").assign(cohort=cohort)
                        for cohort in ("benchmark", "benchmark-verified")])
    summary = timing.groupby(["cohort", "kind", "runtime"]).wall_ms.agg(["mean", "std", "count"])
    summary.to_csv(out / "timing-summary.csv")
    changes = []
    for (cohort, kind), frame in timing.groupby(["cohort", "kind"]):
        pivot = frame.pivot(index="repeat", columns="runtime", values="wall_ms")
        for name in ("cuda-resident", "cuda-fused", "cpu-1", "cpu-4"):
            reduction = 100 * (1 - pivot[name] / pivot["cuda-streamed"])
            changes.append(dict(cohort=cohort, kind=kind, runtime=name,
                mean_paired_time_reduction_pct=float(reduction.mean()),
                min_paired_reduction_pct=float(reduction.min()), max_paired_reduction_pct=float(reduction.max()),
                aggregate_mean_time_reduction_pct=float(100 * (1 - pivot[name].mean() / pivot["cuda-streamed"].mean()))))
    pd.DataFrame(changes).to_csv(out / "paired-time-changes.csv", index=False)
    names = ["cpu-1", "cpu-4", "cuda-streamed", "cuda-resident", "cuda-fused"]
    labels = ["CPU / 1 thread", "CPU / 4 threads", "CUDA / streamed", "CUDA / resident", "CUDA / fused"]
    colors = ["#777777", "#3c8d68", "#3478a6", "#a47a35", "#b24757"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True)
    for ax, kind in zip(axes, ("lstm", "gru", "mlp")):
        frame = timing[(timing.cohort == "benchmark-verified") & (timing.kind == kind)]
        values = [frame[frame.runtime == name].wall_ms.to_numpy() / 1000 for name in names]
        ax.bar(np.arange(5), [v.mean() for v in values], yerr=[v.std(ddof=1) for v in values],
               color=colors, capsize=4, alpha=.8)
        for index, value in enumerate(values):
            ax.scatter(index + np.linspace(-.10, .10, len(value)), value, color="black", s=17, zorder=3)
        ax.set_xticks(np.arange(5), labels, rotation=40, ha="right", fontsize=9)
        ax.set_title(kind.upper())
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Training-loop wall time (seconds)")
    fig.suptitle("Same 12 epochs / 576 updates; three repeats per configuration", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(out / "training-runtime.png", dpi=180)
    plt.close(fig)
    quality = pd.read_csv(root / "label-comparison/common-truth-metrics.csv")
    quality["family"] = quality.model.str.replace(r"-seed\d+$", "", regex=True)
    quality.groupby(["cohort", "domain", "family"]).usable_reads_wape_pct.agg(["mean", "std", "count"]).to_csv(out / "quality-summary.csv")
    write_json(out / "scope.json", dict(timing="Both rounds retained. Verified round has startup snapshots and usable profiler traces. First round trace export failed on a Unicode path, but its timing tables exist. No cherry-picked repeated timings.",
        quality="Common ordered-label truth, development splits. Across-seed variation is not uncertainty across independent workloads. Not measured distributed completion time."))


if __name__ == "__main__": main()
