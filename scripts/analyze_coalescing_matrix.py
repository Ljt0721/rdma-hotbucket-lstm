"""Summarize paired timings without calling identical-work jitter a model win."""
import argparse
import json
from pathlib import Path
import statistics

from run_paper_baselines import sha256, write_csv
from run_remote_kv import read_csv
from analyze_shared_model_kv import rpc_work_signature


def summarize(root):
    settings = json.loads((root / "settings.json").read_text())
    if settings["status"] != "complete": raise ValueError("unfinished matrix")
    rows, inputs, decisions, rpcs = [], set(), 0, 0
    for name in settings["completed"]:
        folder = root / name
        audit = json.loads((folder / "audit.json").read_text())
        if audit["status"] != "passed": raise ValueError("unverified block")
        decisions += audit["controller_windows_independently_recomputed"]
        rpcs += audit["receiver_matched_rpcs"]
        variant = name.rsplit("-", 1)[1]
        for row in read_csv(folder / "summary.csv"):
            directory = folder / "runs" / f"repeat-{int(row['repetition']):02d}-{row['model']}"
            for field in ("operations", "rpc", "events", "decisions"):
                if sha256(directory / (field + ".csv")) != row[field + "_sha256"]: raise ValueError("changed evidence")
            inputs.add(row["workload_sha256"])
            decision_audit = json.loads((directory / "shared_rule_audit.json").read_text())
            events = read_csv(directory / "events.csv")
            unused = [r for r in events if decision_audit["reads_served_by_copy"][
                f"{r['window']}:{r['bucket']}:{r['target']}"] == 0]
            rows.append(dict(row, variant=variant, rpc_work_sha256=rpc_work_signature(directory),
                unused_copy_span_ms=sum(float(r["elapsed_ms"]) for r in unused), unused_copies=len(unused)))
    if len(inputs) != 1: raise ValueError("factorial arms used different requests")
    models = sorted({r["model"] for r in rows})
    expected = {(v, m, str(i)) for v in ("plain", "coalesced") for m in models for i in range(settings["repeat"])}
    observed = {(r["variant"], r["model"], r["repetition"]) for r in rows}
    if observed != expected or len(rows) != len(expected): raise ValueError("incomplete factorial")
    table, pairs, predictor_pairs = [], [], []
    index = {(r["variant"], r["model"], r["repetition"]): r for r in rows}
    for variant in ("plain", "coalesced"):
        for model in models:
            selected = [r for r in rows if r["variant"] == variant and r["model"] == model]
            actual = [float(r["actual_rdma_batch_ms"]) for r in selected]
            table.append(dict(variant=variant, model=model, runs=len(selected), actual_rdma_batch_ms=statistics.fmean(actual),
                sample_sd_ms=statistics.stdev(actual) if len(actual) > 1 else 0.,
                accounted_stage_total_ms=statistics.fmean(float(r["accounted_stage_total_ms"]) for r in selected),
                offline_prediction_charge_ms=statistics.fmean(float(r["offline_prediction_charge_ms"]) for r in selected),
                unused_copy_span_ms=statistics.fmean(r["unused_copy_span_ms"] for r in selected),
                unused_copy_span_pct_of_replay=statistics.fmean(100 * r["unused_copy_span_ms"] / float(r["actual_rdma_batch_ms"]) for r in selected),
                unused_copies=statistics.fmean(r["unused_copies"] for r in selected),
                **{k: statistics.fmean(int(r[k]) for r in selected) for k in
                   ("logical_gets", "backend_gets", "coalesced_gets", "rpc_calls", "copies", "replica_gets")}))
            for row in selected:
                baseline = index[variant, "recent-window", row["repetition"]]
                predictor_pairs.append(dict(variant=variant, model=model, repetition=row["repetition"],
                    accounted_change_vs_rw_pct=100 * (float(baseline["accounted_stage_total_ms"]) - float(row["accounted_stage_total_ms"])) / float(baseline["accounted_stage_total_ms"]),
                    same_network_work_as_rw=row["rpc_work_sha256"] == baseline["rpc_work_sha256"]))
    for model in models:
        for repeat in range(settings["repeat"]):
            plain, coalesced = [index[v, model, str(repeat)] for v in ("plain", "coalesced")]
            a, b = float(plain["accounted_stage_total_ms"]), float(coalesced["accounted_stage_total_ms"])
            pairs.append(dict(model=model, repetition=repeat, plain_ms=a, coalesced_ms=b,
                reduction_pct=100 * (a - b) / a,
                same_network_work=plain["rpc_work_sha256"] == coalesced["rpc_work_sha256"]))
    output = root / "aggregate"
    output.mkdir(exist_ok=True)
    write_csv(output / "comparison.csv", table)
    write_csv(output / "backend_pairs.csv", pairs)
    write_csv(output / "predictor_pairs.csv", predictor_pairs)
    result = dict(status="passed", runs=len(rows), receiver_matched_rpcs=rpcs,
        independently_recomputed_decisions=decisions, workload_sha256=inputs.pop(),
        scope="Descriptive local paired development study. Offline forecasts plus separately charged call time, shared-host Soft-RoCE; no live end-to-end AI, physical-RNIC or production-speedup claim.")
    (output / "audit.json").write_text(json.dumps(result, indent=2))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    labels = ["No action" if m == "no-action" else m for m in models]
    y = np.arange(len(models))
    for variant, delta, color in (("plain", -.18, "#616b72"), ("coalesced", .18, "#24785d")):
        ordered = [next(r for r in table if r["variant"] == variant and r["model"] == m) for m in models]
        axes[0].barh(y + delta, [r["actual_rdma_batch_ms"] / 1000 for r in ordered], .34,
            xerr=[r["sample_sd_ms"] / 1000 for r in ordered], color=color, label=variant)
        axes[1].barh(y + delta, [r["backend_gets"] for r in ordered], .34, color=color, label=variant)
    for ax in axes:
        ax.set_yticks(y, labels); ax.invert_yaxis(); ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_xlabel("Measured replay seconds (error bar: sample SD)")
    axes[1].set_xlabel("Actual remote GET RPCs")
    axes[0].legend()
    fig.suptitle("Same logical CRUD; predictor and backend compared separately")
    fig.text(.02, .015, f"{settings['repeat']} paired blocks; synthetic workload; shared-host VMs; offline prediction charged separately.\nPredictors emit identical network work in the duplicate-heavy study: their timing differences are NOT model gains.", fontsize=9)
    fig.tight_layout(rect=(0, .08, 1, .96))
    fig.savefig(output / "comparison.png", dpi=160); plt.close(fig)
    print(json.dumps(result, indent=2))
    print(json.dumps(table, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.input_dir)
