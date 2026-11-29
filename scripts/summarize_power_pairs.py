"""Report the completed Windows power-plan diagnostic without reopening raw RPC logs."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from decimal import Decimal
import hashlib
import io
from itertools import product
import json
from pathlib import Path
import re
import statistics


DEFAULT_INPUT = Path(__file__).resolve().parents[1] / "results/controller-study-2026-11-29/power-pairs"
SCHEMES = {"original": "64a64f24-65b9-4b56-befd-5ec1eaced9b3",
           "performance": "27fa6203-3987-4dcc-918d-748559d549ec"}
HOSTS = ("rdma-memory", "rdma-client")
MODELS = ("no-action", "recent-window", "survival-lstm")
REPEATS = range(3)
REPLAY = "actual_rdma_batch_ms"
FORECAST = "offline_prediction_charge_ms"
ACCOUNTED = "accounted_stage_total_ms"
AUDIT_COUNTS = ("runs", "receiver_matched_rpcs", "controller_windows_independently_recomputed")


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Inputs:
    def __init__(self, directory):
        self.directory, self.hashes = directory, {}

    def text(self, name):
        raw = (self.directory / name).read_bytes()
        self.hashes[name] = hashlib.sha256(raw).hexdigest()
        return raw.decode("utf-8-sig")

    def json(self, name):
        return json.loads(self.text(name))

    def csv(self, name):
        return list(csv.DictReader(io.StringIO(self.text(name))))


def validate_hash(value, label):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value), f"{label}: invalid SHA-256")
    return value


def binary_hashes(settings, label):
    path = settings["remote_root"] + "/build/hotbucket_rdma_kv"
    found = {}
    for host in HOSTS:
        lines = [line.split(maxsplit=1) for line in settings[host].splitlines()]
        hashes = [parts[0] for parts in lines if len(parts) == 2 and parts[1].lstrip("*") == path]
        require(len(hashes) == 1, f"{label}: missing or ambiguous binary hash on {host}")
        found[host] = validate_hash(hashes[0], f"{label}/{host}")
    return found


def decimal(value):
    result = Decimal(str(value))
    require(result.is_finite(), f"nonfinite measurement: {value!r}")
    return result


def read_arm(inputs, block, condition, order):
    label = f"block-{block:02d}-{condition}"
    settings = inputs.json(f"{label}/settings.json")
    require(settings["status"] == "complete" and settings["repeat"] == 1
            and settings["repetition_offset"] == block and settings["cq_wait"] == "event"
            and Counter(settings["models"]) == Counter(MODELS[1:]),
            f"{label}: unexpected replay settings")
    plan = inputs.json(f"{label}/inputs/plan.json")
    require(plan == settings["plan"], f"{label}: replay plan differs from frozen input")
    plan_hash = inputs.hashes[f"{label}/inputs/plan.json"]
    workload_hash = validate_hash(plan["workload_sha256"], f"{label}/workload")
    binaries = binary_hashes(settings, label)

    audit = inputs.json(f"{label}/audit.json")
    require(audit["status"] == "passed" and audit["same_rule_parameters"] is True
            and audit["runs"] == audit["models_plus_control"] == len(MODELS),
            f"{label}: replay audit not passed or wrong run count")
    rows = inputs.csv(f"{label}/summary.csv")
    require(Counter((int(row["repetition"]), row["model"]) for row in rows) ==
            Counter(product([block], MODELS)), f"{label}: missing, extra, or duplicate replay rows")
    require(audit["receiver_matched_rpcs"] == sum(int(row["rpc_calls"]) for row in rows),
            f"{label}: audit RPC count disagrees with replay summary")

    members = {}
    for group in inputs.json(f"{label}/rpc_work_equivalence.json")["groups"]:
        signature = validate_hash(group["rpc_work_sha256"], f"{label}/RPC work")
        for member in group["members"]:
            model = member["model"]
            require(int(member["repetition"]) == block and model in MODELS and model not in members,
                    f"{label}: invalid or duplicate RPC work member")
            members[model] = signature, decimal(member[REPLAY])
    require(members.keys() == set(MODELS), f"{label}: incomplete RPC work audit")

    runs = {}
    for run_order, row in enumerate(rows, 1):
        model = row["model"]
        replay, forecast, accounted = (decimal(row[field]) for field in (REPLAY, FORECAST, ACCOUNTED))
        signature, audited_replay = members[model]
        require(row["audit_passed"] == "True" and row["workload_sha256"] == workload_hash
                and replay == audited_replay and replay > 0 and forecast >= 0
                and abs(replay + forecast - accounted) <= Decimal(".001"),
                f"{label}/{model}: workload, run audit, or timing disagreement")
        forecast_hash = ""
        if model == "no-action":
            require(forecast == 0 and int(row["copies"]) == 0 and int(row["replica_gets"]) == 0,
                    f"{label}: no-action control performed forecast or replica work")
        else:
            metadata = inputs.json(f"{label}/inputs/predictions/{model}/metadata.json")
            require(metadata["status"] == "complete" and metadata["plan_sha256"] == plan_hash
                    and abs(decimal(metadata["total_prediction_ms"]) - forecast) <= Decimal(".001"),
                    f"{label}/{model}: forecast metadata disagrees with run")
            forecast_hash = validate_hash(metadata["forecasts_sha256"], f"{label}/{model}/forecast")
        runs[model] = dict(
            block=block, power_condition=condition, power_scheme=SCHEMES[condition],
            condition_order=order, run_order=run_order, **row,
            forecast_sha256=forecast_hash, rpc_work_sha256=signature,
            memory_binary_sha256=binaries["rdma-memory"], client_binary_sha256=binaries["rdma-client"],
        )
    audit_counts = dict(block=block, power_condition=condition, **{field: audit[field] for field in AUDIT_COUNTS})
    return runs, audit_counts, plan_hash, binaries


def read_study(inputs):
    settings = inputs.json("settings.json")
    require(settings["status"] == "complete" and settings.get("restored") is True,
            "power study must be complete and the original Windows plan verified restored")
    require(settings["repeat"] == len(REPEATS) and all(settings[f"{key}_scheme"] == value
                for key, value in SCHEMES.items()), "unexpected repetition count or power schemes")
    orders = settings["orders"]
    require(len(orders) == len(REPEATS) and all(Counter(order) == Counter(SCHEMES.keys()) for order in orders),
            "each block must contain both power conditions exactly once")
    expected = [f"block-{block:02d}-{condition}" for block, order in enumerate(orders) for condition in order]
    require(Counter(settings["completed"]) == Counter(expected), "missing, extra, or duplicate completed arms")

    runs, audits = {}, []
    reference = None
    for block, order in enumerate(orders):
        for position, condition in enumerate(order, 1):
            models, audit, plan_hash, binaries = read_arm(inputs, block, condition, position)
            identity = plan_hash, binaries
            require(reference is None or reference == identity,
                    f"block {block}/{condition}: frozen plan or remote binary changed across arms")
            reference = identity
            runs.update({(block, condition, model): row for model, row in models.items()})
            audits.append(audit)
    require(len(runs) == 18, "expected 18 individually audited replay runs")
    return settings, runs, audits


def build_pairs(runs):
    pairs = []
    for block, model in product(REPEATS, MODELS):
        original, performance = (runs[block, condition, model] for condition in SCHEMES)
        matched = ("workload_sha256", "forecast_sha256", "rpc_work_sha256", "rpc_calls",
                   "memory_binary_sha256", "client_binary_sha256")
        for field in matched:
            require(original[field] == performance[field], f"block {block}/{model}: different {field}")
        charge = decimal(original[FORECAST])
        require(charge == decimal(performance[FORECAST]), f"block {block}/{model}: different offline forecast charge")
        before, after = decimal(original[REPLAY]), decimal(performance[REPLAY])
        pairs.append(dict(
            block=block, model=model, first_condition=min((original, performance),
                    key=lambda row: row["condition_order"])["power_condition"],
            original_replay_ms=before, performance_replay_ms=after,
            replay_saved_ms=before - after, replay_reduction_pct=100 * (before - after) / before,
            offline_prediction_charge_ms=charge, identical_rpc_work=True,
            **{field: original[field] for field in matched},
        ))
    return pairs


def summarize_pairs(pairs):
    results = []
    for model in MODELS:
        samples = [row for row in pairs if row["model"] == model]
        row = dict(model=model, paired_blocks=len(samples), identical_rpc_work_pairs=len(samples))
        for field in ("original_replay_ms", "performance_replay_ms", "replay_saved_ms",
                      "replay_reduction_pct", FORECAST):
            values = [float(sample[field]) for sample in samples]
            row.update({f"{field}_mean": statistics.fmean(values), f"{field}_sd": statistics.stdev(values),
                        f"{field}_min": min(values), f"{field}_max": max(values)})
        results.append(row)
    return results


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def plot_pairs(plt, path, pairs):
    colors = ("#236c71", "#965627", "#465d89")
    fig, axes = plt.subplots(1, len(MODELS), figsize=(11, 4.6), sharey=True)
    for ax, model in zip(axes, MODELS):
        for row in pairs:
            if row["model"] != model:
                continue
            block = row["block"]
            times = [float(row[field]) / 1000 for field in ("original_replay_ms", "performance_replay_ms")]
            ax.plot([0, 1], times, "o-", color=colors[block], linewidth=1.35, markersize=5,
                    label=f"Block {block + 1}")
        ax.set_xticks([0, 1], ["Silent", "Performance"])
        ax.set_xlim(-.35, 1.35)
        ax.set_title(model, loc="left", fontweight="bold")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dde3e9")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Measured VM replay (s)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .095), ncol=3, frameon=False)
    fig.suptitle("Windows power-plan diagnostic: three matched blocks", fontsize=14, fontweight="bold")
    fig.text(.03, .025, "Each line is one block of identical RPC work. Frozen offline forecast charges are excluded.",
             fontsize=9, color="#404952")
    fig.tight_layout(rect=(0, .17, 1, .91))
    fig.savefig(path, dpi=150)
    plt.close(fig)


SCOPE = """# Windows Power-Plan Diagnostic

Measured VM replay under two Windows host power plans, Silent and Performance,
on one frozen synthetic development workload. All nine pairs match RPC work,
frozen forecast files and charges, and the executable hash on each VM. The
manifest records that the original plan was restored. The report did not query
or change the host power plan.

Positive replay savings or reduction means Performance took less measured time.
The three paired observations per model describe local run variability; the
reported SD is the sample SD. Equal RPC work means these differences are not
algorithmic replication gains. Offline forecast charges are separate bookkeeping,
not measurements under either power plan. This is not a GPU training, GPU or
online inference, OEM fan/TGP, or physical-RNIC benchmark.
"""


def summarize(input_dir, output_dir):
    inputs = Inputs(input_dir)
    settings, runs, audits = read_study(inputs)
    pairs = build_pairs(runs)
    summaries = summarize_pairs(pairs)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=False)
    for name, rows in (("all-runs", list(runs.values())), ("paired-runs", pairs),
                       ("paired-model-summary", summaries), ("block-audit-counts", audits)):
        write_csv(output_dir / f"{name}.csv", rows)
    write_json(output_dir / "audit-totals.json", {
        "status": "passed", "restored": settings["restored"], "schemes": SCHEMES, "pairs": len(pairs),
        **{field: sum(row[field] for row in audits) for field in AUDIT_COUNTS},
        "by_condition": {condition: {field: sum(row[field] for row in audits if row["power_condition"] == condition)
                                     for field in AUDIT_COUNTS} for condition in SCHEMES},
    })
    write_json(output_dir / "source-hashes.json", {
        "summarizer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "power_runner_sha256": settings["source_sha256"], "input_sha256": inputs.hashes,
    })
    (output_dir / "README.md").write_text(SCOPE, encoding="utf-8")
    plot_pairs(plt, output_dir / "paired-replay.png", pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, help="new output directory (default: sibling power-summary)")
    args = parser.parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = (args.output_dir or input_dir.with_name("power-summary")).resolve()
    summarize(input_dir, output_dir)
    print(f"Summarized 18 audited runs and 9 identical-work pairs in {output_dir}")


if __name__ == "__main__":
    main()
