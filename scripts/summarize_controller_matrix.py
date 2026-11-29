"""Summarize the completed controller study using small, audited artifacts only."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
from itertools import product
import json
import math
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
ROUTE_MODELS = ("no-action", "recent-window", "write-aware-ewma", "survival-lstm")
LAYOUT_MODELS = ("no-action", "recent-window", "ewma", "write-aware-ewma", "survival-lstm", "survival-gru")
VARIANTS = {"route-legacy": ROUTE_MODELS, "route-fixed": ROUTE_MODELS,
            "layout-20": LAYOUT_MODELS, "layout-80": LAYOUT_MODELS}
REPEATS = range(3)
TIMES = ("actual_rdma_batch_ms", "offline_prediction_charge_ms", "accounted_stage_total_ms")
AUDIT_COUNTS = ("runs", "receiver_matched_rpcs", "controller_windows_independently_recomputed")


class Inputs:
    def __init__(self, root):
        self.root, self.hashes = root, {}

    def read(self, name):
        raw = (self.root / name).read_bytes()
        self.hashes[name] = hashlib.sha256(raw).hexdigest()
        return raw.decode("utf-8-sig")

    def json(self, name):
        return json.loads(self.read(name))

    def csv(self, name):
        return list(csv.DictReader(io.StringIO(self.read(name))))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def numeric(value):
    result = float(value)
    require(math.isfinite(result), f"nonfinite value: {value!r}")
    return result


def unique_index(rows, key, expected, label):
    index = {}
    for row in rows:
        index_key = key(row)
        require(index_key not in index, f"{label}: duplicate {index_key!r}")
        index[index_key] = row
    require(index.keys() == set(expected), f"{label}: missing or unexpected entries")
    return index


def same_time(left, right):
    return math.isclose(numeric(left), numeric(right), rel_tol=0, abs_tol=.001)


def read_matrix(inputs):
    settings = inputs.json("vm-matrix/settings.json")
    require(settings["status"] == "complete", "controller matrix is not complete")
    require(settings["repeat"] == len(REPEATS), "expected three matrix repeats")
    orders = settings["orders"]
    require(len(orders) == len(REPEATS) and all(Counter(order) == Counter(VARIANTS.keys()) for order in orders),
            "each matrix block must contain all four variants once")
    expected_blocks = {f"block-{repeat:02d}-{variant}" for repeat, variant in product(REPEATS, VARIANTS)}
    require(Counter(settings["completed"]) == Counter(expected_blocks), "incomplete or duplicate matrix blocks")

    runs, audits = {}, []
    for repeat, variant in product(REPEATS, VARIANTS):
        models = VARIANTS[variant]
        block = f"block-{repeat:02d}-{variant}"
        prefix = f"vm-matrix/{block}"
        raw = unique_index(inputs.csv(f"{prefix}/summary.csv"), lambda r: r["model"], models, block)
        comparisons = unique_index(inputs.csv(f"{prefix}/plots/comparison.csv"),
                                   lambda r: r["model"], models, f"{block} comparison")
        audit = inputs.json(f"{prefix}/audit.json")
        require(audit["status"] == "passed" and audit["same_rule_parameters"], f"{block}: audit not passed")
        require(audit["runs"] == audit["models_plus_control"] == len(models), f"{block}: audit run count differs")
        require(audit["receiver_matched_rpcs"] == sum(int(r["rpc_calls"]) for r in raw.values()),
                f"{block}: audit RPC count differs")
        audits.append(dict(block=repeat, variant=variant, **{field: audit[field] for field in AUDIT_COUNTS}))
        groups = inputs.json(f"{prefix}/rpc_work_equivalence.json")["groups"]
        member_rows = [dict(member, rpc_work_sha256=group["rpc_work_sha256"])
                       for group in groups for member in group["members"]]
        signatures = unique_index(member_rows, lambda r: (int(r["repetition"]), r["model"]),
                                  product([repeat], models), f"{block} RPC work")
        for model in models:
            source, comparison = raw[model], comparisons[model]
            require(int(source["repetition"]) == repeat and source["audit_passed"] == "True",
                    f"{block}/{model}: invalid repetition or run audit")
            signature = signatures[repeat, model]
            require(int(comparison["runs"]) == 1 and comparison["rpc_work_sha256"] == signature["rpc_work_sha256"]
                    and same_time(source[TIMES[0]], signature[TIMES[0]]),
                    f"{block}/{model}: RPC work disagrees with run")
            replay, forecast, accounted = (numeric(source[field]) for field in TIMES)
            require(replay > 0 and forecast >= 0 and same_time(replay + forecast, accounted)
                    and (model != "no-action" or forecast == 0),
                    f"{block}/{model}: invalid time accounting")
            require(all(same_time(source[field], comparison[field]) for field in (*TIMES, "copies", "replica_gets")),
                    f"{block}/{model}: comparison disagrees with run")
            unserved = int(numeric(comparison["unserved_copies"]))
            require(0 <= unserved <= int(source["copies"]), f"{block}/{model}: invalid unserved-copy count")
            runs[repeat, variant, model] = dict(
                block=repeat, variant=variant, variant_order=orders[repeat].index(variant) + 1,
                run_order=list(raw).index(model) + 1, **source,
                rpc_work_sha256=signature["rpc_work_sha256"], unserved_copies=unserved,
                **{field: numeric(comparison[field]) for field in
                   ("common_no_copy_prefix_rpc_envelope_ms", "post_prefix_rpc_envelope_ms")},
            )

    for lhs, rhs in (("route-legacy", "route-fixed"), ("layout-20", "layout-80")):
        hashes = {row["workload_sha256"] for row in runs.values() if row["variant"] in (lhs, rhs)}
        require(len(hashes) == 1 and all(hashes), f"{lhs}/{rhs}: workload hashes do not match")
    counts = Counter(r["rpc_work_sha256"] for r in runs.values())
    for row in runs.values():
        row["identical_rpc_work_runs_including_self"] = counts[row["rpc_work_sha256"]]
    return settings, runs, audits


def stats(values, field):
    return {f"{field}_mean": statistics.fmean(values), f"{field}_min": min(values), f"{field}_max": max(values),
            f"{field}_sd": statistics.stdev(values) if len(values) > 1 else None}


def aggregate(rows, fields):
    return {key: value for field in fields for key, value in stats([numeric(r[field]) for r in rows], field).items()}


def pair(kind, baseline, trial):
    identical = baseline["rpc_work_sha256"] == trial["rpc_work_sha256"]
    row = dict(
        comparison=kind, block=trial["block"], variant=trial["variant"], model=trial["model"],
        baseline_variant=baseline["variant"], baseline_model=baseline["model"],
        identical_rpc_work=identical,
        attribution="identical RPC work; no replication-work gain" if identical else "RPC work differs; timing is descriptive",
        baseline_rpc_work_sha256=baseline["rpc_work_sha256"], rpc_work_sha256=trial["rpc_work_sha256"],
    )
    for field in (*TIMES, "copies", "replica_gets", "unserved_copies"):
        row[f"baseline_{field}"] = numeric(baseline[field])
        row[field] = numeric(trial[field])
    for metric, field in (("replay", TIMES[0]), ("accounted", TIMES[2])):
        saved = row[f"baseline_{field}"] - row[field]
        row[f"{metric}_saved_ms"] = saved
        row[f"{metric}_reduction_pct"] = 100 * saved / row[f"baseline_{field}"]
    row["extra_offline_forecast_ms"] = row[TIMES[1]] - row[f"baseline_{TIMES[1]}"]
    return row


def matrix_tables(runs):
    means, within, across = [], [], []
    fields = (*TIMES, "copies", "replica_gets", "unserved_copies", "rpc_calls")
    for variant, models in VARIANTS.items():
        for model in models:
            samples = [runs[repeat, variant, model] for repeat in REPEATS]
            means.append(dict(variant=variant, model=model, runs=len(samples),
                              distinct_rpc_signatures=len({r["rpc_work_sha256"] for r in samples}),
                              **aggregate(samples, fields)))
            for baseline in ("no-action", "recent-window"):
                if model != baseline:
                    within.extend(pair(f"vs-{baseline}", runs[r["block"], variant, baseline], r) for r in samples)
    for lhs, rhs in (("route-legacy", "route-fixed"), ("layout-20", "layout-80")):
        for model in VARIANTS[rhs]:
            if model in VARIANTS[lhs]:
                across.extend(pair(f"{lhs}-to-{rhs}", runs[repeat, lhs, model], runs[repeat, rhs, model])
                              for repeat in REPEATS)
    groups = {}
    keys = ("comparison", "baseline_variant", "baseline_model", "variant", "model")
    for row in within + across:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    paired = [dict(
        zip(keys, key), pairs=len(rows), identical_rpc_work_pairs=sum(r["identical_rpc_work"] for r in rows),
        **aggregate(rows, ("replay_saved_ms", "replay_reduction_pct", "accounted_saved_ms",
                           "accounted_reduction_pct", "extra_offline_forecast_ms")),
    ) for key, rows in groups.items()]
    return means, within, across, paired


def read_snapshots(inputs):
    settings = inputs.json("snapshot-pairs/settings.json")
    require(settings["status"] == "complete", "snapshot benchmark is not complete")
    raw = inputs.csv("snapshot-pairs/measurements.csv")
    buckets, repeats, versions = (64, 1024), range(settings["repeat"]), ("scan", "indexed")
    require(len(repeats) > 1, "snapshot benchmark needs repeated pairs")
    index = unique_index(raw, lambda r: (int(r["buckets"]), int(r["repetition"]), r["version"]),
                         product(buckets, repeats, versions), "snapshot benchmark")
    means, pairs, effects = [], [], []
    for size in buckets:
        for repeat in repeats:
            scan, indexed = (index[size, repeat, version] for version in versions)
            require(all(scan[k] == indexed[k] for k in ("entities", "snapshots", "records", "key_sum"))
                    and int(scan["entities"]) == settings["entities"] and int(scan["snapshots"]) == settings["snapshots"],
                    f"snapshot workloads differ at {size}/{repeat}")
            create, build = numeric(scan["create_ms"]), numeric(indexed["create_ms"])
            snap, lookup = numeric(scan["snapshot_ms"]), numeric(indexed["snapshot_ms"])
            require(min(create, build, snap, lookup) > 0, "invalid snapshot benchmark timing")
            pairs.append(dict(
                buckets=size, repetition=repeat, scan_create_ms=create, indexed_create_ms=build,
                scan_snapshot_ms=snap, indexed_snapshot_ms=lookup, creation_overhead_ms=build - create,
                creation_overhead_pct=100 * (build - create) / create,
                snapshot_saved_ms=snap - lookup, snapshot_reduction_pct=100 * (snap - lookup) / snap,
            ))
        for version in versions:
            samples = [index[size, repeat, version] for repeat in repeats]
            means.append(dict(buckets=size, version=version, runs=len(samples), entities=settings["entities"],
                              snapshots=settings["snapshots"], **aggregate(samples, ("create_ms", "snapshot_ms"))))
        effects.append(dict(buckets=size, pairs=len(repeats), **aggregate([r for r in pairs if r["buckets"] == size],
                            ("creation_overhead_ms", "creation_overhead_pct", "snapshot_saved_ms",
                             "snapshot_reduction_pct"))))
    return settings, means, pairs, effects


def read_utility(inputs):
    settings = inputs.json("utility-screen/settings.json")
    require(settings["status"] == "complete", "utility screen is not complete")
    configs = {r["model_id"]: r for r in settings["configs"] if r["frozen_for_validation"]}
    costs, domains = settings["costs"], ("public", "synthetic")
    require(configs and costs and len(set(costs)) == len(costs), "invalid utility screen design")
    scores = unique_index(inputs.csv("utility-screen/validation-scores.csv"),
                          lambda r: (r["model_id"], r["domain"], int(r["cost"])),
                          product(configs, domains, costs), "utility screen")
    rows, summary = [], []
    for domain, model in product(domains, configs):
        suite = []
        for cost in costs:
            score = scores[model, domain, cost]
            regret = numeric(score["oracle_regret_read_equivalents"])
            oracle = numeric(score["oracle_gain_read_equivalents"])
            config = configs[model]
            suite.append(dict(
                **score, regime=config["regime"], family=config["family"],
                normalized_regret=regret / max(1, oracle),
            ))
        rows.extend(suite)
        summary.append(dict(domain=domain, model_id=model, regime=config["regime"], family=config["family"],
                            costs=len(costs), **aggregate(suite, ("normalized_regret", "net_saved_read_equivalents"))))
    return settings, rows, summary


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def finish_figure(plt, fig, path, title, note):
    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.text(.03, .02, note, fontsize=9, color="#404952")
    fig.tight_layout(rect=(0, .055, 1, .94))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def style_axis(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dde3e9", linewidth=.7)
    ax.spines[["top", "right"]].set_visible(False)


def draw_samples(ax, labels, series, color):
    for index, values in enumerate(series):
        positions = [index + (i - (len(values) - 1) / 2) * .10 for i in range(len(values))]
        ax.scatter(values, positions, color=color, s=21, alpha=.8, zorder=3)
        ax.errorbar(statistics.fmean(values), index, xerr=statistics.stdev(values), fmt="D",
                    color="#26343e", markersize=3.5, capsize=3, linewidth=1.1, zorder=2)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - .45, -.55)
    style_axis(ax)


def matrix_plot(plt, out, runs):
    fig, axes = plt.subplots(4, 2, figsize=(12, 12), sharex="col", gridspec_kw={"width_ratios": [1.5, 1]})
    for (variant, models), row in zip(VARIANTS.items(), axes):
        for ax, field, scale, color in zip(row, TIMES[:2], (1000, 1), ("#236c71", "#a05a2c")):
            series = [[numeric(runs[repeat, variant, model][field]) / scale for repeat in REPEATS] for model in models]
            draw_samples(ax, models, series, color)
        row[0].set_title(variant, loc="left", fontweight="bold")
    axes[-1, 0].set_xlabel("Measured replay (s)")
    axes[-1, 1].set_xlabel("Offline forecast (ms)")
    finish_figure(plt, fig, out / "matrix-timings.png", "Replay and offline forecast by variant",
                  "Dots: all three blocks. Diamonds and bars: mean and sample SD. Offline forecast is not VM inference.")


def paired_plot(plt, out, panels, filename, title, within):
    fig, axes = plt.subplots(1 if len(panels) == 2 else 2, 2, figsize=(13, 5 if len(panels) == 2 else 8),
                             sharex=True, squeeze=False)
    for ax, (name, rows) in zip(axes.flat, panels):
        models = list(dict.fromkeys(row["model"] for row in rows))
        for row in rows:
            index = models.index(row["model"])
            recent = within and row["baseline_model"] == "recent-window"
            color = "#9b5529" if recent else "#236c71"
            offset = (.14 if recent else -.14) if within else 0
            ax.scatter(row["replay_reduction_pct"], index + offset + (row["block"] - 1) * .09, s=25,
                       facecolors="none" if row["identical_rpc_work"] else color, edgecolors=color, zorder=3)
        ax.axvline(0, color="#55636d", linewidth=1)
        ax.set_yticks(range(len(models)), models)
        ax.set_ylim(len(models) - .55, -.55)
        ax.set_title(name, loc="left", fontweight="bold")
        style_axis(ax)
    for ax in axes[-1]:
        ax.set_xlabel("Paired replay reduction (%)  |  positive is faster")
    note = "Hollow points: identical recorded RPC work. Each point is one block."
    if within:
        note += "  Teal: vs no action. Brown: vs Recent-window."
    finish_figure(plt, fig, out / filename, title, note)


def snapshot_plot(plt, out, pairs):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex="col")
    for size, row in zip((64, 1024), axes):
        samples = [p for p in pairs if p["buckets"] == size]
        for ax, phase in zip(row, ("create", "snapshot")):
            draw_samples(ax, ["scan", "indexed"], [[p[f"{name}_{phase}_ms"] for p in samples]
                         for name in ("scan", "indexed")], "#236c71")
        row[0].set_title(f"{size:,} buckets", loc="left", fontweight="bold")
    axes[-1, 0].set_xlabel("Creation time (ms)")
    axes[-1, 1].set_xlabel("Snapshot time for all lookups (ms)")
    axes[-1, 1].set_xscale("log")
    finish_figure(plt, fig, out / "snapshot-timings.png", "In-memory snapshot benchmark",
                  "Dots: all repeats. Diamonds and bars: mean and sample SD. CPU only; no RDMA transfer.")


def utility_plot(plt, out, rows, costs):
    models = list(dict.fromkeys(row["model_id"] for row in rows))
    scores = {(r["domain"], r["model_id"], int(r["cost"])): r["normalized_regret"] for r in rows}
    maximum = max(math.log1p(x) for x in scores.values()) or 1
    fig, axes = plt.subplots(1, 2, figsize=(12, max(5, len(models) * .33 + 2)), sharey=True)
    for ax, domain in zip(axes, ("public", "synthetic")):
        panel = [[scores[domain, model, cost] for cost in costs] for model in models]
        ax.imshow([[math.log1p(x) for x in row] for row in panel], origin="upper",
                  aspect="auto", cmap="Blues", vmin=0, vmax=maximum)
        for y, row in enumerate(panel):
            for x, value in enumerate(row):
                ax.text(x, y, f"{value:.2g}", ha="center", va="center", fontsize=9,
                        color="white" if math.log1p(value) > .60 * maximum else "#172832")
        ax.set_xticks(range(len(costs)), costs)
        ax.set_yticks(range(len(models)), [name.replace("__", " / ") for name in models])
        ax.set_title(domain.title())
        ax.set_xlabel("Copy cost (read equivalents)")
    finish_figure(plt, fig, out / "utility-validation.png", "Normalized regret at every validation cost",
                  "Lower is better. Cell text is regret / max(1, oracle gain); shading is log-scaled. Development proxy only.")


SCOPE = """# Controller Study Summary

- **Matrix:** three randomized blocks of fixed, synthetic development workloads on shared-host Soft-RoCE.
  These repeats describe local variability, not independent traces, production performance, physical-RNIC
  scaling, or a stable model ranking. Both 20/80 layouts preserve primary homes with five nodes and
  identical input bytes. The granularity workload deliberately introduces coarse-only write collisions;
  layout changes therefore include gate eligibility, replica lifetime, and snapshot size.
  The common copy-cost heuristic was not calibrated separately by snapshot size. Demand and
  lifetime-eligible forecasts use different targets, so this is a comparison of full policies.
- **Time accounting:** replay is measured. Forecast time is measured offline and reported separately.
  Their sum is stage accounting, not measured online inference. Positive paired savings or reduction
  means the trial was faster than its paired reference. Positive extra forecast time or creation
  overhead means the trial took longer for that phase. SD is the sample SD.
- **RPC work:** identical signatures cannot establish a replication-work gain. Different signatures
  are not evidence of a gain either. The signature includes bucket IDs and does not ignore rehashing,
  so a difference across layouts does not by itself imply a different CRUD stream. No raw RPC logs
  were reopened; audit totals are carried forward from the completed block audits.
- **Snapshot:** the separate in-memory component benchmark does not measure network transfer or
  100,000-entity remote CRUD. Creation overhead is indexed minus scan, paired by repeat.
- **Utility:** all frozen models, domains, and configured copy costs are retained. The cost summary
  uses an equal-weight mean over costs within each domain. These read-equivalent scores are development
  proxies, not RDMA timing results or an independent final test. Blank forecast metrics mean unavailable.

Tables retain all runs and pairs, including controls and identical-work pairs. The figures show all
repeats or all utility cells, without selecting winners.
"""


def summarize(study_root, out):
    inputs = Inputs(study_root)
    matrix, runs, audits = read_matrix(inputs)
    means, within, across, paired = matrix_tables(runs)
    snapshots, snap_means, snap_pairs, snap_effects = read_snapshots(inputs)
    utility, utility_rows, utility_means = read_utility(inputs)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=False)
    tables = {
        "all-runs": list(runs.values()), "variant-model-summary": means, "within-variant-pairs": within,
        "cross-variant-pairs": across, "paired-summary": paired, "block-audit-counts": audits,
        "snapshot-summary": snap_means, "snapshot-pairs": snap_pairs, "snapshot-paired-summary": snap_effects,
        "utility-all-costs": utility_rows, "utility-cost-summary": utility_means,
    }
    for name, rows in tables.items():
        write_csv(out / f"{name}.csv", rows)
    write_json(out / "audit-totals.json", {
        "status": "passed", "blocks": len(audits), "randomized_repeats": len(REPEATS),
        **{field: sum(r[field] for r in audits) for field in AUDIT_COUNTS},
        "by_variant": {variant: {field: sum(r[field] for r in audits if r["variant"] == variant)
                                 for field in AUDIT_COUNTS} for variant in VARIANTS},
    })
    write_json(out / "source-hashes.json", {
        "summarizer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "producer_source_sha256": {"matrix": matrix["source_sha256"], "snapshot": snapshots["source_sha256"],
                                   "utility": utility["source_sha256"]},
        "input_sha256": inputs.hashes,
    })
    (out / "README.md").write_text(SCOPE, encoding="utf-8")
    matrix_plot(plt, out, runs)
    paired_plot(plt, out, [(variant, [r for r in within if r["variant"] == variant]) for variant in VARIANTS],
                "within-variant-pairs.png", "Same-block comparisons within each variant", within=True)
    paired_plot(plt, out, [(label, [r for r in across if r["variant"] == variant])
                          for variant, label in (("route-fixed", "Route legacy to fixed"), ("layout-80", "Layout 20 to 80"))],
                "cross-variant-pairs.png", "Same-model comparisons across variants", within=False)
    snapshot_plot(plt, out, snap_pairs)
    utility_plot(plt, out, utility_rows, utility["costs"])
    return len(runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, default=ROOT / "results/controller-study-2026-11-29")
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory for report artifacts")
    args = parser.parse_args()
    count = summarize(args.study_root.resolve(), args.output_dir.resolve())
    print(f"Summarized {count} audited matrix runs in {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
