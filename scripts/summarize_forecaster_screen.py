"""Audit and plot development forecasts; never label these KV speedup results."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ml.screen_forecasters import csv_rows, digest, metrics, write_json


def audit_graph(root, data, settings, model_sources):
    result = json.loads((root / "result.json").read_text())
    if (result["status"] != "passed" or not result["serialized_reload_verified"] or
            any(result[k] != settings[k] for k in ("dataset_sha256", "context", "horizon"))):
        raise ValueError("graph is unverified or uses different data or shapes")
    for size, expected in result["graph_sha256"].items():
        if digest(root / f"toto4m-batch{size}.pt") != expected:
            raise ValueError("serialized graph hash changed")
    reference_dir = model_sources["toto-4m"] / "toto-4m"
    model = json.loads((reference_dir / "metrics.json").read_text())
    if result["checkpoint"]["revision"] != model["revision"]:
        raise ValueError("graph checkpoint differs from screened checkpoint")
    prediction = np.load(root / "predictions.npz", allow_pickle=False)["predictions"]
    reference = np.load(reference_dir / "predictions.npz", allow_pickle=False)["predictions"]
    np.testing.assert_allclose(prediction, reference, rtol=.001, atol=.001)
    threshold = data["validation_threshold"][:, None]
    graph_hot = (prediction[:, 0] > threshold).sum(axis=1) >= 2
    reference_hot = (reference[:, 0] > threshold).sum(axis=1) >= 2
    np.testing.assert_array_equal(graph_hot, reference_hot)
    accuracy = metrics(data["validation_y"], prediction, data["validation_threshold"], data["validation_trace"])
    for field, value in accuracy.items():
        if not np.isclose(value, result["accuracy"][field]):
            raise ValueError(f"graph metric mismatch: {field}")
    ratio = result["eager_cpu_64"]["p50_ms"] / result["graph_cpu_64"]["p50_ms"]
    if not np.isclose(ratio, result["paired_cpu_speedup"]):
        raise ValueError("graph timing ratio mismatch")
    return {"status": "passed", "dataset_sha256": settings["dataset_sha256"],
            "graph_directory": str(root), "validation_cases": len(prediction),
            "identical_hotspot_classifications": True, "paired_cpu_speedup": ratio,
            "accuracy": accuracy, "scope": "Saved-artifact audit; not a new timing or end-to-end KV test."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--extra-input-dir", type=Path, action="append", default=[])
    parser.add_argument("--graph-dir", type=Path)
    args = parser.parse_args()
    root = args.input_dir.resolve()
    settings = json.loads((root / "settings.json").read_text())
    if settings["status"] not in ("complete", "complete_with_errors"):
        raise ValueError("refusing to summarize an unfinished screen")
    dataset = Path(settings["dataset"])
    source = dataset / "cases.npz"
    if digest(source) != settings["dataset_sha256"]:
        raise ValueError("prepared data hash changed")
    data = dict(np.load(source, allow_pickle=False))
    with (root / "summary.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(settings["models"]) or {r["model"] for r in rows} != set(settings["models"]):
        raise ValueError("missing or duplicated model result")
    sources = {r["model"]: root for r in rows}
    for extra in args.extra_input_dir:
        extra = extra.resolve()
        other = json.loads((extra / "settings.json").read_text())
        if (other["status"] not in ("complete", "complete_with_errors") or
                any(other[k] != settings[k] for k in ("context", "horizon", "dataset_sha256", "batch_size", "device"))):
            raise ValueError("extra run has different data, shape or runtime settings")
        with (extra / "summary.csv").open(newline="", encoding="utf-8") as stream:
            additions = list(csv.DictReader(stream))
        if {r["model"] for r in additions} != set(other["models"]) or len(additions) != len(other["models"]):
            raise ValueError("incomplete extra run")
        for row in additions:
            if row["model"] in sources:
                raise ValueError("duplicate model across runs; refuse to select the better run")
            sources[row["model"]] = extra
        rows.extend(additions)
    complete, failed, table = [], [], []
    for row in rows:
        if row["status"] != "complete":
            failed.append({"model": row["model"], "reason": row["error"]})
            continue
        folder = sources[row["model"]] / row["model"]
        predicted = np.load(folder / "predictions.npz", allow_pickle=False)["predictions"]
        if (predicted < 0).any():
            raise ValueError("negative request-count forecast in saved output")
        recalculated = metrics(data["validation_y"], predicted, data["validation_threshold"], data["validation_trace"])
        recorded = json.loads((folder / "metrics.json").read_text())
        for field in ("get_wape_pct", "get_mae", "persistent_hot_f1", "trace_macro_wape_pct"):
            if not np.isclose(recalculated[field], recorded["accuracy"][field]) or not np.isclose(recalculated[field], float(row[field])):
                raise ValueError(f"metric mismatch: {row['model']} {field}")
        complete.append(row["model"])
        table.append({"model": row["model"], **recalculated,
                      "cpu_64_p50_ms": float(row["cpu_64_p50_ms"]),
                      "gpu_64_p50_ms": float(row["gpu_64_p50_ms"]) if row["gpu_64_p50_ms"] else None,
                      "checkpoint": recorded.get("checkpoint", "locally fitted or statistical"),
                      "revision": recorded.get("revision", "not applicable")})
    output = root / ("plots-combined" if args.extra_input_dir else "plots")
    output.mkdir(exist_ok=True)
    csv_rows(output / "audited_comparison.csv", table)
    write_json(output / "audit.json" if args.extra_input_dir else root / "audit.json", {"status": "passed", "models_verified": complete, "failed_models": failed,
        "validation_cases": len(data["validation_x"]), "validation_traces": len(np.unique(data["validation_trace"])),
        "dataset_sha256": settings["dataset_sha256"], "model_sources": {k: str(v) for k, v in sources.items()},
        "scope": "Recomputed saved forecast metrics, not a KV replay or a blind final test. CPU latency is the measured Windows public-API path."})
    if args.graph_dir:
        write_json(output / "graph_audit.json", audit_graph(args.graph_dir.resolve(), data, settings, sources))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    table.sort(key=lambda r: r["get_wape_pct"])
    labels = [r["model"] for r in table]
    colors = ["#777777" if r["model"] in ("last-value", "recent-trend", "ewma", "ridge") else "#367D91" for r in table]
    fig, axes = plt.subplots(1, 2, figsize=(12, 7), sharey=True)
    y = np.arange(len(table))
    axes[0].barh(y, [r["get_wape_pct"] for r in table], color=colors)
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[0].set(xlabel="GET weighted absolute error (%)", title="Forecasting error; lower is better")
    axes[1].barh(y, [r["cpu_64_p50_ms"] for r in table], color=colors)
    axes[1].set_xscale("log")
    axes[1].set(xlabel="CPU forecast time for 64 bucket-cases (ms, log scale)", title="Public API cost; median of five repetitions")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(.02, .02, f"Context={settings['context']} x 30s; horizon=3 x 30s; {len(data['validation_x'])} consumed-development cases.\nOne Windows CPU thread; microbatch=16. Not total KV time, a universal SOTA ranking, or a production deployment result.", fontsize=9)
    fig.tight_layout(rect=(0, .08, 1, 1))
    fig.savefig(output / "accuracy_and_cpu_cost.png", dpi=180)
    plt.close(fig)
    print(json.dumps({"verified_models": len(complete), "failed_models": failed, "plots": str(output)}, indent=2))


if __name__ == "__main__":
    main()
