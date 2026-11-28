"""Freeze a new synthetic transfer pilot before any remote performance comparison."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics
import shutil
import time

import numpy as np

from ml.replica_survival import FEATURES, features, baseline_predictions, make_network
from ml.screen_forecasters import ROOT, digest, write_json, csv_rows
from ml.shared_rule_forecasts import make_workload, select_candidates

METHODS = ["recent-window", "ewma", "write-aware-ewma", "survival-lstm", "survival-gru", "survival-mlp"]


def calibration(root):
    reads, writes, copies, hashes = [], [], [], {}
    paths = sorted((root / "runs").glob("repeat-*-event/rpc.csv"))
    if len(paths) < 2: raise ValueError("need repeated independent event-mode calibration")
    for path in paths:
        hashes[str(path)] = digest(path)
        for row in csv.DictReader(path.open(newline="")):
            if row["operation"] == "GET_PRIMARY": reads.append(float(row["rpc_ms"]))
            elif row["operation"] in ("CREATE", "UPDATE", "DELETE"): writes.append(float(row["rpc_ms"]))
    path = root / "runs/verify-02-event/rpc.csv"
    hashes[str(path)] = digest(path)
    pending = None
    for row in csv.DictReader(path.open(newline="")):
        if row["operation"] == "SNAPSHOT": pending = float(row["start_ms"])
        if row["operation"] == "INSTALL" and pending is not None:
            copies.append(float(row["finish_ms"]) - pending); pending = None
    if not reads or not writes or not copies: raise ValueError("missing calibration samples")
    return dict(read_cost_ms=statistics.median(reads), write_cost_ms=statistics.median(writes),
        copy_cost_ms=statistics.median(copies), calibration_sources_sha256=hashes,
        calibration_scope="Prior no-action RPC medians and snapshot-to-install verification spans; approximate shared cost heuristic, not physical RNIC constants.")


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--calibration-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--seed-selection", choices=("fixed42", "validation"), default="fixed42")
    parser.add_argument("--development-dataset", type=Path)
    parser.add_argument("--payback-gate", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, root / "export-source.py")
    inputs, exports = root / "inputs", root / "forecasts"
    inputs.mkdir(); exports.mkdir()
    rows, counts = make_workload(args.seed, reads=64)
    csv_rows(inputs / "workload.csv", rows)
    np.savez_compressed(inputs / "offered_counts.npz", counts=counts)
    methods = METHODS.copy()
    selected_alpha = .3
    if args.development_dataset:
        development = np.load(args.development_dataset / "cases.npz", allow_pickle=False)
        meta = json.loads((args.development_dataset / "metadata.json").read_text())
        if digest(args.development_dataset / "cases.npz") != meta["data_sha256"]: raise ValueError("development data changed")
        scores = []
        mask = np.char.startswith(development["validation_trace"], "synthetic-")
        for alpha in (.1, .3, .5, .8):
            values = baseline_predictions(development["validation_history"], 3, alpha)["write-aware-ewma"]
            errors = ((values - development["validation_usable"]) / development["validation_scale"]) ** 2
            loss = .5 * (errors[mask].mean() + errors[~mask].mean()) if mask.any() and (~mask).any() else errors.mean()
            scores.append((float(loss), alpha))
        selected_alpha = min(scores)[1]
        methods.insert(3, "tuned-write-aware-ewma")
        write_json(root / "baseline-validation.json", {"grid": scores, "selected_alpha": selected_alpha,
            "dataset_sha256": meta["data_sha256"], "selection": "domain-balanced validation ratio-MSE; no transfer trace used"})
    plan = dict(nodes=5, buckets=16, windows=48, history=6, horizon=3, ttl=3, threshold=20,
        candidate_top_k=2, seed=args.seed, read_batch_size=32, models=methods,
        decision_windows=list(range(6, 46)), **calibration(args.calibration_dir))
    plan.update(workload_sha256=digest(inputs / "workload.csv"), counts_sha256=digest(inputs / "offered_counts.npz"),
        scope="Synthetic transfer pilot frozen after development-only model training. No tuning on these traces; not an unseen production-trace or online-inference claim.")
    if args.payback_gate:
        plan["forecast_min_gets"] = 0
        plan["gate_justification"] = "Observed severe-demand gate retained. Forecasts need positive net copy benefit, not a second severe-demand threshold on lifetime-averaged useful reads. Common to every predictor."
    write_json(inputs / "plan.json", plan)
    histories = json.loads((args.model_dir / "training_history.json").read_text()) if args.seed_selection == "validation" else {}
    for name in methods:
        model = bundle = None
        started = time.perf_counter()
        if name.startswith("survival-"):
            kind = name.split("-", 1)[1]
            checkpoint = kind + "-seed42"
            if histories:
                checkpoint = min((key for key in histories if key.startswith(kind + "-seed")),
                    key=lambda key: min(r["validation_score"] for r in histories[key]))
            path = args.model_dir / (checkpoint + ".pt")
            bundle = torch.load(path, map_location="cpu", weights_only=True)
            if bundle["features"] != FEATURES or bundle["context"] != 6 or bundle["horizon"] != 3:
                raise ValueError("incompatible survival checkpoint")
            model = make_network(bundle["kind"], bundle["context"])
            model.load_state_dict(bundle["state"]); model.eval()
        def predict(history, buckets):
            series = history[:, buckets, :].transpose(1, 2, 0).copy()
            if model is None:
                if name == "tuned-write-aware-ewma":
                    return baseline_predictions(series, 3, selected_alpha)["write-aware-ewma"] / 3
                return baseline_predictions(series, 3)[name] / 3
            x, scale = features(series)
            with torch.inference_mode():
                p = model(torch.from_numpy(x))
                if bundle.get("loss", "log-asymmetric") == "log-asymmetric": p = torch.expm1(p)
                return p.numpy() * scale / 3
        for _ in range(20): predict(counts[:6], select_candidates(counts[:6]))
        setup = (time.perf_counter() - started) * 1000
        forecasts = []
        for origin in plan["decision_windows"]:
            history = counts[origin - 6:origin]
            buckets = select_candidates(history)
            if not buckets: continue
            start = time.perf_counter()
            pred = predict(history, buckets)
            elapsed = (time.perf_counter() - start) * 1000
            if not np.isfinite(pred).all() or (pred < 0).any(): raise ValueError("invalid forecast")
            for bucket, value in zip(buckets, pred):
                forecasts.append(dict(window=origin, bucket=bucket, predicted_gets=float(value),
                                      confidence=1., prediction_ms=elapsed))
        folder = exports / name
        folder.mkdir()
        csv_rows(folder / "forecasts.csv", forecasts)
        total = sum({r["window"]: r["prediction_ms"] for r in forecasts}.values())
        write_json(folder / "metadata.json", dict(status="complete", plan_sha256=digest(inputs / "plan.json"),
            forecasts_sha256=digest(folder / "forecasts.csv"), total_prediction_ms=total, setup_ms=setup,
            checkpoint_sha256=digest(path) if model is not None else None, source_sha256=digest(__file__),
            adapter="Mean equivalent useful GETs over the fixed three-window lifetime" if model is not None or "write-aware" in name
                else "Demand forecast without future-write survival adjustment",
            seed_choice=args.seed_selection, checkpoint=path.name if model is not None else None,
            ewma_alpha=selected_alpha if name == "tuned-write-aware-ewma" else .3 if "ewma" in name else None,
            scope="CPU past-only frozen forecasts. No live neural inference during replay; call time accounted separately."))
        print(f"{name}: {len(forecasts)} candidates, offline calls {total:.3f} ms", flush=True)
    print(json.dumps(plan, indent=2))


if __name__ == "__main__": main()
