"""Frozen, past-only forecasts for a common-rule remote-KV replay."""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
from pathlib import Path
import random
import statistics
import time
import traceback

import numpy as np

from ml.screen_forecasters import BASELINES, CHECKPOINTS, ROOT, Predictor, digest, write_json, csv_rows

MODELS = list(BASELINES) + ["recent-window"] + list(CHECKPOINTS) + ["persistence-lstm", "utility-lstm-gate"]
FIELDS = ["window", "bucket", "predicted_gets", "confidence", "prediction_ms"]


def make_workload(seed, windows=48, reads=32):
    rng = random.Random(seed)
    rows, active = [], list(range(1000, 1128))
    counts = np.zeros((windows, 16, 2), dtype=np.float32)

    def add(window, operation, key=0):
        payload = ""
        if operation in ("CREATE", "UPDATE"):
            payload = json.dumps({"EntityID": key, "EntityType": "Tank", "attributes": {
                "health": 100 - window % 100, "position": [window, key % 97, 0],
                "payload": "x" * rng.choice([128, 256, 512, 1024])}}, separators=(",", ":")).encode().hex()
        rows.append(dict(index=len(rows), window=window, operation=operation, key=key, value_hex=payload))

    for key in active:
        add(0, "CREATE", key)
    schedule = []
    for duration, bucket in zip([2, 6, 1, 8, 3, 5, 1, 7, 4, 2, 6, 3], [0, 5, 9, 3, 14, 8, 2, 11, 6, 15, 1, 13]):
        schedule.extend([bucket] * duration)
    for window in range(windows):
        add(window, "WINDOW")
        begin = len(rows)
        for _ in range(2):
            add(window, "UPDATE", rng.choice(active))
        hot = [k for k in active if k % 16 == schedule[window % len(schedule)]]
        for i in range(reads):
            add(window, "GET", rng.choice(hot if i % 10 < 8 else active))
        victim = active.pop(rng.randrange(len(active)))
        add(window, "DELETE", victim); add(window, "GET", victim)
        key = 10000 + window
        active.append(key); add(window, "CREATE", key)
        for row in rows[begin:]:
            counts[window, row["key"] % 16, 0 if row["operation"] == "GET" else 1] += 1
    return rows, counts


def select_candidates(history, threshold=20):
    latest = history[-1, :, 0]
    candidates = [i for i in range(len(latest)) if latest[i] >= threshold]
    return sorted(candidates, key=lambda b: (-latest[b], b))[:2]


def causal_features(history, buckets, names, threshold=20):
    output = []
    for b in buckets:
        sequence = []
        for counts in history[-6:]:
            gets, puts = map(float, counts[b])
            total = float(counts.sum())
            node_load = float(counts[np.arange(16) % 5 == b % 5].sum())
            values = {"get_count": gets, "put_count": puts, "read_ratio": gets / max(1, gets + puts),
                "request_share": (gets + puts) / max(1, total), "put_request_share": puts / max(1, total),
                "get_to_threshold_ratio": gets / threshold,
                "bucket_request_to_average_ratio": (gets + puts) / max(1, total / 16),
                "home_node_logical_load_ratio": node_load / 20,
                "home_node_to_average_load_ratio": node_load / max(1, total / 5),
                "cluster_request_rate_ratio": total / 37}
            sequence.append([values[name] for name in names])
        output.append(sequence)
    return np.asarray(output, dtype=np.float32)


class ExistingLstm:
    def __init__(self, name, device):
        import torch
        from ml.model import load_model_from_checkpoint
        self.device = device
        path = ROOT / ("models/lstm/twitter-topology-transfer/hotbucket_lstm.pt" if name == "persistence-lstm"
            else "models/comparison/twitter-relative-temporal/utility-lstm-regret/hotbucket_utility_lstm.pt")
        self.bundle = torch.load(path, map_location="cpu", weights_only=False)
        self.model = load_model_from_checkpoint(self.bundle).to(device).eval()
        self.name = name
        self.info = {"artifact": str(path), "artifact_sha256": digest(path), "fitted_on": "none; frozen existing checkpoint",
            "adapter": "probability plus predicted GET share times latest cluster demand" if name == "persistence-lstm"
                else "benefit-probability gate plus current GET count; simulator-trained utility-ms head NOT used"}

    def predict(self, history, buckets):
        import torch
        x = causal_features(history, buckets, self.bundle["feature_names"])
        transform = self.bundle.get("feature_transform")
        if transform:
            if transform.get("lower_bounds") is not None:
                x = np.clip(x, transform["lower_bounds"], transform["upper_bounds"])
            center, scale = transform["center"], transform["scale"]
        else:
            center, scale = self.bundle["feature_mean"], self.bundle["feature_std"]
        x = ((x - np.asarray(center, dtype=np.float32)) / np.asarray(scale, dtype=np.float32)).astype(np.float32)
        logit, second = self.model(torch.as_tensor(x, device=self.device))
        probability = torch.sigmoid(logit).detach().cpu().numpy()
        gets = (second.detach().cpu().numpy() * history[-1].sum() if self.name == "persistence-lstm"
                else history[-1, buckets, 0])
        return np.maximum(0, gets), probability


def prepare(args):
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    rows, counts = make_workload(args.seed)
    csv_rows(root / "workload.csv", rows)
    np.savez_compressed(root / "offered_counts.npz", counts=counts)
    previous = ROOT / "results/remote-kv-2026-11-13/parallel32-read-heavy/runs"
    read_times, write_times, copy_times, sources = [], [], [], {}
    for folder in sorted(previous.glob("repeat-*")):
        path = folder / ("rpc.csv" if folder.name.endswith("no-action") else "events.csv")
        sources[str(path.relative_to(ROOT))] = digest(path)
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                if folder.name.endswith("no-action"):
                    if row["operation"] == "GET_PRIMARY": read_times.append(float(row["rpc_ms"]))
                    if row["operation"] in ("CREATE", "UPDATE", "DELETE"): write_times.append(float(row["rpc_ms"]))
                else:
                    copy_times.append(float(row["elapsed_ms"]))
    if not read_times or not write_times or not copy_times:
        raise ValueError("missing prior independent calibration logs")
    config = {"nodes": 5, "buckets": 16, "windows": 48, "history": 32, "horizon": 3, "ttl": 3,
        "threshold": 20, "candidate_top_k": 2, "seed": args.seed, "read_batch_size": 32,
        "read_cost_ms": statistics.median(read_times), "write_cost_ms": statistics.median(write_times),
        "copy_cost_ms": statistics.median(copy_times), "calibration_sources_sha256": sources,
        "workload_sha256": digest(root / "workload.csv"), "counts_sha256": digest(root / "offered_counts.npz"),
        "models": MODELS, "decision_windows": list(range(32, 46)),
        "scope": "New fixed synthetic tank CRUD workload, not production data. Past-only offline frozen predictions; actual RDMA replay and separately accounted measured forecast costs. No tuning on this workload."}
    write_json(root / "plan.json", config)
    print(json.dumps(config, indent=2), flush=True)


def run(args):
    import torch
    torch.set_num_threads(1)
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    plan = json.loads((args.inputs / "plan.json").read_text())
    if digest(args.inputs / "offered_counts.npz") != plan["counts_sha256"]:
        raise ValueError("frozen observations changed")
    counts = np.load(args.inputs / "offered_counts.npz", allow_pickle=False)["counts"]
    training = np.load(ROOT / "data/training/foundation-screen-2026-11-12/context32/cases.npz", allow_pickle=False)
    statuses = []
    for name in args.models:
        folder = root / name
        folder.mkdir()
        predictor = None
        try:
            started = time.perf_counter()
            device = args.device
            if name in ("persistence-lstm", "utility-lstm-gate"):
                predictor = ExistingLstm(name, device)
            elif name != "recent-window":
                predictor = Predictor(name, training["train_x"], training["train_y"], 3, device, folder, 42,
                    frozen_folder=ROOT / "results/foundation-screen-2026-11-12/context32-v3" / name if name in ("ridge", "small-lstm") else None)
            else:
                device = "cpu"
            setup_ms = (time.perf_counter() - started) * 1000
            if predictor is not None:
                device = predictor.device
            def forecast(history, buckets):
                if name in ("persistence-lstm", "utility-lstm-gate"):
                    return predictor.predict(history, buckets)
                x = history[:, buckets, :].transpose(1, 2, 0).copy()
                if name == "recent-window":
                    return np.maximum(0, 2 * x[:, 0, -1] - x[:, 0, -2]), np.ones(len(buckets))
                values = np.maximum(0, predictor.predict(x))
                return values[:, 0].mean(axis=1), np.ones(len(buckets))
            with torch.inference_mode():
                history = counts[:32]
                warm_buckets = select_candidates(history)
                for _ in range(2):
                    forecast(history, warm_buckets)
                    if device == "cuda": torch.cuda.synchronize()
                rows, windows = [], []
                for window in plan["decision_windows"]:
                    history = counts[window - 32:window]
                    selected = select_candidates(history)
                    if not selected: continue
                    if device == "cuda": torch.cuda.synchronize()
                    begin = time.perf_counter()
                    gets, probability = forecast(history, selected)
                    if device == "cuda": torch.cuda.synchronize()
                    elapsed = (time.perf_counter() - begin) * 1000
                    if not np.isfinite(gets).all() or not np.isfinite(probability).all(): raise ValueError("nonfinite forecast")
                    for i, bucket in enumerate(selected):
                        rows.append(dict(window=window, bucket=bucket, predicted_gets=float(gets[i]),
                                         confidence=float(probability[i]), prediction_ms=elapsed))
                    windows.append(dict(window=window, candidates=len(selected), prediction_ms=elapsed))
            csv_rows(folder / "forecasts.csv", rows)
            csv_rows(folder / "window_costs.csv", windows)
            info = {"status": "complete", "model": name, "device": device, "setup_ms": setup_ms,
                "total_prediction_ms": sum(w["prediction_ms"] for w in windows), "calls": len(windows),
                "forecasts_sha256": digest(folder / "forecasts.csv"), "plan_sha256": digest(args.inputs / "plan.json"),
                "torch": torch.__version__, "source_sha256": digest(__file__),
                "details": predictor.info if predictor is not None else {"adapter": "two-window one-step extrapolation, constant over three-step benefit horizon"},
                "scope": "Frozen offline past-only demand forecasts/gate adapters. Not online VM inference. Preload and two warm-up calls excluded and separately recorded."}
            write_json(folder / "metadata.json", info)
            statuses.append(info)
            print(f"{name}: {len(windows)} prediction calls, {info['total_prediction_ms']:.3f} ms", flush=True)
        except Exception as exc:
            (folder / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
            statuses.append({"model": name, "status": "failed", "error": str(exc)})
            print(f"{name} FAILED: {exc}", flush=True)
        finally:
            del predictor
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()
        write_json(root / "status.json", statuses)
    if any(s["status"] != "complete" for s in statuses): raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--output-dir", type=Path, required=True)
    prep.add_argument("--seed", type=int, default=20261113)
    export = sub.add_parser("export")
    export.add_argument("--inputs", type=Path, required=True)
    export.add_argument("--output-dir", type=Path, required=True)
    export.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    export.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.action == "prepare": prepare(args)
    else: run(args)


if __name__ == "__main__": main()
