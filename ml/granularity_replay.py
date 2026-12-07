"""Freeze identical entity CRUD under coarse/fine buckets and fixed model adapters."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import shutil
import time

import numpy as np

from ml.replica_survival import baseline_predictions, features, make_network
from ml.screen_forecasters import ROOT, csv_rows, digest, write_json
from ml.export_survival_replay import calibration
from ml.shared_rule_forecasts import select_candidates


def entity_workload(seed, windows=32, reads=64, entities=256, payload_bytes=4096):
    if windows < 10 or reads < 24 or entities < 160 or payload_bytes <= 0:
        raise ValueError("workload too small or invalid")
    rng = random.Random(seed)
    active = list(range(1000, 1000 + entities))
    rows, schedule = [], []
    while len(schedule) < windows:
        hot = rng.choice(active)
        schedule.extend([hot] * rng.randint(1, 8))
    def add(window, op, key=0):
        payload = b""
        if op in ("CREATE", "UPDATE"):
            header = json.dumps({"EntityID": key, "EntityType": "Tank", "tick": window}, separators=(",", ":")).encode()
            payload = header + b" " * max(0, payload_bytes - len(header))
        rows.append(dict(index=len(rows), window=window, operation=op, key=key, value_hex=payload.hex()))
    for key in active: add(0, "CREATE", key)
    for window in range(windows):
        add(window, "WINDOW")
        hot = schedule[window]
        collision = [key for key in active if key % 20 == hot % 20 and key % 80 != hot % 80]
        for index in range(reads):
            if index == reads // 2 and window % 3 == 1:
                add(window, "UPDATE", rng.choice(collision))
            add(window, "GET", hot if rng.random() < .85 else rng.choice(active))
        if rng.random() < .08: add(window, "UPDATE", hot)
        if window % 4 == 3:
            victim = rng.choice(active)
            add(window, "DELETE", victim)
            add(window, "GET", victim)
            add(window, "CREATE", victim)
    return rows


def count_workload(rows, buckets, windows):
    counts = np.zeros((windows, buckets, 2), dtype=np.float32)
    started = False
    for row in rows:
        if row["operation"] == "WINDOW": started = True; continue
        if started:
            counts[row["window"], row["key"] % buckets, 0 if row["operation"] == "GET" else 1] += 1
    return counts


def forecast_exports(root, model_dir, plan, counts):
    import torch
    torch.set_num_threads(1)
    histories = json.loads((model_dir / "training_history.json").read_text())
    for name in plan["models"]:
        model = bundle = checkpoint = None
        if name.startswith("survival-"):
            kind = name.split("-", 1)[1]
            checkpoint = min((key for key in histories if key.startswith(kind + "-seed")),
                key=lambda key: min(row["validation_score"] for row in histories[key]))
            bundle = torch.load(model_dir / (checkpoint + ".pt"), map_location="cpu", weights_only=True)
            if bundle["context"] != 6 or bundle["horizon"] != 3: raise ValueError("incompatible checkpoint")
            model = make_network(kind, 6).eval()
            model.load_state_dict(bundle["state"])
        def predict(history, buckets):
            series = history[:, buckets, :].transpose(1, 2, 0).copy()
            if model is None:
                values = baseline_predictions(series, 3)[name]
                return values / 3
            x, scale = features(series)
            with torch.inference_mode():
                value = model(torch.from_numpy(x))
                if bundle["loss"] == "log-asymmetric": value = torch.expm1(value)
                return value.numpy() * scale / 3
        # Warm up only on already observed history; charge actual export calls separately.
        warm = counts[:6]
        chosen = select_candidates(warm)
        if chosen:
            for _ in range(10): predict(warm, chosen)
        rows = []
        for window in plan["decision_windows"]:
            history = counts[window - 6:window]
            selected = select_candidates(history)
            if not selected: continue
            began = time.perf_counter()
            values = predict(history, selected)
            elapsed = (time.perf_counter() - began) * 1000
            for bucket, value in zip(selected, values):
                rows.append(dict(window=window, bucket=bucket, predicted_gets=float(value), confidence=1., prediction_ms=elapsed))
        folder = root / "forecasts" / name
        folder.mkdir(parents=True)
        if rows:
            csv_rows(folder / "forecasts.csv", rows)
        else:
            (folder / "forecasts.csv").write_text(
                "window,bucket,predicted_gets,confidence,prediction_ms\n", encoding="utf-8")

        write_json(folder / "metadata.json", dict(status="complete", plan_sha256=digest(root / "inputs/plan.json"),
            forecasts_sha256=digest(folder / "forecasts.csv"), checkpoint=checkpoint,
            checkpoint_sha256=digest(model_dir / (checkpoint + ".pt")) if checkpoint else None,
            total_prediction_ms=sum({row["window"]: row["prediction_ms"] for row in rows}.values()),
            source_sha256=digest(__file__),
            scope="Past-only CPU frozen forecasts; separate call-time accounting, not live VM inference. Models selected by existing development MSE, never this replay's wall time."))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--calibration-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--buckets", type=int, nargs="+", default=[20, 80])
    parser.add_argument("--windows", type=int, default=32)
    parser.add_argument("--payload-bytes", type=int, default=4096)
    args = parser.parse_args()
    if any(b % 5 or b not in (20, 80) for b in args.buckets):
        raise ValueError("this controlled layout study supports 20/80 buckets, both multiples of five")
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, root / "export-source.py")
    rows = entity_workload(args.seed, windows=args.windows, payload_bytes=args.payload_bytes)
    for buckets in args.buckets:
        folder = root / f"buckets-{buckets}"
        (folder / "inputs").mkdir(parents=True)
        csv_rows(folder / "inputs/workload.csv", rows)
        counts = count_workload(rows, buckets, args.windows)
        np.savez_compressed(folder / "inputs/offered_counts.npz", counts=counts)
        plan = dict(nodes=5, buckets=buckets, windows=args.windows, history=6, horizon=3, ttl=3,
            threshold=20, forecast_min_gets=0, candidate_top_k=2, seed=args.seed, read_batch_size=32,
            models=["recent-window", "ewma", "write-aware-ewma", "survival-lstm", "survival-gru"],
            decision_windows=list(range(6, args.windows - 2)), route_aware_load=True,
            workload_sha256=digest(folder / "inputs/workload.csv"), counts_sha256=digest(folder / "inputs/offered_counts.npz"),
            **calibration(args.calibration_dir),
            scope="Declared synthetic entity workload; occasional unrelated-key writes deliberately share coarse but not fine buckets. Identical key/payload/op order and primary homes across layouts (bucket counts divisible by five). Replay is not real-time paced or a production-workload claim.")
        write_json(folder / "inputs/plan.json", plan)
        forecast_exports(folder, args.model_dir, plan, counts)
        print(f"buckets={buckets}, rows={len(rows)}, workload={plan['workload_sha256']}", flush=True)
    hashes = {digest(root / f"buckets-{b}/inputs/workload.csv") for b in args.buckets}
    if len(hashes) != 1: raise ValueError("layout workload differs")
    write_json(root / "settings.json", dict(status="complete", seed=args.seed, layouts=args.buckets,
        source_sha256=digest(root / "export-source.py"), common_workload_sha256=hashes.pop(),
        scope="Designed granularity stress test, not a claim about production frequency of false sharing. No outcome-selected trace or model."))


if __name__ == "__main__": main()
