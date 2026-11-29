"""Freeze predictor/backend factorial arms before any remote timing."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from ml.screen_forecasters import csv_rows, digest, write_json
from ml.shared_rule_forecasts import select_candidates
from ml.utility_screen import history_features, predict_model


def utility_predict(state, counts, selected, horizon):
    series = counts[:, selected, :].transpose(1, 2, 0).copy()
    point, _, _ = predict_model(state, history_features(series), horizon)
    if point is None: raise ValueError("this adapter requires a point forecast")
    return point / horizon


def export(parent, screen, output):
    plan_path = parent / "inputs/plan.json"
    original = json.loads(plan_path.read_text())
    settings = json.loads((screen / "settings.json").read_text())
    if settings["status"] != "complete" or original["history"] != 6 or original["horizon"] != 3:
        raise ValueError("incompatible or unfinished artifacts")
    if digest(parent / "inputs/workload.csv") != original["workload_sha256"]:
        raise ValueError("parent workload changed")
    output.mkdir(parents=True, exist_ok=False)
    frozen = output / "frozen-forecasts"
    frozen.mkdir()
    copied = [name for name in ("recent-window", "survival-lstm") if name in original["models"]]
    added = {"poisson-ewma": "shared__poisson-ewma__00", "utility-lightgbm": settings["overall_inner_choice"]}
    for name in copied:
        source = parent / "forecasts" / name
        metadata = json.loads((source / "metadata.json").read_text())
        if metadata["plan_sha256"] != digest(plan_path) or metadata["forecasts_sha256"] != digest(source / "forecasts.csv"):
            raise ValueError("parent forecast changed")
        shutil.copytree(source, frozen / name)
    counts = np.load(parent / "inputs/offered_counts.npz", allow_pickle=False)["counts"]
    if digest(parent / "inputs/offered_counts.npz") != original["counts_sha256"]:
        raise ValueError("parent counts changed")
    for name, model_id in added.items():
        path = screen / "checkpoints" / (model_id + ".joblib")
        state = joblib.load(path)
        if state["family"] == "lightgbm": state["estimator"].set_params(n_jobs=1)
        rows = []
        with threadpool_limits(limits=1):
            selected = select_candidates(counts[:6], original["threshold"])
            if selected:
                for _ in range(10): utility_predict(state, counts[:6], selected, original["horizon"])
            for window in original["decision_windows"]:
                history = counts[window - 6:window]
                selected = select_candidates(history, original["threshold"])
                if not selected: continue
                started = time.perf_counter()
                values = utility_predict(state, history, selected, original["horizon"])
                elapsed = (time.perf_counter() - started) * 1000
                if not np.isfinite(values).all() or (values < 0).any(): raise ValueError("invalid forecast")
                rows.extend(dict(window=window, bucket=b, predicted_gets=float(v), confidence=1., prediction_ms=elapsed)
                            for b, v in zip(selected, values))
        folder = frozen / name
        folder.mkdir()
        shutil.copyfile(path, folder / "checkpoint.joblib")
        csv_rows(folder / "forecasts.csv", rows)
        write_json(folder / "metadata.json", dict(status="complete", plan_sha256=digest(plan_path),
            forecasts_sha256=digest(folder / "forecasts.csv"), checkpoint_sha256=digest(path), model_id=model_id,
            total_prediction_ms=sum({r["window"]: r["prediction_ms"] for r in rows}.values()),
            source_sha256=digest(Path(__file__)),
            adapter="Predicted offered reads before the first mutation, divided by the shared three-window horizon.",
            scope="Frozen existing development-selected checkpoint, CPU export only; no live VM inference or wall-time tuning."))
    for variant, enabled in (("plain", False), ("coalesced", True)):
        folder = output / variant
        shutil.copytree(parent / "inputs", folder / "inputs")
        shutil.copytree(frozen, folder / "forecasts")
        plan = dict(original, models=copied + list(added), coalesce_reads=enabled, physical_load=enabled,
            parent_plan_sha256=digest(plan_path),
            scope="Development factorial on a previously examined synthetic duplicate-heavy workload. All logical CRUD and values unchanged. Coalescing shares reads only within existing mutation-free batches; not a learned-predictor win or production claim.")
        write_json(folder / "inputs/plan.json", plan)
        for name in plan["models"]:
            path = folder / "forecasts" / name / "metadata.json"
            metadata = json.loads(path.read_text())
            metadata.update(parent_plan_sha256=digest(plan_path), plan_sha256=digest(folder / "inputs/plan.json"))
            write_json(path, metadata)
    shutil.copyfile(__file__, output / "export-source.py")
    write_json(output / "settings.json", dict(status="complete", parent=str(parent), parent_plan_sha256=digest(plan_path),
        source_sha256=digest(Path(__file__)), screen_settings_sha256=digest(screen / "settings.json"),
        variants=["plain", "coalesced"], models=copied + list(added),
        selection="LSTM/RW retained unchanged. LightGBM is the earlier inner-tune winner, not selected by this replay. Poisson is the frozen analytical baseline."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--screen", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    export(args.parent, args.screen, args.output_dir.resolve())
