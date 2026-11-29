"""Create a declared all-unique-within-batch negative control, not production data."""
import argparse
import json
from pathlib import Path

import numpy as np

from ml.granularity_replay import count_workload
from ml.screen_forecasters import csv_rows, digest, write_json


def build(parent, output):
    base = json.loads((parent / "inputs/plan.json").read_text())
    (output / "inputs").mkdir(parents=True, exist_ok=False)
    rows = []
    def add(window, operation, key=0):
        payload = (f"entity:{key}:window:{window}".encode().ljust(256, b" ").hex()
                   if operation in ("CREATE", "UPDATE") else "")
        rows.append(dict(index=len(rows), window=window, operation=operation, key=key, value_hex=payload))
    keys = {bucket: [bucket + 80 * (i + 1) for i in range(32)] for bucket in (0, 1)}
    for group in keys.values():
        for key in group: add(0, "CREATE", key)
    for window in range(14):
        add(window, "WINDOW")
        for group in range(2):
            for key in keys[0 if window < 9 else 1]: add(window, "GET", key)
        if window in (4, 10):
            key = keys[0 if window < 9 else 1][0]
            add(window, "UPDATE", key); add(window, "GET", key)
    csv_rows(output / "inputs/workload.csv", rows)
    counts = count_workload(rows, 80, 14)
    np.savez_compressed(output / "inputs/offered_counts.npz", counts=counts)
    plan = dict(base, windows=14, seed=2026114300, models=["recent-window"],
        decision_windows=list(range(6, 12)),
        workload_sha256=digest(output / "inputs/workload.csv"), counts_sha256=digest(output / "inputs/offered_counts.npz"),
        scope="Declared synthetic negative control: each existing read batch has unique keys. Mutations separate batches. No prediction novelty or production-data claim.")
    write_json(output / "inputs/plan.json", plan)
    forecasts = []
    for window in plan["decision_windows"]:
        for bucket in np.flatnonzero(counts[window - 1, :, 0] >= plan["threshold"]):
            forecasts.append(dict(window=window, bucket=int(bucket), predicted_gets=float(counts[window - 1, bucket, 0]),
                                  confidence=1., prediction_ms=0.))
    folder = output / "forecasts/recent-window"
    folder.mkdir(parents=True)
    csv_rows(folder / "forecasts.csv", forecasts)
    write_json(folder / "metadata.json", dict(status="complete", plan_sha256=digest(output / "inputs/plan.json"),
        forecasts_sha256=digest(folder / "forecasts.csv"), total_prediction_ms=0.,
        scope="Last closed window count, deterministic generated table. Negligible forecast time not measured; zero charged identically to both backend arms."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    build(args.parent, args.output_dir)
