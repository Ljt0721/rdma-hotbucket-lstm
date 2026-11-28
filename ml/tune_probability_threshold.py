"""Choose a conservative LSTM probability gate on validation data only."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml.dataset import load_split
from ml.model import load_model_from_checkpoint


def predict(
    model: nn.Module,
    split: Dict[str, np.ndarray],
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    loader = DataLoader(
        TensorDataset(torch.from_numpy(split["x"]).float()),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    probabilities = []
    model.eval()
    with torch.no_grad():
        for (x,) in loader:
            logits, _ = model(x.to(device))
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probabilities)


def metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> Dict[str, float]:
    actual = labels >= 0.5
    predicted = probabilities >= threshold
    true_positive = int(np.logical_and(actual, predicted).sum())
    false_positive = int(np.logical_and(np.logical_not(actual), predicted).sum())
    false_negative = int(np.logical_and(actual, np.logical_not(predicted)).sum())
    true_negative = int(np.logical_and(np.logical_not(actual), np.logical_not(predicted)).sum())
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    f1 = 2.0 * precision * recall / max(1e-12, precision + recall)
    return {
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "predicted_copies": true_positive + false_positive,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
    }


def select_gate(
    rows: List[Dict[str, float]], minimum_precision: float
) -> Tuple[Dict[str, float], str]:
    eligible = [
        row
        for row in rows
        if row["precision"] >= minimum_precision and row["predicted_copies"] > 0
    ]
    if eligible:
        return max(eligible, key=lambda row: (row["recall"], row["precision"])), (
            "highest validation recall with precision >= {:.3f}".format(minimum_precision)
        )
    nonempty = [row for row in rows if row["predicted_copies"] > 0]
    if not nonempty:
        return rows[-1], "no validation sample passed any threshold"
    return max(nonempty, key=lambda row: (row["precision"], row["recall"])), (
        "minimum precision was unavailable; selected highest validation precision"
    )


def tune(args: argparse.Namespace) -> Dict[str, object]:
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    checkpoint = torch.load(args.checkpoint.resolve(), map_location=device, weights_only=False)
    model = load_model_from_checkpoint(checkpoint)
    model.to(device)
    validation = load_split(args.dataset_dir.resolve(), "validation")
    test = load_split(args.dataset_dir.resolve(), "test")
    validation_probabilities = predict(model, validation, device, args.batch_size)
    test_probabilities = predict(model, test, device, args.batch_size)

    thresholds = np.arange(
        args.minimum_threshold,
        args.maximum_threshold + args.threshold_step / 2.0,
        args.threshold_step,
    )
    rows = [
        metrics(validation["y_hot"], validation_probabilities, float(threshold))
        for threshold in thresholds
    ]
    selected, rule = select_gate(rows, args.minimum_precision)
    test_metrics = metrics(
        test["y_hot"], test_probabilities, float(selected["threshold"])
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "validation_thresholds.csv").open(
        "w", newline="", encoding="utf-8"
    ) as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    result: Dict[str, object] = {
        "selection_data": "validation split only",
        "selection_rule": rule,
        "minimum_precision": args.minimum_precision,
        "selected_validation": selected,
        "frozen_test": test_metrics,
        "checkpoint": str(args.checkpoint.resolve()),
        "dataset": str(args.dataset_dir.resolve()),
    }
    with (args.output_dir / "selected_gate.json").open("w", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
    print(json.dumps(result, indent=2))
    return result


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--minimum-precision", type=float, default=0.80)
    parser.add_argument("--minimum-threshold", type=float, default=0.05)
    parser.add_argument("--maximum-threshold", type=float, default=0.99)
    parser.add_argument("--threshold-step", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


if __name__ == "__main__":
    tune(parse_args())
