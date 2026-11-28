"""Re-evaluate frozen local models on consumed data without training or threshold tuning."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ml.dataset import load_split
from ml.model import load_model_from_checkpoint
from ml.screen_forecasters import digest, write_json
from ml.train_utility_gbdt import calculate_binary_metrics, load_labels
from ml.train_utility_lstm import select_labeled_samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gate-threshold", type=float, default=.5)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if not 0 < args.gate_threshold < 1:
        parser.error("gate threshold must be between zero and one")
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    metadata = json.loads((args.dataset_dir / "metadata.json").read_text())
    if checkpoint["feature_names"] != metadata["feature_names"]:
        raise ValueError("checkpoint feature order differs from prepared data")
    for field in ("feature_mean", "feature_std"):
        np.testing.assert_allclose(checkpoint[field], metadata[field], rtol=0, atol=0)
    device = torch.device(args.device)
    model = load_model_from_checkpoint(checkpoint).to(device).eval()
    split = load_split(args.dataset_dir, "test")
    if args.labels:
        if not checkpoint.get("architecture", "").startswith("utility-"):
            raise ValueError("utility labels cannot be used to score the persistence model")
        split, utility = select_labeled_samples(split, load_labels(args.labels))
        actual = utility > 0
        task = "Copy benefit under saved simulator counterfactual costs"
    else:
        if checkpoint.get("architecture", "").startswith("utility-"):
            raise ValueError("utility model requires its matched counterfactual labels")
        actual = split["y_hot"]
        task = "Persistent future hotspot under saved dataset labels"
    if split["x"].shape[1] != checkpoint["sequence_length"]:
        raise ValueError("sequence length differs from checkpoint")
    values = []
    with torch.inference_mode():
        for start in range(0, len(actual), 512):
            logit, _ = model(torch.as_tensor(split["x"][start:start + 512], dtype=torch.float32, device=device))
            values.append(torch.sigmoid(logit).cpu().numpy())
    probability = np.concatenate(values)
    if not np.isfinite(probability).all():
        raise ValueError("nonfinite model output")
    recalculated = calculate_binary_metrics(actual, probability, threshold=.5)
    recorded_path = args.checkpoint.parent / "metrics.json"
    recorded = json.loads(recorded_path.read_text())["test"]
    mismatches = {field: {"recorded": recorded[field], "recalculated": value}
                  for field, value in recalculated.items()
                  if not np.isclose(value, recorded[field], rtol=1e-6, atol=1e-8)}
    paths = {"checkpoint": args.checkpoint, "dataset_metadata": args.dataset_dir / "metadata.json",
             "dataset_test": args.dataset_dir / "test.npz", "recorded_metrics": recorded_path}
    if args.labels:
        paths["utility_labels"] = args.labels
    result = {"status": "metrics_differ" if mismatches else "passed", "task": task, "samples": len(actual),
              "positive_labels": int(np.sum(actual)), "threshold": .5, "metrics": recalculated,
              "recorded_metric_differences": mismatches,
              "configured_gate_threshold": args.gate_threshold,
              "configured_gate_metrics": calculate_binary_metrics(actual, probability, threshold=args.gate_threshold),
              "parameters": sum(p.numel() for p in model.parameters()), "torch": torch.__version__,
              "device": args.device,
              "input_sha256": {name: digest(path) for name, path in paths.items()},
              "scope": "Re-evaluation of consumed historical test data, not a new holdout, training result, or KV speedup."}
    np.savez_compressed(root / "predictions.npz", probability=probability, actual=actual)
    write_json(root / "audit.json", result)
    print(json.dumps(result, indent=2))
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
