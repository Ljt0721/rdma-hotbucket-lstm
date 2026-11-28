"""Collect preprocessing ablation results into one reproducible JSON file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict


VARIANTS = {
    "standard": {
        "description": "no clipping; mean and standard-deviation scaling",
        "model": "twitter-topology-transfer-standard-cpu",
        "dataset": "twitter-topology-transfer",
        "gate": "standard-cpu-gate",
    },
    "robust": {
        "description": "no clipping; median and interquartile-range scaling",
        "model": "twitter-topology-transfer-robust",
        "dataset": "twitter-topology-transfer-robust",
        "gate": "robust-cpu-gate",
    },
    "robust_winsorized": {
        "description": "training-only 0.1%/99.9% clipping; robust scaling",
        "model": "twitter-topology-transfer-clean",
        "dataset": "twitter-topology-transfer-clean",
        "gate": "cleaned-cpu-gate",
    },
    "standard_winsorized": {
        "description": "training-only 0.1%/99.9% clipping; standard scaling",
        "model": "twitter-topology-transfer-winsorized",
        "dataset": "twitter-topology-transfer-winsorized",
        "gate": "winsorized-cpu-gate",
    },
}


def read_json(path: Path) -> Dict[str, object]:
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def summarize(root: Path) -> Dict[str, object]:
    variants: Dict[str, object] = {}
    for name, definition in VARIANTS.items():
        metrics = read_json(
            root / "models" / "lstm" / definition["model"] / "metrics.json"
        )
        gate = read_json(
            root / "results" / "data-cleaning" / definition["gate"] / "selected_gate.json"
        )
        metadata = read_json(
            root / "data" / "training" / definition["dataset"] / "metadata.json"
        )
        variants[name] = {
            "description": definition["description"],
            "device": metrics["device"],
            "training_seed": 42,
            "epochs_completed": metrics["epochs_completed"],
            "best_epoch": metrics["best_epoch"],
            "feature_transform": metadata.get(
                "feature_transform",
                {
                    "scaler": "standard",
                    "clip_lower_quantile": None,
                    "clip_upper_quantile": None,
                },
            ),
            "default_threshold_test": metrics["test"],
            "validation_selected_gate": gate,
        }

    baseline = variants["standard"]
    baseline_default = baseline["default_threshold_test"]
    baseline_gate = baseline["validation_selected_gate"]["frozen_test"]
    for value in variants.values():
        current_default = value["default_threshold_test"]
        current_gate = value["validation_selected_gate"]["frozen_test"]
        value["delta_from_standard"] = {
            "default_precision_percentage_points": 100.0 * (
                current_default["precision"] - baseline_default["precision"]
            ),
            "default_recall_percentage_points": 100.0 * (
                current_default["recall"] - baseline_default["recall"]
            ),
            "default_f1": current_default["f1"] - baseline_default["f1"],
            "selected_gate_precision_percentage_points": 100.0 * (
                current_gate["precision"] - baseline_gate["precision"]
            ),
            "selected_gate_recall_percentage_points": 100.0 * (
                current_gate["recall"] - baseline_gate["recall"]
            ),
            "selected_gate_f1": current_gate["f1"] - baseline_gate["f1"],
        }

    audit = read_json(
        root / "results" / "data-cleaning" / "twitter-cluster045-audit.json"
    )
    return {
        "experiment": "Twitter topology-transfer preprocessing ablation",
        "comparison_control": (
            "same samples, split, LSTM architecture, CPU device, seed 42, batch "
            "size 512, early stopping, and validation-only gate selection"
        ),
        "raw_data_audit": audit,
        "variants": variants,
        "claim_boundary": (
            "classification changes do not establish end-to-end throughput improvement; "
            "fixed-request policy replay with copy cost is still required"
        ),
    }


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "results" / "data-cleaning" / "preprocessing-ablation.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = summarize(args.root.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
    print("summary={}".format(args.output.resolve()))


if __name__ == "__main__":
    main()
