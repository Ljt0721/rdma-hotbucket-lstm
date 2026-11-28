"""Run a small, validation-selected LSTM hyperparameter sweep."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


CONFIGURATIONS: List[Dict[str, object]] = [
    {"name": "hidden-16", "arguments": ["--hidden-size", "16"]},
    {"name": "hidden-64", "arguments": ["--hidden-size", "64"]},
    {"name": "learning-rate-5e-4", "arguments": ["--learning-rate", "0.0005"]},
    {"name": "learning-rate-2e-3", "arguments": ["--learning-rate", "0.002"]},
    {
        "name": "positive-weight-0.5",
        "arguments": ["--positive-class-weight-scale", "0.5"],
    },
    {
        "name": "positive-weight-0.75",
        "arguments": ["--positive-class-weight-scale", "0.75"],
    },
    {"name": "regression-weight-0.1", "arguments": ["--regression-weight", "0.1"]},
    {
        "name": "two-layer-64",
        "arguments": [
            "--hidden-size", "64", "--layers", "2", "--dropout", "0.1",
        ],
    },
]


def read_json(path: Path) -> Dict[str, object]:
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def run(command: List[str], root: Path) -> None:
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=root, check=True)


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=root / "data" / "training" / "twitter-topology-transfer-winsorized",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "results" / "hyperparameter-sweep",
    )
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    dataset_dir = args.dataset_dir.resolve()
    output_dir = args.output_dir.resolve()
    model_root = root / "models" / "lstm" / "hyperparameter-sweep"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_root.mkdir(parents=True, exist_ok=True)

    baseline_metrics = read_json(
        root / "models" / "lstm" / "twitter-topology-transfer-winsorized" /
        "metrics.json"
    )
    baseline_gate = read_json(
        root / "results" / "data-cleaning" / "winsorized-cpu-gate" /
        "selected_gate.json"
    )
    runs: Dict[str, object] = {
        "baseline": {
            "changed_arguments": [],
            "validation_at_0_5": baseline_metrics["validation"],
            "test_at_0_5": baseline_metrics["test"],
            "validation_selected_gate": baseline_gate["selected_validation"],
            "frozen_test_gate": baseline_gate["frozen_test"],
            "best_epoch": baseline_metrics["best_epoch"],
            "epochs_completed": baseline_metrics["epochs_completed"],
        }
    }
    for configuration in CONFIGURATIONS:
        name = str(configuration["name"])
        model_dir = model_root / name
        gate_dir = output_dir / name
        metrics_path = model_dir / "metrics.json"
        gate_path = gate_dir / "selected_gate.json"
        if args.force or not metrics_path.exists():
            run(
                [
                    sys.executable,
                    "-m",
                    "ml.train",
                    "--dataset-dir",
                    str(dataset_dir),
                    "--output-dir",
                    str(model_dir),
                    "--epochs",
                    "60",
                    "--patience",
                    "8",
                    "--batch-size",
                    "512",
                    "--device",
                    args.device,
                    "--seed",
                    "42",
                    *[str(value) for value in configuration["arguments"]],
                ],
                root,
            )
        if args.force or not gate_path.exists():
            run(
                [
                    sys.executable,
                    "-m",
                    "ml.tune_probability_threshold",
                    "--checkpoint",
                    str(model_dir / "hotbucket_lstm.pt"),
                    "--dataset-dir",
                    str(dataset_dir),
                    "--output-dir",
                    str(gate_dir),
                    "--minimum-precision",
                    "0.5",
                    "--device",
                    args.device,
                ],
                root,
            )
        metrics = read_json(metrics_path)
        gate = read_json(gate_path)
        runs[name] = {
            "changed_arguments": configuration["arguments"],
            "validation_at_0_5": metrics["validation"],
            "test_at_0_5": metrics["test"],
            "validation_selected_gate": gate["selected_validation"],
            "frozen_test_gate": gate["frozen_test"],
            "best_epoch": metrics["best_epoch"],
            "epochs_completed": metrics["epochs_completed"],
        }

    selected_name, selected = max(
        runs.items(),
        key=lambda item: item[1]["validation_selected_gate"]["f1"],
    )
    result = {
        "selection_split": "validation only",
        "selection_objective": (
            "highest validation F1 after selecting the highest-recall threshold "
            "with validation precision >= 0.5"
        ),
        "fixed_settings": {
            "dataset": str(dataset_dir),
            "device": args.device,
            "seed": 42,
            "epochs": 60,
            "patience": 8,
            "batch_size": 512,
        },
        "runs": runs,
        "selected_configuration": selected_name,
        "selected_validation": selected["validation_selected_gate"],
        "selected_frozen_test": selected["frozen_test_gate"],
        "warning": (
            "This is an exploratory single-seed sweep. The current test split has "
            "already been inspected and must not be presented as a final untouched test."
        ),
    }
    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
    print(json.dumps(result, indent=2), flush=True)
    print("summary={}".format(summary_path), flush=True)


if __name__ == "__main__":
    main()
