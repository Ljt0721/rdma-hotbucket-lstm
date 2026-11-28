"""Interleave CPU inference measurements for multiple neural checkpoints."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from ml.dataset import load_split
from ml.model import load_model_from_checkpoint


def parse_checkpoint(value: str) -> Tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("checkpoint must use name=path")
    name, path = value.split("=", 1)
    if not name or not path:
        raise argparse.ArgumentTypeError("checkpoint must use name=path")
    return name, Path(path)


def summarize(samples: List[float]) -> Dict[str, float]:
    values = np.asarray(samples, dtype=np.float64)
    return {
        "mean_ms": statistics.fmean(samples),
        "median_ms": statistics.median(samples),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
        "minimum_ms": float(values.min()),
        "maximum_ms": float(values.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="append", type=parse_checkpoint, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bucket-count", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--cpu-threads", type=int, default=1)
    args = parser.parse_args()

    torch.set_num_threads(args.cpu_threads)
    split = load_split(args.dataset_dir.resolve(), "test")
    x = torch.from_numpy(split["x"][: args.bucket_count]).float()
    models = []
    for name, path in args.checkpoint:
        checkpoint = torch.load(path.resolve(), map_location="cpu", weights_only=False)
        model = load_model_from_checkpoint(checkpoint).eval()
        models.append((name, str(checkpoint.get("architecture", "unknown")), model))

    def run(model: torch.nn.Module) -> None:
        with torch.no_grad():
            first, second = model(x)
            torch.sigmoid(first).sum()
            second.sum()

    for _ in range(args.warmup):
        for _name, _architecture, model in models:
            run(model)

    samples: Dict[str, List[float]] = {name: [] for name, _architecture, _model in models}
    for iteration in range(args.iterations):
        order = models if iteration % 2 == 0 else list(reversed(models))
        for name, _architecture, model in order:
            started = time.perf_counter_ns()
            run(model)
            samples[name].append((time.perf_counter_ns() - started) / 1_000_000.0)

    result = {
        "device": "cpu",
        "cpu_threads": args.cpu_threads,
        "bucket_count": args.bucket_count,
        "sequence_length": int(x.shape[1]),
        "features": int(x.shape[2]),
        "warmup_iterations": args.warmup,
        "measured_iterations": args.iterations,
        "models": {
            name: {
                "architecture": architecture,
                **summarize(samples[name]),
            }
            for name, architecture, _model in models
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
