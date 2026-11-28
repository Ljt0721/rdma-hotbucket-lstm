"""Convert raw trace CSV files into chronological LSTM datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ml.dataset import FEATURE_NAMES, build_dataset, discover_trace_files


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=root / "data" / "traces" / "raw")
    parser.add_argument(
        "--trace-files",
        nargs="+",
        type=Path,
        help="explicit trace files; when set, raw-dir discovery is skipped",
    )
    parser.add_argument("--output-dir", type=Path, default=root / "data" / "training")
    parser.add_argument("--sequence-length", type=int, default=6)
    parser.add_argument("--prediction-horizon-windows", type=int, default=1)
    parser.add_argument("--minimum-persistent-hot-windows", type=int, default=1)
    parser.add_argument(
        "--require-current-hotspot",
        action="store_true",
        help="build samples only after the latest observed window is already severe",
    )
    parser.add_argument(
        "--feature-names",
        nargs="+",
        default=list(FEATURE_NAMES),
        help="ordered trace columns used as LSTM inputs",
    )
    parser.add_argument(
        "--ignore-dataset-split",
        action="store_true",
        help="use chronological splits within every trace instead of dataset_split",
    )
    parser.add_argument(
        "--severe-get-threshold",
        type=int,
        default=None,
        help="override thresholds stored in traces",
    )
    parser.add_argument(
        "--scaler",
        choices=("standard", "robust"),
        default="standard",
        help="feature scaling fitted on the training split only",
    )
    parser.add_argument(
        "--clip-lower-quantile",
        type=float,
        default=None,
        help="optional training-only lower winsorization quantile",
    )
    parser.add_argument(
        "--clip-upper-quantile",
        type=float,
        default=None,
        help="optional training-only upper winsorization quantile",
    )
    args = parser.parse_args()
    if (args.clip_lower_quantile is None) != (args.clip_upper_quantile is None):
        parser.error("both clipping quantiles must be supplied together")
    if args.clip_lower_quantile is not None and not (
        0.0 <= args.clip_lower_quantile < args.clip_upper_quantile <= 1.0
    ):
        parser.error("clipping quantiles must satisfy 0 <= lower < upper <= 1")
    return args


def main() -> None:
    args = parse_args()
    paths = (
        [path.resolve() for path in args.trace_files]
        if args.trace_files
        else discover_trace_files(args.raw_dir.resolve())
    )
    metadata = build_dataset(
        paths=paths,
        output_dir=args.output_dir.resolve(),
        sequence_length=args.sequence_length,
        prediction_horizon_windows=args.prediction_horizon_windows,
        minimum_persistent_hot_windows=args.minimum_persistent_hot_windows,
        require_current_hotspot=args.require_current_hotspot,
        feature_names=args.feature_names,
        respect_dataset_split=not args.ignore_dataset_split,
        severe_get_threshold=args.severe_get_threshold,
        scaler=args.scaler,
        clip_lower_quantile=args.clip_lower_quantile,
        clip_upper_quantile=args.clip_upper_quantile,
    )
    print(json.dumps(metadata["splits"], indent=2))
    print("dataset={}".format(args.output_dir.resolve()))


if __name__ == "__main__":
    main()
