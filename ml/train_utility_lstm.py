"""Train a compact sequence model on paired copy/no-copy utility labels."""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml.dataset import load_split
from ml.model import build_model
from ml.train_utility_gbdt import (
    calculate_binary_metrics,
    labels_for_split,
    load_labels,
    utility_metrics,
)
from ml.utility_model import signed_expm1, signed_log1p


def select_labeled_samples(
    split: Dict[str, np.ndarray], labels: Dict[Tuple[str, int, int], float]
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    indices = []
    values = []
    for index in range(split["x"].shape[0]):
        key = (
            str(split["trace_id"][index]),
            int(split["target_window"][index]),
            int(split["bucket_id"][index]),
        )
        if key in labels:
            indices.append(index)
            values.append(labels[key])
    selected_indices = np.asarray(indices, dtype=np.int64)
    selected = {
        key: value[selected_indices]
        for key, value in split.items()
        if isinstance(value, np.ndarray) and value.shape[0] == split["x"].shape[0]
    }
    if not values:
        raise ValueError("split has no samples matching the supplied utility labels")
    return selected, np.asarray(values, dtype=np.float64)


def make_loader(
    split: Dict[str, np.ndarray], utility: np.ndarray, batch_size: int, shuffle: bool
) -> DataLoader:
    return DataLoader(
        TensorDataset(
            torch.from_numpy(split["x"]).float(),
            torch.from_numpy((utility > 0.0).astype(np.float32)),
            torch.from_numpy(signed_log1p(utility).astype(np.float32)),
            torch.from_numpy(utility.astype(np.float32)),
        ),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
    )


def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    probabilities = []
    transformed_utility = []
    model.eval()
    with torch.no_grad():
        for x, _beneficial, _utility, _raw_utility in loader:
            logit, prediction = model(x.to(device))
            probabilities.append(torch.sigmoid(logit).cpu().numpy())
            transformed_utility.append(prediction.cpu().numpy())
    return np.concatenate(probabilities), signed_expm1(np.concatenate(transformed_utility))


def make_model_config(
    args: argparse.Namespace, input_size: int, sequence_length: int
) -> Dict[str, object]:
    if args.architecture in ("utility-lstm", "utility-gru"):
        return {
            "input_size": input_size,
            "hidden_size": args.hidden_size,
            "num_layers": args.layers,
            "dropout": args.dropout,
        }
    if args.architecture == "utility-tcn":
        return {
            "input_size": input_size,
            "channels": args.tcn_channels,
            "levels": args.tcn_levels,
            "kernel_size": args.tcn_kernel_size,
            "dropout": args.dropout,
        }
    if args.architecture == "utility-tsmixer":
        return {
            "input_size": input_size,
            "sequence_length": sequence_length,
            "hidden_size": args.mixer_hidden_size,
            "blocks": args.mixer_blocks,
            "dropout": args.dropout,
        }
    if args.architecture == "utility-mlp":
        return {
            "input_size": input_size,
            "sequence_length": sequence_length,
            "hidden_size": args.mlp_hidden_size,
            "dropout": args.dropout,
        }
    raise ValueError("unsupported utility architecture: {}".format(args.architecture))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--architecture",
        choices=(
            "utility-lstm",
            "utility-gru",
            "utility-tcn",
            "utility-tsmixer",
            "utility-mlp",
        ),
        default="utility-lstm",
    )
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--tcn-channels", type=int, default=16)
    parser.add_argument("--tcn-levels", type=int, default=2)
    parser.add_argument("--tcn-kernel-size", type=int, default=3)
    parser.add_argument("--mixer-hidden-size", type=int, default=16)
    parser.add_argument("--mixer-blocks", type=int, default=2)
    parser.add_argument("--mlp-hidden-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--regression-weight", type=float, default=0.5)
    parser.add_argument("--classification-weight", type=float, default=1.0)
    parser.add_argument("--regret-weight", type=float, default=0.0)
    parser.add_argument(
        "--selection-metric",
        choices=("log-mae", "decision-regret", "combined"),
        default="log-mae",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--allow-partial-labels", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    if device.type == "cpu":
        torch.set_num_threads(1)

    dataset_dir = args.dataset_dir.resolve()
    metadata = json.loads((dataset_dir / "metadata.json").read_text(encoding="utf-8"))
    labels = load_labels(args.labels.resolve())
    splits = {name: load_split(dataset_dir, name) for name in ("train", "validation", "test")}
    if args.allow_partial_labels:
        selected = {
            name: select_labeled_samples(split, labels)
            for name, split in splits.items()
        }
        splits = {name: value[0] for name, value in selected.items()}
        utility = {name: value[1] for name, value in selected.items()}
    else:
        utility = {name: labels_for_split(split, labels) for name, split in splits.items()}
    loaders = {
        name: make_loader(split, utility[name], args.batch_size, name == "train")
        for name, split in splits.items()
    }

    model_config = make_model_config(
        args,
        input_size=int(splits["train"]["x"].shape[2]),
        sequence_length=int(splits["train"]["x"].shape[1]),
    )
    model = build_model(args.architecture, model_config).to(device)
    positive = float(np.sum(utility["train"] > 0.0))
    negative = float(utility["train"].shape[0] - positive)
    positive_weight = torch.tensor(negative / positive, device=device)
    utility_scale = float(np.median(np.abs(utility["train"])))
    utility_scale = max(utility_scale, 1.0)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    stale_epochs = 0
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, beneficial, target_utility, raw_utility in loaders["train"]:
            x = x.to(device)
            beneficial = beneficial.to(device)
            target_utility = target_utility.to(device)
            raw_utility = raw_utility.to(device)
            optimizer.zero_grad(set_to_none=True)
            logit, predicted_utility = model(x)
            classification_loss = nn.functional.binary_cross_entropy_with_logits(
                logit,
                beneficial,
                pos_weight=positive_weight,
                reduction="mean",
            )
            regression_loss = nn.functional.smooth_l1_loss(
                predicted_utility, target_utility
            )
            action_probability = torch.sigmoid(logit)
            regret_loss = torch.where(
                raw_utility > 0.0,
                (1.0 - action_probability) * raw_utility,
                action_probability * (-raw_utility),
            ).mean() / utility_scale
            loss = (
                args.classification_weight * classification_loss
                + args.regression_weight * regression_loss
                + args.regret_weight * regret_loss
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        probability, predicted = evaluate(model, loaders["validation"], device)
        transformed_actual = signed_log1p(utility["validation"])
        transformed_predicted = signed_log1p(predicted)
        validation_loss = float(np.mean(np.abs(transformed_predicted - transformed_actual)))
        validation_regret = float(np.mean(np.where(
            utility["validation"] > 0.0,
            (1.0 - probability) * utility["validation"],
            probability * (-utility["validation"]),
        )))
        if args.selection_metric == "decision-regret":
            selection_score = validation_regret
        elif args.selection_metric == "combined":
            selection_score = validation_loss + validation_regret / utility_scale
        else:
            selection_score = validation_loss
        sign = calculate_binary_metrics((utility["validation"] > 0.0), probability)
        history.append({
            "epoch": epoch,
            "validation_log_mae": validation_loss,
            "validation_decision_regret_ms": validation_regret,
            "selection_score": selection_score,
            "validation_f1": sign["f1"],
        })
        print(
            "epoch {:03d} val_log_mae={:.5f} regret_ms={:.2f} sign_f1={:.4f}".format(
                epoch, validation_loss, validation_regret, sign["f1"]
            )
        )
        if selection_score < best_loss - 1e-4:
            best_loss = selection_score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                break

    if best_state is None:
        raise RuntimeError("utility model did not produce a checkpoint")
    model.load_state_dict(best_state)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "architecture": args.architecture,
        "model_config": model_config,
        "model_state_dict": best_state,
        "feature_names": metadata["feature_names"],
        "feature_mean": metadata["feature_mean"],
        "feature_std": metadata["feature_std"],
        "feature_transform": metadata.get("feature_transform"),
        "sequence_length": metadata["sequence_length"],
        "prediction_horizon_windows": metadata["prediction_horizon_windows"],
        "require_current_hotspot": bool(metadata["require_current_hotspot"]),
        "best_epoch": best_epoch,
        "utility_transform": "signed_log1p",
        "classification_weight": args.classification_weight,
        "regression_weight": args.regression_weight,
        "regret_weight": args.regret_weight,
        "selection_metric": args.selection_metric,
    }
    checkpoint_path = output_dir / "hotbucket_{}.pt".format(
        args.architecture.replace("-", "_")
    )
    torch.save(checkpoint, checkpoint_path)
    result: Dict[str, object] = {
        "architecture": args.architecture,
        "device": str(device),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "training_seconds": time.perf_counter() - started,
        "best_epoch": best_epoch,
        "checkpoint": str(checkpoint_path),
        "matched_labels": {
            name: int(values.shape[0]) for name, values in utility.items()
        },
    }
    for name in ("validation", "test"):
        probability, predicted = evaluate(model, loaders[name], device)
        decision_regret = float(np.mean(np.where(
            utility[name] > 0.0,
            (1.0 - probability) * utility[name],
            probability * (-utility[name]),
        )))
        result[name] = {
            **calculate_binary_metrics((utility[name] > 0.0), probability),
            **utility_metrics(utility[name], predicted),
            "decision_regret_ms": decision_regret,
        }
    (output_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
