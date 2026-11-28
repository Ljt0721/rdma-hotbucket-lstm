"""Exploratory forecasting screen; not an end-to-end KV speedup experiment."""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.metadata
import json
import os
import time
import traceback
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

CHECKPOINTS = {
    "toto-4m": "Datadog/Toto-2.0-4m",
    "toto-22m": "Datadog/Toto-2.0-22m",
    "toto-313m": "Datadog/Toto-2.0-313m",
    "chronos-2": "amazon/chronos-2",
    "chronos-bolt-tiny": "amazon/chronos-bolt-tiny",
    "tirex-2": "NX-AI/TiRex-2",
    "timesfm-3": "google/timesfm-3.0-pytorch",
}
CHECKPOINT_REVISIONS = {
    "toto-4m": "8306a9801cf98c0f5ffe4b2dcc8f496e616d84d9",
    "toto-22m": "685e4ae3e2be8d8998025e53dd98e7fdcb296a89",
    "toto-313m": "a7bab288f5e95f8606f8306f86659357e1c001ef",
    "chronos-2": "29ec3766d36d6f73f0696f85560a422f50e8498c",
    "chronos-bolt-tiny": "a0e552de83495b5c28c14c71c374f3e33280b340",
    "tirex-2": "30788a311699acba7e6393ad9700ea7b7cb9bb2d",
    "timesfm-3": "43046b85ec22d584a13f8098c2ed39c889e129c2",
}
BASELINES = ("last-value", "recent-trend", "ewma", "ridge", "small-lstm")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def csv_rows(path, rows):
    if rows:
        with Path(path).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def origins(data, context, horizon, begin, end):
    """Selection depends on observed activity, never on future labels."""
    times = np.arange(max(context, begin), end - horizon + 1)
    if len(times) == 0:
        return np.empty((0, 2), dtype=np.int64)
    counts = data[:, 0, :]
    cumulative = np.pad(counts.cumsum(axis=-1), ((0, 0), (1, 0)))
    active = cumulative[:, times] - cumulative[:, times - min(6, context)] > 0
    buckets, indices = np.nonzero(active)
    return np.column_stack((buckets, times[indices]))


def prepare(args):
    import pandas as pd
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    parts = {name: {"x": [], "y": [], "threshold": [], "trace": [], "bucket": [], "origin": []}
             for name in ("train", "validation")}
    sources, skipped = {}, []
    for entry in manifest:
        trace = entry["trace_id"]
        path = args.manifest.parent / (trace + ".csv")
        frame = pd.read_csv(path, usecols=["window_id", "bucket_id", "get_count", "put_count"])
        frame = frame.sort_values(["bucket_id", "window_id"])
        b, t = int(entry["bucket_count"]), int(entry["window_count"])
        if len(frame) != b * t or frame.duplicated(["window_id", "bucket_id"]).any():
            raise ValueError("source must have a complete unique bucket/window grid")
        if not np.array_equal(frame["window_id"].to_numpy().reshape(b, t), np.tile(np.arange(t), (b, 1))):
            raise ValueError("noncontiguous source windows")
        data = frame[["get_count", "put_count"]].to_numpy(dtype=np.float32).reshape(b, t, 2).transpose(0, 2, 1)
        if not np.isfinite(data).all() or (data < 0).any():
            raise ValueError("invalid request count")
        train_end, validation_end = int(t * .70), int(t * .85)
        positive_train = data[:, 0, :train_end]
        positive_train = positive_train[positive_train > 0]
        threshold = max(1.0, float(np.quantile(positive_train, .95))) if len(positive_train) else 1.0
        used = {}
        for split, begin, end, cap in (("train", 0, train_end, args.train_cases_per_trace),
                                       ("validation", train_end, validation_end, args.validation_cases_per_trace)):
            candidates = origins(data, args.context, args.horizon, begin, end)
            rng = np.random.default_rng(args.seed + zlib.crc32((trace + split).encode()))
            if len(candidates) > cap:
                candidates = candidates[np.sort(rng.choice(len(candidates), cap, replace=False))]
            used[split] = len(candidates)
            for bucket, origin in candidates:
                p = parts[split]
                p["x"].append(data[bucket, :, origin - args.context:origin])
                p["y"].append(data[bucket, :, origin:origin + args.horizon])
                p["threshold"].append(threshold)
                p["trace"].append(trace)
                p["bucket"].append(int(bucket))
                p["origin"].append(int(origin))
        sources[trace] = {"sha256": digest(path), "windows": t, "train_end": train_end,
                          "validation_end": validation_end, "threshold_from_training_only": threshold, **used}
        if not used["validation"]:
            skipped.append(trace)
        print(f"prepared {trace}: {used}", flush=True)
    arrays = {}
    for split, columns in parts.items():
        if not columns["x"]:
            raise ValueError(f"no {split} cases with requested context")
        for name, values in columns.items():
            arrays[f"{split}_{name}"] = np.asarray(values)
    np.savez_compressed(output / "cases.npz", **arrays)
    write_json(output / "metadata.json", {
        "context": args.context, "horizon": args.horizon, "channels": ["GET", "PUT"],
        "seed": args.seed, "sources": sources, "skipped_validation_traces": skipped,
        "train_cases": len(arrays["train_x"]), "validation_cases": len(arrays["validation_x"]),
        "cases_sha256": digest(output / "cases.npz"),
        "scope": "Already inspected Twitter-derived development data, including traces with historical test labels. Chronological train <70%, validation 70-85%; label horizons never cross boundaries. No new untouched final test is used. Not proof of pretraining non-contamination.",
        "selection": "Uniform seeded sample per trace from origins with GET activity in the latest six observed windows. No selection using future load. Long-context cohorts differ; compare models only within each cohort.",
    })
    print(f"Saved {output}", flush=True)


def metrics(target, prediction, thresholds, traces):
    if target.shape != prediction.shape or not np.isfinite(prediction).all():
        raise ValueError("invalid forecast shape or nonfinite output")
    truth, estimate = target[:, 0], prediction[:, 0]
    error = np.abs(truth - estimate)
    actual_hot = (truth > thresholds[:, None]).sum(axis=1) >= 2
    predicted_hot = (estimate > thresholds[:, None]).sum(axis=1) >= 2
    tp = int((actual_hot & predicted_hot).sum())
    fp = int((~actual_hot & predicted_hot).sum())
    fn = int((actual_hot & ~predicted_hot).sum())
    macro = []
    for trace in np.unique(traces):
        selected = traces == trace
        denominator = float(truth[selected].sum())
        if denominator:
            macro.append(float(error[selected].sum()) / denominator * 100)
    return {"get_mae": float(error.mean()), "get_wape_pct": float(error.sum() / max(1, truth.sum()) * 100),
            "trace_macro_wape_pct": float(np.mean(macro)) if macro else None,
            "persistent_hot_f1": 2 * tp / max(1, 2 * tp + fp + fn),
            "true_hot_cases": int(actual_hot.sum()), "predicted_hot_cases": int(predicted_hot.sum()),
            "true_positive": tp, "false_positive": fp, "false_negative": fn}


def normalized(x):
    scale = np.maximum(1, x.mean(axis=-1, keepdims=True))
    return np.log1p(x / scale), scale


class Predictor:
    def __init__(self, name, x_train, y_train, horizon, device, folder, seed, frozen_folder=None):
        import torch
        self.name, self.horizon, self.device = name, horizon, device
        self.model = None
        self.info = {"model": name}
        if name in ("last-value", "recent-trend", "ewma"):
            self.device = "cpu"
            return
        if name == "ridge":
            self.device = "cpu"
            from sklearn.linear_model import Ridge
            import joblib
            if frozen_folder is not None:
                path = Path(frozen_folder) / "ridge.joblib"
                self.model = joblib.load(path)
                self.info.update(fitted_on="none; reused frozen local artifact", artifact_sha256=digest(path))
                return
            z, scale = normalized(x_train)
            self.model = Ridge(alpha=1.0).fit(z.reshape(len(z), -1), np.log1p(y_train / scale).reshape(len(z), -1))
            joblib.dump(self.model, folder / "ridge.joblib")
            self.info["fitted_on"] = "chronological training cases only"
            return
        if name == "small-lstm":
            class SmallLSTM(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.encoder = torch.nn.LSTM(2, 32, batch_first=True)
                    self.head = torch.nn.Sequential(torch.nn.Linear(32, 2 * horizon), torch.nn.Softplus())
                def forward(self, x):
                    values, _ = self.encoder(x)
                    return self.head(values[:, -1])
            torch.manual_seed(seed)
            self.model = SmallLSTM().to(device)
            if frozen_folder is not None:
                path = Path(frozen_folder) / "weights.pt"
                self.model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
                self.model.eval()
                self.info.update(fitted_on="none; reused frozen local artifact", artifact_sha256=digest(path))
                return
            z, scale = normalized(x_train)
            x = torch.as_tensor(z.transpose(0, 2, 1).copy(), dtype=torch.float32, device=device)
            y = torch.as_tensor(np.log1p(y_train / scale).reshape(len(x), -1), dtype=torch.float32, device=device)
            optimizer = torch.optim.AdamW(self.model.parameters(), lr=.003, weight_decay=.0001)
            history = []
            for epoch in range(40):
                self.model.train()
                permutation = torch.randperm(len(x), device=device)
                losses = []
                for indices in permutation.split(128):
                    optimizer.zero_grad(set_to_none=True)
                    loss = torch.nn.functional.smooth_l1_loss(self.model(x[indices]), y[indices])
                    loss.backward()
                    optimizer.step()
                    losses.append(float(loss.detach()))
                history.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses))})
                if (epoch + 1) % 10 == 0:
                    print(f"small-lstm epoch={epoch+1} loss={history[-1]['train_loss']:.6f}", flush=True)
            self.model.eval()
            torch.save(self.model.state_dict(), folder / "weights.pt")
            csv_rows(folder / "training.csv", history)
            self.info["fitted_on"] = "training only, fixed 40 epochs; no validation-based early stopping"
            self.info["parameters"] = sum(p.numel() for p in self.model.parameters())
            return
        if name.startswith("toto-") and x_train.shape[-1] % 32:
            raise ValueError("Toto 2 low-level forecast requires full 32-observation patches; refusing to invent observed zero padding")
        from huggingface_hub import snapshot_download
        model_id = CHECKPOINTS[name]
        self.snapshot = snapshot_download(model_id, revision=CHECKPOINT_REVISIONS[name],
                                          allow_patterns=["*.json", "*.safetensors", "README.md", "LICENSE*"])
        self.info.update({"checkpoint": model_id, "revision": Path(self.snapshot).name,
                          "fitted_on": "none; frozen public pretrained checkpoint"})
        if name.startswith("toto-"):
            from toto2 import Toto2Model
            self.model = Toto2Model.from_pretrained(self.snapshot).to(device).eval()
        elif name.startswith("chronos-"):
            from chronos import BaseChronosPipeline
            self.model = BaseChronosPipeline.from_pretrained(self.snapshot, device_map=device, torch_dtype=torch.float32)
        elif name == "tirex-2":
            from tirex2 import load_model
            self.model = load_model(self.snapshot, device=device, compile=False, cuda_graphs=False, use_flex_attention=False)
            self.info["pad_context"] = False
            self.info["execution"] = "native eager PyTorch fallback; no Triton or CUDA graphs"
            self.info["streaming"] = "full observed context recomputed per call; no state-carrying API claim"
        elif name == "timesfm-3":
            from timesfm3 import ModelConfig, TimesFM3Evaluator
            self.model = TimesFM3Evaluator(ModelConfig(checkpoint_path=self.snapshot,
                                                      per_core_batch_size=16, device=device))
            self.info["weight_license"] = "timesfm-non-commercial-license-v1.0; academic non-production test only"
            self.info["symmetric_averaging"] = False

    def move(self, device):
        self.device = device
        if self.name in ("ridge", "last-value", "recent-trend", "ewma"):
            return
        if self.name.startswith("chronos-"):
            self.model.model.to(device)
        elif self.name == "tirex-2":
            from tirex2 import load_model
            self.model = load_model(self.snapshot, device=device, compile=False, cuda_graphs=False, use_flex_attention=False)
        elif self.name == "timesfm-3":
            self.model.model.to(device)
            import torch
            self.model.device = torch.device(device)
        else:
            self.model.to(device)

    def predict(self, x):
        import torch
        h = self.horizon
        if self.name == "last-value":
            return np.repeat(x[..., -1:], h, axis=-1)
        if self.name == "recent-trend":
            return np.maximum(0, x[..., -1:] + (x[..., -1:] - x[..., -2:-1]) * np.arange(1, h + 1))
        if self.name == "ewma":
            value = x[..., 0].copy()
            for i in range(1, x.shape[-1]):
                value = .3 * x[..., i] + .7 * value
            return np.repeat(value[..., None], h, axis=-1)
        if self.name in ("ridge", "small-lstm"):
            z, scale = normalized(x)
            if self.name == "ridge":
                output = self.model.predict(z.reshape(len(z), -1)).reshape(len(x), 2, h)
            else:
                values = torch.as_tensor(z.transpose(0, 2, 1).copy(), dtype=torch.float32, device=self.device)
                output = self.model(values).detach().cpu().numpy().reshape(len(x), 2, h)
            return np.maximum(0, np.expm1(output) * scale)
        if self.name.startswith("toto-"):
            value = torch.as_tensor(x, dtype=torch.float32, device=self.device)
            result = self.model.forecast({"target": value, "target_mask": torch.ones_like(value, dtype=torch.bool),
                "series_ids": torch.zeros(value.shape[:2], dtype=torch.long, device=self.device)},
                horizon=h, decode_block_size=None, has_missing_values=False)
            return result[4].detach().cpu().numpy()
        if self.name == "chronos-2":
            result = self.model.predict(x, prediction_length=h, batch_size=len(x), cross_learning=False)
            median_index = list(self.model.quantiles).index(.5)
            return np.stack([v[:, median_index, :].detach().cpu().numpy() for v in result])
        if self.name == "chronos-bolt-tiny":
            tensor = torch.as_tensor(x.reshape(-1, x.shape[-1]), dtype=torch.float32)
            result = self.model.predict(tensor, prediction_length=h)
            return result[:, 4, :].detach().cpu().numpy().reshape(len(x), 2, h)
        if self.name == "tirex-2":
            from tirex2 import TimeseriesType
            inputs = [TimeseriesType(target=torch.as_tensor(v), past_covariates=None, future_covariates=None) for v in x]
            with torch.compiler.set_stance("force_eager"):
                results = self.model.forecast(inputs, prediction_length=h, output_type="numpy", pad_context=False)
            return np.stack([v[:, 4, :] for v in results])
        if self.name == "timesfm-3":
            values = self.model.predict_batch([v for v in x], horizon=h, return_quantiles=True,
                                               use_symmetric_averaging=False)
            return np.stack([v.forecast for v in values])
        raise ValueError("unrecognized model")


def batched(predictor, x, batch_size):
    return np.maximum(0, np.concatenate([predictor.predict(x[i:i + batch_size]) for i in range(0, len(x), batch_size)]))


def latency(predictor, x, batch_size, repeats=5):
    import torch
    values = []
    for i in range(repeats + 2):
        if predictor.device == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        output = batched(predictor, x, batch_size)
        if predictor.device == "cuda":
            torch.cuda.synchronize()
        if not np.isfinite(output).all():
            raise ValueError("nonfinite forecast during latency measurement")
        if i >= 2:
            values.append((time.perf_counter() - started) * 1000)
    return {"p50_ms": float(np.median(values)), "p95_ms": float(np.quantile(values, .95)),
            "batch_cases": len(x), "microbatch": batch_size, "repeats": repeats}


def run(args):
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested CUDA is unavailable")
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    source = args.dataset_dir / "cases.npz"
    meta = json.loads((args.dataset_dir / "metadata.json").read_text())
    if digest(source) != meta["cases_sha256"]:
        raise ValueError("prepared data changed")
    data = dict(np.load(source, allow_pickle=False))
    versions = {name: importlib.metadata.version(name) for name in ("torch", "numpy", "pandas", "chronos-forecasting", "toto-models", "tirex-2")}
    try:
        versions["timesfm"] = importlib.metadata.version("timesfm")
    except importlib.metadata.PackageNotFoundError:
        pass
    settings = {"status": "running", "context": meta["context"], "horizon": meta["horizon"],
        "dataset": str(args.dataset_dir.resolve()), "dataset_sha256": digest(source), "versions": versions,
        "device": args.device, "models": args.models, "batch_size": args.batch_size, "seed": args.seed,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "scope": "Exploratory consumed development validation only. Forecasting accuracy and latency, not actual total KV completion time or a universal SOTA claim.",
        "source_sha256": digest(__file__)}
    write_json(root / "settings.json", settings)
    rows = []
    for name in args.models:
        folder = root / name
        folder.mkdir()
        predictor = None
        row = {"model": name, "status": "pending", "get_mae": None, "get_wape_pct": None,
               "trace_macro_wape_pct": None, "persistent_hot_f1": None,
               "cpu_1_p50_ms": None, "cpu_64_p50_ms": None, "gpu_64_p50_ms": None, "error": ""}
        try:
            print(f"Starting {name}, context={meta['context']}", flush=True)
            started = time.perf_counter()
            predictor = Predictor(name, data["train_x"], data["train_y"], meta["horizon"], args.device, folder, args.seed)
            load_seconds = time.perf_counter() - started
            with torch.inference_mode():
                predicted = batched(predictor, data["validation_x"], args.batch_size)
                result = metrics(data["validation_y"], predicted, data["validation_threshold"], data["validation_trace"])
                timing = {}
                if predictor.device == "cuda":
                    timing["gpu_64"] = latency(predictor, data["validation_x"][:64], args.batch_size)
                predictor.move("cpu")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                timing["cpu_1"] = latency(predictor, data["validation_x"][:1], args.batch_size)
                timing["cpu_64"] = latency(predictor, data["validation_x"][:64], args.batch_size)
            np.savez_compressed(folder / "predictions.npz", predictions=predicted)
            csv_rows(folder / "cases.csv", [{"trace": str(data["validation_trace"][i]),
                "bucket": int(data["validation_bucket"][i]), "origin": int(data["validation_origin"][i]),
                "threshold": float(data["validation_threshold"][i]), "get_actual": float(data["validation_y"][i, 0].sum()),
                "get_predicted": float(predicted[i, 0].sum())} for i in range(len(predicted))])
            by_trace = []
            for trace in np.unique(data["validation_trace"]):
                selected = data["validation_trace"] == trace
                by_trace.append({"trace": str(trace), "cases": int(selected.sum()),
                    **metrics(data["validation_y"][selected], predicted[selected],
                              data["validation_threshold"][selected], data["validation_trace"][selected])})
            csv_rows(folder / "by_trace.csv", by_trace)
            write_json(folder / "metrics.json", {"accuracy": result, "timing": timing, "load_or_fit_seconds": load_seconds, **predictor.info})
            row.update({key: result[key] for key in ("get_mae", "get_wape_pct", "trace_macro_wape_pct", "persistent_hot_f1")})
            row.update(status="complete", cpu_1_p50_ms=timing["cpu_1"]["p50_ms"], cpu_64_p50_ms=timing["cpu_64"]["p50_ms"],
                       gpu_64_p50_ms=timing.get("gpu_64", {}).get("p50_ms"))
            print(f"{name}: WAPE={result['get_wape_pct']:.3f}% F1={result['persistent_hot_f1']:.4f} CPU64={row['cpu_64_p50_ms']:.3f}ms", flush=True)
        except Exception as exc:
            row.update(status="failed", error=str(exc))
            (folder / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
            print(f"{name} failed: {exc}", flush=True)
        finally:
            del predictor
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            rows.append(row)
            csv_rows(root / "summary.csv", rows)
    settings["status"] = "complete" if all(r["status"] == "complete" for r in rows) else "complete_with_errors"
    write_json(root / "settings.json", settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--manifest", type=Path, default=ROOT / "data/traces/twitter/raw/manifest.json")
    prep.add_argument("--output-dir", type=Path, required=True)
    prep.add_argument("--context", type=int, default=32)
    prep.add_argument("--horizon", type=int, default=3)
    prep.add_argument("--train-cases-per-trace", type=int, default=128)
    prep.add_argument("--validation-cases-per-trace", type=int, default=96)
    prep.add_argument("--seed", type=int, default=42)
    screen = sub.add_parser("run")
    screen.add_argument("--dataset-dir", type=Path, required=True)
    screen.add_argument("--output-dir", type=Path, required=True)
    screen.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    screen.add_argument("--models", nargs="+", choices=list(BASELINES) + list(CHECKPOINTS), default=list(BASELINES) + list(CHECKPOINTS))
    screen.add_argument("--batch-size", type=int, default=16)
    screen.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.action == "prepare":
        if args.context < 2 or args.horizon != 3 or args.train_cases_per_trace < 1 or args.validation_cases_per_trace < 1:
            parser.error("context >=2, horizon=3 and positive per-trace caps required")
        prepare(args)
    else:
        if args.batch_size < 1:
            parser.error("positive batch size required")
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            run(args)


if __name__ == "__main__":
    main()
