"""Development-only forecast of reads a snapshot can serve before invalidation.

Bucket-window counts do not reveal intra-window order. Labels conservatively put
mutations before reads in each future window; they are not measured RDMA utility.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import random
import shutil
import time
import zlib

import numpy as np

from ml.screen_forecasters import ROOT, csv_rows, digest, write_json

FEATURES = ["relative_get", "relative_put", "write_present", "read_ratio", "quiet_age"]
COST_READ_EQUIVALENTS = (1, 4, 16, 64, 256)


def usable_reads(future):
    """future is [cases, GET/PUT, horizon]; first mutation invalidates the snapshot."""
    if future.ndim != 3 or future.shape[1] != 2 or not np.isfinite(future).all() or (future < 0).any():
        raise ValueError("invalid future count grid")
    survives = np.cumprod(future[:, 1, :] == 0, axis=1)
    return (future[:, 0, :] * survives).sum(axis=1)


def features(history):
    if history.ndim != 3 or history.shape[1] != 2 or not np.isfinite(history).all() or (history < 0).any():
        raise ValueError("invalid observed history")
    gets, puts = history[:, 0], history[:, 1]
    scale = np.maximum(1, np.maximum(gets[:, -1], gets.mean(axis=1)))
    age = np.zeros_like(gets)
    for i in range(history.shape[2]):
        age[:, i] = np.where(puts[:, i] > 0, 0, (age[:, i - 1] if i else 0) + 1)
    x = np.stack([np.log1p(gets / scale[:, None]), np.log1p(puts / scale[:, None]),
                  puts > 0, gets / np.maximum(1, gets + puts), age / history.shape[2]], axis=-1)
    return x.astype(np.float32), scale


def candidate_origins(data, context, horizon, begin, end, threshold):
    origins = np.arange(max(context, begin), end - horizon + 1)
    if not len(origins): return np.empty((0, 2), dtype=np.int64)
    # All selection fields are observed before the forecast origin.
    eligible = (data[:, 0, origins - 1] >= threshold) & (data[:, 1, origins - 1] == 0)
    buckets, offsets = np.nonzero(eligible)
    return np.column_stack((buckets, origins[offsets]))


def synthetic_count_series(seed, count, windows=96):
    """Separate Markov demand/write regimes; not a claim to be production measurements."""
    rng = np.random.default_rng(seed)
    result = np.zeros((count, 2, windows), dtype=np.float32)
    for series in range(count):
        hot, writing = True, False
        rate = float(rng.choice([4, 16, 32, 64, 128, 256]))
        persist = float(rng.choice([.6, .8, .95, .99]))
        write_enter = float(rng.choice([0., .03, .1, .3]))
        for t in range(windows):
            hot = rng.random() < (persist if hot else .2)
            writing = rng.random() < (.65 if writing else write_enter)
            result[series, 0, t] = rng.poisson(rate if hot else .05 * rate)
            result[series, 1, t] = rng.poisson(2) + 1 if writing else 0
    return result


def prepare(args):
    import pandas as pd
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, out / "preparation-source.py")
    parts = {s: {k: [] for k in ("history", "future", "trace", "bucket", "origin")}
             for s in ("train", "validation")}
    sources = {}
    for entry in json.loads(args.manifest.read_text()):
        trace = entry["trace_id"]
        path = args.manifest.parent / (trace + ".csv")
        b, t = int(entry["bucket_count"]), int(entry["window_count"])
        frame = pd.read_csv(path, usecols=["window_id", "bucket_id", "get_count", "put_count"])
        frame = frame.sort_values(["bucket_id", "window_id"])
        if len(frame) != b * t or frame.duplicated(["window_id", "bucket_id"]).any():
            raise ValueError("incomplete or duplicate grid")
        if not np.array_equal(frame["window_id"].to_numpy().reshape(b, t), np.tile(np.arange(t), (b, 1))):
            raise ValueError("noncontiguous windows")
        if not np.array_equal(frame["bucket_id"].to_numpy().reshape(b, t), np.repeat(np.arange(b)[:, None], t, axis=1)):
            raise ValueError("noncontiguous bucket identities")
        data = frame[["get_count", "put_count"]].to_numpy(dtype=np.float32).reshape(b, t, 2).transpose(0, 2, 1)
        if not np.isfinite(data).all() or (data < 0).any(): raise ValueError("invalid source counts")
        train_end, validation_end = int(.70 * t), int(.85 * t)
        active = data[:, 0, :train_end]
        active = active[active > 0]
        threshold = max(1., float(np.quantile(active, .95))) if len(active) else 1.
        used = {}
        for split, start, stop, cap in (("train", 0, train_end, args.train_cap),
                                       ("validation", train_end, validation_end, args.validation_cap)):
            candidates = candidate_origins(data, args.context, args.horizon, start, stop, threshold)
            rng = np.random.default_rng(args.seed + zlib.crc32((trace + split).encode()))
            if len(candidates) > cap:
                candidates = candidates[np.sort(rng.choice(len(candidates), cap, replace=False))]
            for bucket, origin in candidates:
                p = parts[split]
                p["history"].append(data[bucket, :, origin - args.context:origin])
                p["future"].append(data[bucket, :, origin:origin + args.horizon])
                p["trace"].append(trace); p["bucket"].append(bucket); p["origin"].append(origin)
            used[split] = len(candidates)
        sources[trace] = dict(sha256=digest(path), threshold=threshold, train_end=train_end,
                              validation_end=validation_end, **used)
        print(f"{trace}: {used}", flush=True)
    for split, count, seed_offset in (("train", args.synthetic_train_series, 0),
                                       ("validation", args.synthetic_validation_series, 100000)):
        if not count: continue
        synthetic = synthetic_count_series(args.synthetic_seed + seed_offset, count)
        candidates = candidate_origins(synthetic, args.context, args.horizon, 0, synthetic.shape[2], 20)
        for bucket, origin in candidates:
            p = parts[split]
            p["history"].append(synthetic[bucket, :, origin - args.context:origin])
            p["future"].append(synthetic[bucket, :, origin:origin + args.horizon])
            p["trace"].append(f"synthetic-{split}-{bucket:04d}")
            p["bucket"].append(bucket); p["origin"].append(origin)
        print(f"synthetic {split}: {len(candidates)} candidates from {count} independent series", flush=True)
    arrays = {f"{s}_{k}": np.asarray(v) for s, p in parts.items() for k, v in p.items()}
    if any(len(arrays[s + "history"]) == 0 for s in ("train_", "validation_")):
        raise ValueError("empty split")
    for split in ("train", "validation"):
        h, f = arrays[split + "_history"], arrays[split + "_future"]
        arrays[split + "_x"], arrays[split + "_scale"] = features(h)
        arrays[split + "_usable"] = usable_reads(f)
    np.savez_compressed(out / "cases.npz", **arrays)
    write_json(out / "metadata.json", {"context": args.context, "horizon": args.horizon,
        "features": FEATURES, "seed": args.seed, "sources": sources, "data_sha256": digest(out / "cases.npz"),
        "synthetic": {"train_series": args.synthetic_train_series, "validation_series": args.synthetic_validation_series,
            "seed": args.synthetic_seed, "generator": "separate two-state Markov GET/PUT regimes; trace IDs explicitly tagged synthetic"},
        "label": "Future GETs strictly before the first future window with any PUT; mutations assumed first.",
        "scope": "Already inspected Twitter-derived development corpus. Last 15% not used here, not claimed historically unseen. Counts are not physical overload or exact mutation order."})


def baseline_predictions(history, horizon, alpha=.3):
    if not 0 < alpha <= 1: raise ValueError("invalid EWMA alpha")
    gets, writes = history[:, 0], history[:, 1] > 0
    last = gets[:, -1]
    recent = np.maximum(0, 2 * last - gets[:, -2])
    ewma = gets[:, 0].copy()
    for i in range(1, gets.shape[1]): ewma = alpha * gets[:, i] + (1 - alpha) * ewma
    hazard = (writes.sum(axis=1) + .5) / (writes.shape[1] + 1.)
    alive = sum((1 - hazard) ** step for step in range(1, horizon + 1))
    return {"never-copy": np.zeros_like(last), "last-value": horizon * last,
        "recent-window": horizon * recent, "ewma": horizon * ewma,
        "write-aware-recent": alive * recent, "write-aware-ewma": alive * ewma}


def score(truth, prediction):
    if prediction.shape != truth.shape or not np.isfinite(prediction).all() or (prediction < 0).any():
        raise ValueError("invalid prediction")
    return {"cases": len(truth), "nonzero_usable": int((truth > 0).sum()),
        "usable_reads_wape_pct": float(100 * np.abs(prediction - truth).sum() / max(1, truth.sum())),
        "mean_absolute_error": float(np.abs(prediction - truth).mean()),
        "overpredicted_reads": float(np.maximum(0, prediction - truth).sum())}


def decision_scores(truth, prediction):
    rows = []
    for cost in COST_READ_EQUIVALENTS:
        actual = .5 * truth - cost
        selected = .5 * prediction > cost
        gain = np.where(selected, actual, 0)
        rows.append({"copy_cost_read_equivalents": cost, "copies": int(selected.sum()),
            "beneficial_candidates": int((actual > 0).sum()),
            "harmful_copies": int((selected & (actual < 0)).sum()),
            "net_saved_read_equivalents": float(gain.sum()),
            "oracle_regret_read_equivalents": float((np.maximum(0, actual) - gain).sum())})
    return rows


def make_network(kind, context, hidden=32):
    import torch
    from torch import nn
    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.kind = kind
            if kind == "mlp":
                self.body = nn.Sequential(nn.Flatten(), nn.Linear(context * len(FEATURES), hidden), nn.ReLU())
            else:
                self.body = (nn.LSTM if kind == "lstm" else nn.GRU)(len(FEATURES), hidden, batch_first=True)
            self.head = nn.Sequential(nn.Linear(hidden, 1), nn.Softplus())
        def forward(self, x):
            h = self.body(x) if self.kind == "mlp" else self.body(x)[0][:, -1]
            return self.head(h).squeeze(-1)
    return Network()


def train(args):
    import joblib
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    from lightgbm import LGBMRegressor
    torch.set_num_threads(1)
    random.seed(42); np.random.seed(42)
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, out / "training-source.py")
    meta = json.loads((args.dataset / "metadata.json").read_text())
    if digest(args.dataset / "cases.npz") != meta["data_sha256"]: raise ValueError("dataset changed")
    data = np.load(args.dataset / "cases.npz", allow_pickle=False)
    x, v = data["train_x"], data["validation_x"]
    target = data["train_usable"] / data["train_scale"]
    valid_target = data["validation_usable"] / data["validation_scale"]
    if args.loss == "log-asymmetric":
        target, valid_target = np.log1p(target), np.log1p(valid_target)
    truth = data["validation_usable"]
    synthetic_mask = np.char.startswith(data["validation_trace"], "synthetic-")
    forecasts = baseline_predictions(data["validation_history"], meta["horizon"])
    histories, parameters, times = {}, {}, {}
    for kind in ("lstm", "gru", "mlp"):
        for seed in args.seeds:
            torch.manual_seed(seed)
            if args.device == "cuda": torch.cuda.manual_seed_all(seed)
            model = make_network(kind, meta["context"]).to(args.device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.0001)
            generator = torch.Generator().manual_seed(seed)
            loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(target.astype(np.float32))),
                                batch_size=256, shuffle=True, generator=generator)
            val_x = torch.from_numpy(v).to(args.device)
            val_y = torch.from_numpy(valid_target.astype(np.float32)).to(args.device)
            best, state, history, stale = float("inf"), None, [], 0
            name = f"{kind}-seed{seed}"
            started = time.perf_counter()
            for epoch in range(args.epochs):
                model.train()
                losses = []
                for batch_x, batch_y in loader:
                    batch_x, batch_y = batch_x.to(args.device), batch_y.to(args.device)
                    optimizer.zero_grad(set_to_none=True)
                    pred = model(batch_x)
                    if args.loss == "ratio-mse":
                        loss = nn.functional.mse_loss(pred, batch_y)
                    else:
                        loss = (nn.functional.smooth_l1_loss(pred, batch_y, reduction="none") *
                                torch.where(pred > batch_y, 2., 1.)).mean()
                    loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    optimizer.step(); losses.append(loss.item())
                model.eval()
                with torch.inference_mode():
                    error = model(val_x) - val_y
                    errors = error.square() if args.loss == "ratio-mse" else error.abs()
                    if synthetic_mask.any() and (~synthetic_mask).any():
                        mask = torch.as_tensor(synthetic_mask, device=args.device)
                        validation = float(.5 * (errors[mask].mean() + errors[~mask].mean()).item())
                    else: validation = float(errors.mean().item())
                history.append(dict(epoch=epoch + 1, training_loss=float(np.mean(losses)), validation_score=validation))
                if validation < best - 1e-5:
                    best, stale, state = validation, 0, copy.deepcopy(model.state_dict())
                else: stale += 1
                if epoch % 10 == 0: print(f"{name} epoch={epoch+1} train={np.mean(losses):.5f} val={validation:.5f}", flush=True)
                if stale >= 12: break
            model.load_state_dict(state); model.eval()
            with torch.inference_mode():
                output = model(val_x)
                prediction = (output if args.loss == "ratio-mse" else torch.expm1(output)).cpu().numpy() * data["validation_scale"]
            forecasts[name] = prediction
            histories[name] = history
            parameters[name] = sum(p.numel() for p in model.parameters())
            times[name] = (time.perf_counter() - started) * 1000
            torch.save({"state": {k: t.cpu() for k, t in state.items()}, "kind": kind,
                "context": meta["context"], "horizon": meta["horizon"], "features": FEATURES,
                "loss": args.loss, "dataset_sha256": meta["data_sha256"]}, out / (name + ".pt"))
    estimator = LGBMRegressor(n_estimators=150, num_leaves=15, max_depth=5, learning_rate=.04,
                              min_child_samples=30, reg_lambda=1., random_state=42, n_jobs=1, verbosity=-1)
    started = time.perf_counter()
    estimator.fit(x.reshape(len(x), -1), target)
    raw = np.maximum(0, estimator.predict(v.reshape(len(v), -1)))
    forecasts["lightgbm"] = (raw if args.loss == "ratio-mse" else np.expm1(raw)) * data["validation_scale"]
    times["lightgbm"] = (time.perf_counter() - started) * 1000
    joblib.dump(estimator, out / "lightgbm.joblib")
    metrics, decisions, by_trace, by_domain = [], [], [], []
    for name, pred in forecasts.items():
        metrics.append({"model": name, **score(truth, pred), "parameters": parameters.get(name, 0), "fit_ms": times.get(name, 0)})
        for result in decision_scores(truth, pred): decisions.append({"model": name, **result})
        for trace in np.unique(data["validation_trace"]):
            mask = data["validation_trace"] == trace
            by_trace.append({"model": name, "trace": trace, **score(truth[mask], pred[mask])})
        for domain, mask in (("public-development", ~synthetic_mask), ("synthetic-development", synthetic_mask)):
            if mask.any(): by_domain.append({"model": name, "domain": domain, **score(truth[mask], pred[mask])})
    csv_rows(out / "metrics.csv", metrics)
    csv_rows(out / "decision_proxy.csv", decisions)
    csv_rows(out / "by_trace.csv", by_trace)
    csv_rows(out / "by_domain.csv", by_domain)
    np.savez_compressed(out / "predictions.npz", truth=truth, **forecasts)
    write_json(out / "training_history.json", histories)
    write_json(out / "settings.json", {"status": "complete", "device": args.device, "seeds": args.seeds,
        "epochs_max": args.epochs, "patience": 12, "dataset_sha256": meta["data_sha256"],
        "source_sha256": digest(out / "training-source.py"), "end_of_run_source_sha256": digest(__file__), "loss": args.loss,
        "selection": "minimum validation ratio-MSE" if args.loss == "ratio-mse" else "minimum validation log-MAE",
        "domain_balance": "Validation selection averages real and synthetic domain losses equally when both exist; per-domain metrics retained.",
        "scope": "Development comparison. Decision scores use read-equivalent cost proxies, not measured time or full routing.",
        "mutation_order": "Conservative window-start writes. Exact production operation order not available in counts.",
        "torch": torch.__version__, "cuda": torch.cuda.get_device_name() if args.device == "cuda" else None})
    print(json.dumps(metrics, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--manifest", type=Path, default=ROOT / "data/traces/twitter/raw/manifest.json")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--context", type=int, default=6)
    p.add_argument("--horizon", type=int, default=3)
    p.add_argument("--train-cap", type=int, default=2048)
    p.add_argument("--validation-cap", type=int, default=1024)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--synthetic-train-series", type=int, default=0)
    p.add_argument("--synthetic-validation-series", type=int, default=0)
    p.add_argument("--synthetic-seed", type=int, default=2026120100)
    t = sub.add_parser("train")
    t.add_argument("--dataset", type=Path, required=True)
    t.add_argument("--output-dir", type=Path, required=True)
    t.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    t.add_argument("--epochs", type=int, default=80)
    t.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    t.add_argument("--loss", choices=("log-asymmetric", "ratio-mse"), default="log-asymmetric")
    args = parser.parse_args()
    (prepare if args.action == "prepare" else train)(args)


if __name__ == "__main__": main()
