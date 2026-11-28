"""Matched-update CPU/CUDA runtime benchmark; not a model-quality experiment."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import random
import sys
import shutil
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from ml.replica_survival import make_network
from ml.screen_forecasters import csv_rows, digest, write_json
from ml.training_runtime import GpuMonitor, epoch_order, synchronize, train_epoch


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, out / "benchmark-source.py")
    shutil.copyfile(ROOT / "ml/training_runtime.py", out / "runtime-source.py")
    shutil.copyfile(ROOT / "ml/replica_survival.py", out / "model-source.py")
    meta = json.loads((args.dataset / "metadata.json").read_text())
    if digest(args.dataset / "cases.npz") != meta["data_sha256"]:
        raise ValueError("dataset hash mismatch")
    data = np.load(args.dataset / "cases.npz", allow_pickle=False)
    x = torch.from_numpy(data["train_x"])
    y = torch.from_numpy((data["train_usable"] / data["train_scale"]).astype(np.float32))
    orders = [epoch_order(len(x), 42, epoch) for epoch in range(args.epochs)]
    configurations = [("cpu-1", "cpu", "resident", 1, False),
                      ("cpu-4", "cpu", "resident", 4, False)]
    if torch.cuda.is_available():
        configurations += [("cuda-streamed", "cuda", "streamed", 1, False),
                           ("cuda-resident", "cuda", "resident", 1, False),
                           ("cuda-fused", "cuda", "resident", 1, True)]
    rows, checks, profiler_rows = [], [], []
    reference = {}
    elapsed_start = time.perf_counter()
    monitor = GpuMonitor(out / "gpu-samples.csv", torch.cuda.is_available())
    with monitor:
        for kind in ("lstm", "gru", "mlp"):
            torch.manual_seed(42)
            initial = copy.deepcopy(make_network(kind, meta["context"]).state_dict())
            for repeat in range(args.repeat):
                configs = configurations.copy()
                random.Random(42100 + repeat).shuffle(configs)
                for name, device, runtime, threads, fused in configs:
                    torch.set_num_threads(threads)
                    stage = time.perf_counter()
                    tx, ty = (x.to(device), y.to(device)) if runtime == "resident" else (x, y)
                    model = make_network(kind, meta["context"]).to(device)
                    model.load_state_dict(initial)
                    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.0001, fused=fused)
                    # One unmeasured epoch initializes kernels and optimizer allocations.
                    train_epoch(model, optimizer, tx, ty, orders[0], 256, "ratio-mse", runtime)
                    synchronize(device)
                    warmup_ms = (time.perf_counter() - stage) * 1000
                    model.load_state_dict(initial)
                    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.0001, fused=fused)
                    if device == "cuda": torch.cuda.reset_peak_memory_stats()
                    synchronize(device)
                    began = time.perf_counter()
                    losses = [train_epoch(model, optimizer, tx, ty, order, 256, "ratio-mse", runtime)
                              for order in orders]
                    synchronize(device)
                    wall_ms = (time.perf_counter() - began) * 1000
                    model.eval()
                    with torch.inference_mode():
                        prediction = model(x[:512].to(device)).cpu().numpy()
                    key = (kind, repeat)
                    if name == "cuda-streamed": reference[key] = prediction
                    row = dict(kind=kind, repeat=repeat, runtime=name, epochs=args.epochs,
                        examples=len(x) * args.epochs, optimizer_steps=len(orders) * ((len(x) + 255) // 256),
                        wall_ms=wall_ms, samples_per_second=len(x) * args.epochs / (wall_ms / 1000),
                        warmup_and_staging_ms=warmup_ms, final_training_loss=losses[-1],
                        begin_elapsed_s=began - elapsed_start,
                        torch_peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0)
                    rows.append(row)
                    np.save(out / f"{kind}-{repeat}-{name}.npy", prediction)
                    print(json.dumps(row), flush=True)
        for row in rows:
            if row["runtime"] not in ("cuda-resident", "cuda-fused"): continue
            key = row["kind"], row["repeat"]
            values = np.load(out / f"{key[0]}-{key[1]}-{row['runtime']}.npy")
            equal = np.allclose(values, reference[key], rtol=1e-4, atol=1e-5)
            checks.append(dict(kind=key[0], repeat=key[1], runtime=row["runtime"],
                close=bool(equal), max_absolute_prediction_difference=float(np.max(np.abs(values - reference[key])))))
            if row["runtime"] == "cuda-resident" and not equal:
                raise ValueError("resident runtime changed matched-update predictions")
        if args.profile and torch.cuda.is_available():
            torch.set_num_threads(1)
            for runtime in ("streamed", "resident"):
                model = make_network("lstm", meta["context"]).cuda()
                optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
                tx, ty = (x.cuda(), y.cuda()) if runtime == "resident" else (x, y)
                train_epoch(model, optimizer, tx, ty, orders[0], 256, "ratio-mse", runtime)
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA]) as prof:
                    train_epoch(model, optimizer, tx, ty, orders[0], 256, "ratio-mse", runtime)
                    torch.cuda.synchronize()
                # Kineto's Windows file writer cannot open our Unicode workspace path.
                with tempfile.TemporaryDirectory(prefix="hotbucket-profiler-") as temp:
                    destination = Path(temp) / "profile.json"
                    prof.export_chrome_trace(str(destination))
                    if not destination.is_file():
                        raise RuntimeError("profiler failed to create trace")
                    shutil.move(str(destination), out / f"profile-{runtime}.json")
                for event in prof.key_averages():
                    profiler_rows.append(dict(runtime=runtime, operation=event.key, calls=event.count,
                        self_cpu_us=event.self_cpu_time_total,
                        self_device_us=getattr(event, "self_device_time_total", 0)))
    csv_rows(out / "timings.csv", rows)
    if profiler_rows: csv_rows(out / "profiler-operations.csv", profiler_rows)
    write_json(out / "checks.json", checks)
    write_json(out / "settings.json", dict(status="complete", dataset_sha256=meta["data_sha256"],
        source_sha256=digest(out / "benchmark-source.py"), runtime_sha256=digest(out / "runtime-source.py"),
        torch=torch.__version__, cuda=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        epochs=args.epochs, repeat=args.repeat, batch_size=256, gpu=monitor.summary(),
        scope="Same initial weights, CPU permutations, optimizer update count and loss. Fixed epochs, no early stopping. CPU/GPU rounding may differ. Warmup excluded, measured loop CUDA-synchronized. Streamed reference retains per-batch copies/item but not historical DataLoader collation overhead. Not an end-to-end KV benchmark."))


if __name__ == "__main__": main()
