"""Small in-memory training workloads: resident tensors and explicit timing."""
from __future__ import annotations

import csv
import os
from pathlib import Path
import shutil
import subprocess


def select_device(requested, kind, cuda_available):
    if requested != "auto":
        if requested == "cuda" and not cuda_available:
            raise ValueError("CUDA requested but unavailable")
        return requested
    # The measured tiny MLP is faster on CPU; recurrent fits can use fused CUDA.
    return "cuda" if cuda_available and kind in ("lstm", "gru") else "cpu"


def synchronize(device):
    import torch
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def epoch_order(count, seed, epoch):
    import torch
    generator = torch.Generator().manual_seed(seed + 1000003 * epoch)
    return torch.randperm(count, generator=generator)


def train_epoch(model, optimizer, x, y, order, batch_size, loss_name, runtime):
    import torch
    from torch import nn
    if runtime not in ("streamed", "resident") or batch_size <= 0:
        raise ValueError("invalid training runtime")
    device = next(model.parameters()).device
    if runtime == "resident" and (x.device != device or y.device != device):
        raise ValueError("resident tensors must already be on the model device")
    order = order.to(x.device)
    total = torch.zeros((), device=device)
    streamed_losses = []
    batches = 0
    model.train()
    for indices in order.split(batch_size):
        bx, by = x.index_select(0, indices), y.index_select(0, indices)
        if runtime == "streamed":
            bx, by = bx.to(device), by.to(device)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(bx)
        if loss_name == "ratio-mse":
            loss = nn.functional.mse_loss(prediction, by)
        elif loss_name == "log-asymmetric":
            loss = (nn.functional.smooth_l1_loss(prediction, by, reduction="none") *
                    torch.where(prediction > by, 2., 1.)).mean()
        else:
            raise ValueError("unknown loss")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if runtime == "streamed":
            streamed_losses.append(loss.item())
        else:
            total.add_(loss.detach())
        batches += 1
    if not batches:
        raise ValueError("empty training data")
    # Match the historical mean of batch means, including the smaller tail batch.
    return sum(streamed_losses) / batches if runtime == "streamed" else total.item() / batches


class GpuMonitor:
    """Optional whole-device samples; never attribute other apps' activity to training."""
    def __init__(self, path: Path, enabled=True):
        self.path, self.enabled = Path(path), enabled
        self.process = self.output = None
        self.error = None

    def __enter__(self):
        executable = shutil.which("nvidia-smi")
        if not self.enabled or not executable:
            self.error = "disabled" if not self.enabled else "nvidia-smi unavailable"
            return self
        self.output = self.path.open("w", encoding="utf-8", newline="")
        self.output.write("timestamp,utilization_pct,memory_used_mib,power_w,temperature_c\n")
        self.output.flush()
        try:
            self.process = subprocess.Popen([executable,
                "--query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits", "--loop-ms=500", "--id=0"],
                stdout=self.output, stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        except OSError as exc:
            self.error = str(exc)
        return self

    def __exit__(self, *exc):
        if self.process is not None:
            if self.process.poll() not in (None, 0):
                self.error = f"nvidia-smi exited with code {self.process.returncode}"
            if self.process.poll() is None:
                self.process.terminate()
            self.process.wait(timeout=10)
        if self.output is not None:
            self.output.close()

    def summary(self):
        rows = []
        if self.path.exists():
            with self.path.open(encoding="utf-8", newline="") as source:
                for row in csv.DictReader(source):
                    try:
                        rows.append({key: float(row[key]) for key in
                            ("utilization_pct", "memory_used_mib", "power_w", "temperature_c")})
                    except (KeyError, ValueError, TypeError):
                        continue
        return {"samples": len(rows), "interval_ms": 500, "error": self.error,
            "mean_utilization_pct": sum(r["utilization_pct"] for r in rows) / len(rows) if rows else None,
            "max_utilization_pct": max((r["utilization_pct"] for r in rows), default=None),
            "peak_whole_device_memory_mib": max((r["memory_used_mib"] for r in rows), default=None),
            "mean_power_w": sum(r["power_w"] for r in rows) / len(rows) if rows else None,
            "scope": "Whole GPU, including desktop and other apps; not training-only utilization or kernel time."}
