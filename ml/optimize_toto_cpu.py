"""Test output-preserving CPU graph conversion for a fixed-context Toto model."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import time
import traceback
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from ml.screen_forecasters import Predictor, batched, digest, latency, metrics, write_json


def forward_only_scaled_grad(value, forward_scale, backward_scale):
    if torch.is_grad_enabled():
        raise RuntimeError("forward-only unit scaling must never be used for training")
    return forward_scale * value


@contextmanager
def exportable_unit_scaling():
    from dd_unit_scaling.scale import _ScaledGrad
    from unit_scaling.scale import _ScaledGrad as OriginalScaledGrad

    if torch.is_grad_enabled():
        raise RuntimeError("unit-scaling export requires inference mode")
    # The dependency's forward is exactly forward_scale * value. Only its
    # custom backward prevents serialization; leave installed sources intact.
    with patch.object(_ScaledGrad, "apply", forward_only_scaled_grad), \
            patch.object(OriginalScaledGrad, "apply", forward_only_scaled_grad):
        yield


class MedianWrapper(torch.nn.Module):
    def __init__(self, model, horizon):
        super().__init__()
        self.model = model
        self.horizon = horizon

    def forward(self, value):
        return self.model.forecast({"target": value,
            "target_mask": torch.ones_like(value, dtype=torch.bool),
            "series_ids": torch.zeros(value.shape[:2], dtype=torch.long, device=value.device)},
            horizon=self.horizon, decode_block_size=None, has_missing_values=False)[4]


class GraphPredictor:
    device = "cpu"

    def __init__(self, graphs):
        self.graphs = graphs

    def predict(self, x):
        if len(x) == 0:
            raise ValueError("graph expects a nonempty microbatch")
        size = 1 if len(x) == 1 else 16
        if len(x) > size:
            raise ValueError("graph expects microbatches of at most sixteen")
        value = torch.as_tensor(x, dtype=torch.float32)
        if len(value) < size:
            value = torch.cat([value, value[-1:].expand(size - len(value), -1, -1)])
        return self.graphs[size](value).detach().numpy()[:len(x)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    source = args.dataset_dir / "cases.npz"
    data = dict(np.load(source, allow_pickle=False))
    metadata = json.loads((args.dataset_dir / "metadata.json").read_text())
    if digest(source) != metadata["cases_sha256"]:
        raise ValueError("dataset changed")
    result = {"status": "running", "dataset_sha256": digest(source),
              "context": metadata["context"], "horizon": metadata["horizon"],
              "source_sha256": digest(__file__), "torch": torch.__version__,
              "runtime": "Fresh CPU-loaded model; one thread; force_eager for eager and graph comparisons",
              "scope": "Deployment-graph experiment only; no changed weights or KV throughput claim."}
    write_json(root / "result.json", result)
    try:
        torch.set_num_threads(1)
        with threadpool_limits(limits=1), torch.inference_mode(), torch.compiler.set_stance("force_eager"):
            eager = Predictor("toto-4m", data["train_x"], data["train_y"], metadata["horizon"], "cpu", root, 42)
            reference = batched(eager, data["validation_x"], 16)
            result["eager_cpu_64"] = latency(eager, data["validation_x"][:64], 16)
            graphs = {}
            started = time.perf_counter()
            with exportable_unit_scaling():
                lowered = batched(eager, data["validation_x"], 16)
                np.testing.assert_allclose(lowered, reference, rtol=0, atol=0)
                result["unit_scaling_lowering"] = "Forward-only multiply; bitwise equal on all validation forecasts before tracing; dependency restored on exit."
                for batch in (1, 16):
                    wrapper = MedianWrapper(eager.model, metadata["horizon"]).eval()
                    example = torch.as_tensor(data["train_x"][:batch], dtype=torch.float32)
                    traced = torch.jit.trace(wrapper, example, strict=False)
                    graph = torch.jit.freeze(traced.eval())
                    path = root / f"toto4m-batch{batch}.pt"
                    with path.open("wb") as stream:
                        torch.jit.save(graph, stream)
                    with path.open("rb") as stream:
                        graphs[batch] = torch.jit.load(stream, map_location="cpu").eval()
                    result.setdefault("graph_sha256", {})[str(batch)] = digest(path)
            result["conversion_seconds"] = time.perf_counter() - started
            predictor = GraphPredictor(graphs)
            predicted = batched(predictor, data["validation_x"], 16)
            error = np.abs(predicted - reference)
            tolerance = .001 * (1 + np.abs(reference))
            if not (error <= tolerance).all():
                raise ValueError("graph outputs differ from eager model beyond fixed tolerance")
            for probe in (np.zeros_like(data["train_x"][:16]), np.ones_like(data["train_x"][:16]),
                          data["train_x"][-16:], data["train_x"][:5], data["train_x"][:1]):
                np.testing.assert_allclose(predictor.predict(probe), eager.predict(probe), rtol=.001, atol=.001)
            result.update(status="passed", max_absolute_forecast_difference=float(error.max()),
                output_tolerance={"rtol": .001, "atol": .001},
                validation_cases=len(predicted),
                serialized_reload_verified=True,
                graph_cpu_1=latency(predictor, data["validation_x"][:1], 16),
                graph_cpu_64=latency(predictor, data["validation_x"][:64], 16),
                accuracy=metrics(data["validation_y"], predicted, data["validation_threshold"], data["validation_trace"]),
                checkpoint=eager.info)
            result["paired_cpu_speedup"] = result["eager_cpu_64"]["p50_ms"] / result["graph_cpu_64"]["p50_ms"]
            np.savez_compressed(root / "predictions.npz", predictions=predicted)
    except Exception as exc:
        result.update(status="failed", error=str(exc))
        (root / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        write_json(root / "result.json", result)
    print(json.dumps(result, indent=2), flush=True)
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
