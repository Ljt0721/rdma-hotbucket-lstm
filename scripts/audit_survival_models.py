"""Recompute saved forecast metrics and check serialized neural checkpoints."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from ml.replica_survival import make_network, usable_reads
from ml.screen_forecasters import digest, write_json
from run_remote_kv import read_csv


def main():
    import torch
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    args = parser.parse_args()
    root = args.models
    settings = json.loads((root / "settings.json").read_text())
    if settings["status"] != "complete" or digest(args.dataset / "cases.npz") != settings["dataset_sha256"]:
        raise ValueError("incomplete or changed dataset")
    data = np.load(args.dataset / "cases.npz", allow_pickle=False)
    saved = np.load(root / "predictions.npz", allow_pickle=False)
    truth = usable_reads(data["validation_future"], data.get("validation_prefix_gets"))
    np.testing.assert_array_equal(truth, data["validation_usable"])
    np.testing.assert_array_equal(truth, saved["truth"])
    metrics = read_csv(root / "metrics.csv")
    if {r["model"] for r in metrics} != set(saved.files) - {"truth"}: raise ValueError("model grid differs")
    checked = []
    for row in metrics:
        name, pred = row["model"], saved[row["model"]]
        if not np.isfinite(pred).all() or (pred < 0).any() or pred.shape != truth.shape: raise ValueError("invalid saved prediction")
        computed = {"usable_reads_wape_pct": 100 * np.abs(pred - truth).sum() / max(1, truth.sum()),
            "mean_absolute_error": np.abs(pred - truth).mean(), "overpredicted_reads": np.maximum(0, pred - truth).sum()}
        for field, value in computed.items():
            np.testing.assert_allclose(float(row[field]), value, rtol=1e-6, atol=1e-5)
        path = root / (name + ".pt")
        if path.exists():
            bundle = torch.load(path, map_location="cpu", weights_only=True)
            if bundle["dataset_sha256"] != settings["dataset_sha256"]: raise ValueError("checkpoint trained on different data")
            model = make_network(bundle["kind"], bundle["context"]).eval()
            model.load_state_dict(bundle["state"])
            with torch.inference_mode():
                value = model(torch.from_numpy(data["validation_x"]))
                if bundle.get("loss", "log-asymmetric") == "log-asymmetric": value = torch.expm1(value)
                restored = value.numpy() * data["validation_scale"]
            np.testing.assert_allclose(restored, pred, rtol=1e-3, atol=.002)
        checked.append(name)
    source = root / "training-source.py"
    provenance = {"snapshot_available": source.exists(), "recorded_source_sha256": settings["source_sha256"]}
    if source.exists():
        provenance["startup_snapshot_sha256"] = digest(source)
        provenance["recorded_hash_matches_startup"] = digest(source) == settings["source_sha256"]
        if not provenance["recorded_hash_matches_startup"]:
            provenance["warning"] = "Training saved the script hash at end of run; script changed during training. Startup snapshot retained. Later runs now hash the saved startup snapshot. Historical settings not overwritten."
    if "runtime_source_sha256" in settings:
        runtime = root / "runtime-source.py"
        if not runtime.exists() or digest(runtime) != settings["runtime_source_sha256"]:
            raise ValueError("training runtime source snapshot mismatch")
        provenance["runtime_snapshot_hash_matches"] = True
    result = dict(status="passed_numeric_checks_with_provenance_warning" if provenance.get("warning") else "passed_numeric_checks",
        cases=len(truth), models_checked=checked, provenance=provenance,
        scope="Saved metric recomputation and checkpoint prediction checks, not a fresh generalization experiment.")
    write_json(root / "artifact_audit.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
