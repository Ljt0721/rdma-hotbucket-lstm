"""Rebind immutable forecasts to an explicit route-accounting ablation."""
import argparse
import json
from pathlib import Path
import shutil

from run_paper_baselines import sha256


def derive(parent, output, route_aware):
    output.mkdir(parents=True, exist_ok=False)
    source = parent / "inputs/plan.json"
    plan = json.loads(source.read_text())
    original_sha = sha256(source)
    for name in ("inputs", "forecasts"):
        shutil.copytree(parent / name, output / name)
    plan.update(route_aware_load=bool(route_aware), parent_plan_sha256=original_sha,
        scope="Post-hoc route-accounting development ablation. Identical requests, forecasts and export costs. Not a fresh test; no online inference claim.")
    destination = output / "inputs/plan.json"
    destination.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    for name in plan["models"]:
        folder = output / "forecasts" / name
        metadata = json.loads((folder / "metadata.json").read_text())
        if metadata["plan_sha256"] != original_sha or metadata["forecasts_sha256"] != sha256(folder / "forecasts.csv"):
            raise ValueError("parent forecasts changed")
        metadata.update(parent_plan_sha256=original_sha, plan_sha256=sha256(destination),
            ablation="Only route-aware load projection changed; forecast bytes/costs unchanged.")
        (folder / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (output / "derivation.json").write_text(json.dumps(dict(parent=str(parent), parent_plan_sha256=original_sha,
        source_sha256=sha256(Path(__file__)), route_aware_load=bool(route_aware)), indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--route-aware-load", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    derive(args.parent, args.output_dir.resolve(), bool(args.route_aware_load))


if __name__ == "__main__": main()
