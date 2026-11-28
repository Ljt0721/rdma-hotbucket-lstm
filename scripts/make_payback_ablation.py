"""Rebind identical frozen predictions to a common payoff-only forecast gate."""
import argparse
import json
from pathlib import Path
import shutil

from run_paper_baselines import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    plan_file = args.parent / "inputs/plan.json"
    plan = json.loads(plan_file.read_text())
    if "forecast_min_gets" in plan: raise ValueError("parent already changes the historical forecast gate")
    for name in ("inputs", "forecasts"):
        shutil.copytree(args.parent / name, out / name)
    parent_hash = sha256(plan_file)
    plan.update(forecast_min_gets=0,
        scope="Post-hoc controller ablation on an already consumed synthetic transfer trace. Same forecasts and input bytes, not an untouched test.",
        gate_justification="Keep observed severity, copy cost, writes, TTL and placement fixed; remove only the second future-severity gate.",
        parent_plan_sha256=parent_hash)
    destination = out / "inputs/plan.json"
    destination.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    for name in plan["models"]:
        folder = out / "forecasts" / name
        metadata = json.loads((folder / "metadata.json").read_text())
        if metadata["plan_sha256"] != parent_hash or metadata["forecasts_sha256"] != sha256(folder / "forecasts.csv"):
            raise ValueError("parent frozen predictions failed integrity check")
        metadata.update(parent_plan_sha256=parent_hash, plan_sha256=sha256(destination),
            ablation="Exact original forecast bytes and timing charges retained; common controller gate changed only.")
        (folder / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (out / "derivation.json").write_text(json.dumps(dict(parent=str(args.parent), parent_plan_sha256=parent_hash,
        source_sha256=sha256(Path(__file__)), scope=plan["scope"]), indent=2), encoding="utf-8")
    print(plan["scope"])


if __name__ == "__main__": main()
