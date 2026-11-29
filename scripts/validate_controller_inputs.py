"""Check cross-arm invariants independently of the VM timing runner."""
import argparse
import csv
import json
from pathlib import Path

from run_paper_baselines import sha256


def check(root):
    arms = {name: root / path for name, path in {
        "legacy": "route-legacy-v2", "fixed": "route-fixed-v2",
        "coarse": "layout-seed3701/buckets-20", "fine": "layout-seed3701/buckets-80"}.items()}
    plans = {name: json.loads((path / "inputs/plan.json").read_text()) for name, path in arms.items()}
    for name, plan in plans.items():
        if plan["horizon"] != 3 or plan["ttl"] != 3:
            raise ValueError("current C++ replay requires horizon/TTL three")
        for file, field in (("workload.csv", "workload_sha256"), ("offered_counts.npz", "counts_sha256")):
            if sha256(arms[name] / "inputs" / file) != plan[field]: raise ValueError("changed workload")
    for first, second in (("legacy", "fixed"), ("coarse", "fine")):
        if plans[first]["workload_sha256"] != plans[second]["workload_sha256"]:
            raise ValueError("paired CRUD workloads differ")
    if plans["legacy"].get("route_aware_load", False) or not plans["fixed"].get("route_aware_load", False):
        raise ValueError("missing route-accounting ablation")
    for name in plans["legacy"]["models"]:
        paths = [arms[arm] / "forecasts" / name for arm in ("legacy", "fixed")]
        if sha256(paths[0] / "forecasts.csv") != sha256(paths[1] / "forecasts.csv"):
            raise ValueError("controller ablation changes model output or charges")
    for name in plans["coarse"]["models"]:
        metadata = [json.loads((arms[arm] / "forecasts" / name / "metadata.json").read_text()) for arm in ("coarse", "fine")]
        if metadata[0].get("checkpoint_sha256") != metadata[1].get("checkpoint_sha256"):
            raise ValueError("layout arms use different trained models")
    with (arms["coarse"] / "inputs/workload.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    a, b, nodes = plans["coarse"]["buckets"], plans["fine"]["buckets"], plans["coarse"]["nodes"]
    if plans["fine"]["nodes"] != nodes or any((int(row["key"]) % a) % nodes != (int(row["key"]) % b) % nodes for row in rows):
        raise ValueError("layout change moves a primary to another node")
    return dict(status="passed", common_layout_crud_rows=len(rows),
        layout_primary_homes_identical=True, route_forecasts_and_charges_identical=True,
        source_sha256=sha256(Path(__file__)),
        scope="Input equivalence and current fixed-horizon assumptions; not a performance or model generalization result.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    result = check(args.root)
    destination = args.root / "input_equivalence.json"
    if destination.exists(): raise ValueError("input equivalence record already exists")
    destination.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
