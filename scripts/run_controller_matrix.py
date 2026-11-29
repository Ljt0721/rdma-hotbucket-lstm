"""Interleave fixed controller/layout variants and retain every no-action control."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys

from run_paper_baselines import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--remote-root", default="/home/ljt/rdma-controller-opt-20261129")
    args = parser.parse_args()
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    route_models = ["recent-window", "write-aware-ewma", "survival-lstm"]
    layout_models = ["recent-window", "ewma", "write-aware-ewma", "survival-lstm", "survival-gru"]
    variants = {"route-legacy": (args.study_root / "route-legacy-v2", route_models),
        "route-fixed": (args.study_root / "route-fixed-v2", route_models),
        "layout-20": (args.study_root / "layout-seed3701/buckets-20", layout_models),
        "layout-80": (args.study_root / "layout-seed3701/buckets-80", layout_models)}
    settings = dict(status="running", repeat=args.repeat, orders=[], completed=[], source_sha256=sha256(Path(__file__)),
        scope="Predeclared randomized controller/layout development matrix, no heavy training during timing. Three repeats describe local variability, not a universal SOTA claim.")
    def save(): (root / "settings.json").write_text(json.dumps(settings, indent=2))
    save()
    try:
        for repeat in range(args.repeat):
            order = list(variants)
            random.Random(2026113900 + repeat).shuffle(order)
            settings["orders"].append(order); save()
            for name in order:
                parent, models = variants[name]
                destination = root / f"block-{repeat:02d}-{name}"
                command = [sys.executable, "-u", str(Path(__file__).with_name("run_shared_model_kv.py")),
                    "--inputs", str(parent / "inputs"), "--forecasts", str(parent / "forecasts"),
                    "--output-dir", str(destination), "--remote-root", args.remote_root,
                    "--models", *models, "--repeat", "1", "--repetition-offset", str(repeat),
                    "--cq-wait", "event", "--port-base", str(7940 + list(variants).index(name) * 10)]
                print(f"BLOCK {repeat} VARIANT {name}", flush=True)
                with (root / f"block-{repeat:02d}-{name}.log").open("w", encoding="utf-8") as log:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
                audit = [sys.executable, str(Path(__file__).with_name("analyze_shared_model_kv.py")), "--input-dir", str(destination)]
                with (root / f"block-{repeat:02d}-{name}-audit.log").open("w", encoding="utf-8") as log:
                    subprocess.run(audit, stdout=log, stderr=subprocess.STDOUT, check=True)
                settings["completed"].append(destination.name); save()
                print(f"FINISHED {destination.name}", flush=True)
        settings["status"] = "complete"
    except Exception as exc:
        settings.update(status="failed", error=repr(exc))
        raise
    finally: save()


if __name__ == "__main__": main()
