"""User-approved paired power-plan diagnostic with unconditional restoration."""
import argparse
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import time

from run_paper_baselines import sha256

PERFORMANCE = "27fa6203-3987-4dcc-918d-748559d549ec"


def active_plan():
    result = subprocess.run(["powercfg", "/getactivescheme"], check=True, capture_output=True)
    values = re.findall(rb"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", result.stdout)
    if len(values) != 1: raise ValueError("cannot identify active Windows power plan")
    return values[0].decode("ascii").lower()


def set_plan(guid):
    subprocess.run(["powercfg", "/setactive", guid], check=True)
    if active_plan() != guid: raise RuntimeError("power plan change did not take effect")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--settle-seconds", type=float, default=10.)
    args = parser.parse_args()
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    original = active_plan()
    settings = dict(status="running", original_scheme=original, performance_scheme=PERFORMANCE,
        repeat=args.repeat, settle_seconds=args.settle_seconds, orders=[], completed=[], restored=False,
        source_sha256=sha256(Path(__file__)),
        scope="User-approved temporary Windows power-plan switch, same frozen development workload and executable. No GPU stress or other apps closed; OEM fan/TGP mode is not independently verified.")
    def save(): (root / "settings.json").write_text(json.dumps(settings, indent=2))
    save()
    try:
        if original == PERFORMANCE: raise ValueError("original plan already Performance; no paired contrast")
        for repeat in range(args.repeat):
            order = ["original", "performance"]
            random.Random(2026114000 + repeat).shuffle(order)
            settings["orders"].append(order); save()
            for condition in order:
                guid = original if condition == "original" else PERFORMANCE
                set_plan(guid)
                time.sleep(args.settle_seconds)
                destination = root / f"block-{repeat:02d}-{condition}"
                print(f"BLOCK {repeat} POWER {condition}", flush=True)
                command = [sys.executable, "-u", str(Path(__file__).with_name("run_shared_model_kv.py")),
                    "--inputs", str(args.parent / "inputs"), "--forecasts", str(args.parent / "forecasts"),
                    "--output-dir", str(destination), "--models", "recent-window", "survival-lstm",
                    "--remote-root", "/home/ljt/rdma-controller-opt-20261129", "--repeat", "1",
                    "--repetition-offset", str(repeat), "--cq-wait", "event", "--port-base", "7990"]
                with (root / f"block-{repeat:02d}-{condition}.log").open("w", encoding="utf-8") as log:
                    subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
                audit = [sys.executable, str(Path(__file__).with_name("analyze_shared_model_kv.py")), "--input-dir", str(destination)]
                with (root / f"block-{repeat:02d}-{condition}-audit.log").open("w", encoding="utf-8") as log:
                    subprocess.run(audit, check=True, stdout=log, stderr=subprocess.STDOUT)
                if active_plan() != guid: raise RuntimeError("power plan changed externally during timing")
                settings["completed"].append(destination.name); save()
        settings["status"] = "complete"
    except BaseException as exc:
        settings.update(status="failed", error=repr(exc))
        raise
    finally:
        try:
            set_plan(original)
            settings["restored"] = active_plan() == original
        except Exception as exc:
            settings.update(status="failed", restoration_error=repr(exc))
            raise
        finally: save()


if __name__ == "__main__": main()
