"""Interleave plain/coalesced backends; every arm retains a no-action control."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys

from run_paper_baselines import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--models", nargs="+")
    args = parser.parse_args()
    if args.repeat < 1: parser.error("repeat must be positive")
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    settings = dict(status="running", repeat=args.repeat, completed=[], orders=[],
        source_sha256=sha256(Path(__file__)),
        scope="Predeclared two-backend factorial; model order randomized inside each block. No training during timing. Existing synthetic development trace, not independent production validation.")
    def save(): (root / "settings.json").write_text(json.dumps(settings, indent=2))
    shutil_source = root / "runner-source.py"
    import shutil
    shutil.copyfile(__file__, shutil_source)
    save()
    try:
        for repeat in range(args.repeat):
            order = ["plain", "coalesced"]
            random.Random(2026114200 + repeat).shuffle(order)
            settings["orders"].append(order); save()
            for variant in order:
                parent = args.inputs_root / variant
                destination = root / f"block-{repeat:02d}-{variant}"
                command = [sys.executable, "-u", str(Path(__file__).with_name("run_shared_model_kv.py")),
                    "--inputs", str(parent / "inputs"), "--forecasts", str(parent / "forecasts"),
                    "--output-dir", str(destination), "--remote-root", "/home/ljt/rdma-coalescing-20261129",
                    "--repeat", "1", "--repetition-offset", str(repeat), "--cq-wait", "event", "--port-base", "8010"]
                if args.models: command.extend(["--models", *args.models])
                print(f"START {destination.name}", flush=True)
                with (root / (destination.name + ".log")).open("w") as log:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
                with (root / (destination.name + "-audit.log")).open("w") as log:
                    subprocess.run([sys.executable, str(Path(__file__).with_name("analyze_shared_model_kv.py")),
                        "--input-dir", str(destination)], stdout=log, stderr=subprocess.STDOUT, check=True)
                settings["completed"].append(destination.name); save()
                print(f"FINISHED {destination.name}", flush=True)
        settings["status"] = "complete"
    except Exception as error:
        settings.update(status="failed", error=repr(error)); raise
    finally: save()


if __name__ == "__main__": main()
