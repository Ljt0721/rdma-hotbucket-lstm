"""Paired CPU-only bucket snapshot benchmark; excludes RDMA/network work."""
import argparse
import json
from pathlib import Path
import random
import shlex

from run_paper_baselines import remote, sha256, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote-root", default="/home/ljt/rdma-controller-opt-20261129")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=False)
    binaries = {"scan": args.remote_root + "/build/hotbucket_snapshot_baseline",
                "indexed": args.remote_root + "/build/hotbucket_snapshot_benchmark"}
    settings = dict(status="running", entities=100000, snapshots=1000, repeat=5,
        binary_sha256={name: remote("rdma-client", "sha256sum " + shlex.quote(path)).stdout.strip() for name, path in binaries.items()},
        source_sha256=sha256(Path(__file__)), scope="CPU in-memory component only, not 100k remote CRUD or measured RDMA replication time. Same values, queried buckets and snapshot byte checks.")
    rows = []
    try:
        for buckets in (64, 1024):
            for name, path in binaries.items():
                remote("rdma-client", shlex.join([path, "100000", str(buckets), "1000"]), timeout=120)
            for repeat in range(5):
                names = list(binaries)
                random.Random(2026112900 + repeat).shuffle(names)
                pair = []
                for name in names:
                    result = remote("rdma-client", shlex.join([binaries[name], "100000", str(buckets), "1000"]), timeout=120)
                    (root / f"buckets-{buckets}-repeat-{repeat}-{name}.log").write_text(result.stdout)
                    values = dict(line.split("=", 1) for line in result.stdout.splitlines())
                    row = dict(version=name, repetition=repeat, **{k: float(v) if k.endswith("_ms") else int(v) for k, v in values.items()})
                    rows.append(row); pair.append(row)
                    print(json.dumps(row), flush=True)
                for field in ("entities", "buckets", "snapshots", "records", "key_sum"):
                    if pair[0][field] != pair[1][field]: raise ValueError("snapshot workloads differ")
                write_csv(root / "measurements.csv", rows)
        settings["status"] = "complete"
    except Exception as exc:
        settings.update(status="failed", error=repr(exc))
        raise
    finally:
        (root / "settings.json").write_text(json.dumps(settings, indent=2))


if __name__ == "__main__": main()
