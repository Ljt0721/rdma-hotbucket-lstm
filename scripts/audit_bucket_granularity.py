"""Exploratory layout audit on unchanged original requests, not an RDMA benchmark."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from ml.ordered_trace_labels import read_prefix_grid
from ml.replica_survival import candidate_origins, usable_reads
from ml.screen_forecasters import csv_rows, digest, write_json


def audit_one(task):
    entry, buckets = task
    counts, prefix, metadata = read_prefix_grid(Path(entry["source"]), buckets,
        int(entry["window_count"]), int(entry["window_seconds"]))
    end = counts.shape[-1]
    candidates = candidate_origins(counts, 6, 3, int(.7 * end), int(.85 * end), 20)
    base = dict(trace=entry["trace_id"], buckets=buckets, cases=len(candidates),
        mean_offered_future_gets=0., mean_useful_gets_before_mutation=0.,
        total_offered_future_gets=0, total_useful_gets=0., zero_useful_cases=0,
        mutation_within_horizon_cases=0, oracle_payback_at_4_read_cost_cases=0,
        accepted_original_requests=metadata["accepted_rows"], source_sha256=digest(entry["source"]))
    if not len(candidates):
        return base
    future = np.stack([counts[b, :, t:t + 3] for b, t in candidates])
    prefixes = np.stack([prefix[b, t:t + 3] for b, t in candidates])
    useful = usable_reads(future, prefixes)
    return dict(trace=entry["trace_id"], buckets=buckets, cases=len(candidates),
        mean_offered_future_gets=float(future[:, 0].sum(axis=1).mean()),
        mean_useful_gets_before_mutation=float(useful.mean()),
        total_offered_future_gets=int(future[:, 0].sum()), total_useful_gets=float(useful.sum()),
        zero_useful_cases=int((useful == 0).sum()), mutation_within_horizon_cases=int((future[:, 1].sum(axis=1) > 0).sum()),
        oracle_payback_at_4_read_cost_cases=int((.5 * useful > 4).sum()),
        accepted_original_requests=metadata["accepted_rows"], source_sha256=digest(entry["source"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/traces/twitter/raw/manifest.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--buckets", type=int, nargs="+", default=[64, 256, 1024])
    args = parser.parse_args()
    if not 1 <= args.workers <= 12 or min(args.buckets) <= 0:
        raise ValueError("invalid audit dimensions")
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    entries = json.loads(args.manifest.read_text())
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(audit_one, [(entry, buckets) for entry in entries for buckets in args.buckets]):
            rows.append(row)
            print(json.dumps(row), flush=True)
    csv_rows(out / "by-trace.csv", rows)
    summaries = []
    for buckets in args.buckets:
        group = [r for r in rows if r["buckets"] == buckets and r["cases"]]
        count = sum(r["cases"] for r in group)
        offered = sum(r["total_offered_future_gets"] for r in group)
        useful = sum(r["total_useful_gets"] for r in group)
        summaries.append(dict(buckets=buckets, cases=count,
            mean_useful_gets=useful / max(1, count), useful_fraction=useful / max(1, offered),
            zero_useful_pct=100 * sum(r["zero_useful_cases"] for r in group) / max(1, count),
            mutation_within_horizon_pct=100 * sum(r["mutation_within_horizon_cases"] for r in group) / max(1, count),
            oracle_payback_at_4_read_cost_pct=100 * sum(r["oracle_payback_at_4_read_cost_cases"] for r in group) / max(1, count)))
    csv_rows(out / "summary.csv", summaries)
    write_json(out / "settings.json", dict(status="complete", source_sha256=digest(__file__),
        label_source_sha256=digest(ROOT / "ml/ordered_trace_labels.py"), manifest_sha256=digest(args.manifest),
        thresholds="Past GET >= 20 and no past-window PUT; six history and three future windows; validation interval [70%,85%).",
        scope="Same offered original requests rehashed, but candidate populations change with bucket count. No matched-model performance claim. Bucket-wide write invalidation, offered GETs and stable timestamp ordering assumptions retained. The payback fraction is an oracle read-equivalent proxy, not measured time, copy bytes, TTL or overload. No final test data used."))


if __name__ == "__main__": main()
