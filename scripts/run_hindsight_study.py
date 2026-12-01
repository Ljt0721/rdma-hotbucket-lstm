"""Diagnostic replay on already-inspected synthetic/Twitter corpora, never a final test."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
POLICIES = ("no-action", "recent-window", "lstm", "hindsight-rw-candidate", "hindsight-all-buckets")


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream: return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows: raise ValueError("refusing empty summary")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def audit_hindsight(directory, trace, start, end, horizon, ttl):
    counts, threshold, buckets, nodes = {}, None, None, None
    for row in read_csv(trace):
        counts[int(row["window_id"]), int(row["bucket_id"])] = int(row["get_count"])
        threshold = int(row["severe_get_threshold"])
        buckets = int(row.get("bucket_count", 64))
        nodes = int(row.get("node_count", 5))
    checked, candidates = 0, 0
    for name in POLICIES[-2:]:
        grouped = defaultdict(list)
        for row in read_csv(directory / (name + "-candidates.csv")):
            grouped[int(row["window"])].append(row)
        live = {}
        rows = read_csv(directory / (name + ".csv"))
        if [int(r["window"]) for r in rows] != list(range(start, end)): raise ValueError("wrong decision interval")
        for row in rows:
            window = int(row["window"])
            live = {b: expires for b, expires in live.items() if expires >= window}
            available = sorted(set(range(buckets)) - live.keys())
            if name == "hindsight-rw-candidate":
                eligible = []
                if window >= 2 and available:
                    hot = min(available, key=lambda b: (-counts[window - 1, b], b))
                    prediction = max(0, 2 * counts[window - 1, hot] - counts[window - 2, hot])
                    if prediction >= threshold: eligible = [hot]
            else: eligible = available
            actual = grouped.pop(window, [])
            if [int(r["bucket"]) for r in actual] != eligible: raise ValueError("hindsight candidate set differs from past restriction or live state")
            base = None
            for candidate in actual:
                target, bucket = int(candidate["target"]), int(candidate["bucket"])
                if not 0 <= target < nodes or target == bucket % nodes: raise ValueError("invalid hindsight target")
                no_copy, copied, cost, net = [float(candidate[k]) for k in ("no_copy_ms", "copy_ms", "copy_cost_ms", "net_ms")]
                if not all(math.isfinite(v) for v in (no_copy, copied, cost, net)) or min(no_copy, copied, cost) < 0:
                    raise ValueError("invalid counterfactual value")
                if not math.isclose(no_copy - copied, net, rel_tol=1e-9, abs_tol=1e-6): raise ValueError("wrong counterfactual arithmetic")
                if base is not None and not math.isclose(base, no_copy, rel_tol=1e-9, abs_tol=1e-6): raise ValueError("candidates used different no-copy states")
                base = no_copy
            best = max(actual, key=lambda r: float(r["net_ms"])) if actual else None
            positive = best is not None and float(best["net_ms"]) > 0
            if bool(int(row["copy_applied"])) != positive: raise ValueError("hindsight applied a nonmaximal or nonpositive copy")
            if positive:
                if any(int(row[k]) != int(best[k]) for k in ("bucket", "target")): raise ValueError("wrong hindsight argmax")
                if not math.isclose(float(row["local_net_ms"]), float(best["net_ms"]), rel_tol=1e-9, abs_tol=1e-6): raise ValueError("recorded local gain differs")
                live[int(row["bucket"])] = window + ttl
            elif int(row["bucket"]) != -1 or int(row["target"]) != -1: raise ValueError("unexplained no-copy placement")
            if int(row["lookahead_windows"]) != min(horizon, end - window): raise ValueError("lookahead passed the evaluation boundary")
            candidates += len(actual); checked += 1
        if grouped: raise ValueError("extra candidate window")
    return dict(status="passed", controller_windows=checked, candidate_counterfactuals=candidates,
        scope="Independent eligibility, expiry, local argmax and arithmetic checks; not an independent proof of the simulator latency model.")


def specifications():
    synthetic = ROOT / "data/traces/prehot-confirmation-corrected/raw"
    public = ROOT / "data/traces/twitter/confirmation-long"
    jobs = []
    for row in read_csv(synthetic / "manifest.csv"):
        jobs.append(dict(corpus="synthetic", trace_id=row["trace_id"], trace=synthetic / row["path"],
            pattern=row["pattern"], capacity=int(row["node_capacity"]), start=int(int(row["windows"]) * .85), end=int(row["windows"]),
            predictions=ROOT / "data/predictions/prehot-utility-lstm-corrected-confirmation.csv",
            probability=0., mode="none", margin=0., inference=.0942,
            synthetic=dict(seed=row["seed"], pattern=row["pattern"], requests=row["requests_per_window"],
                read_ratio=row["read_ratio"], hotspot_share=row["hotspot_share"], duration=row["hotspot_duration"])))
    for row in json.loads((public / "manifest.json").read_text()):
        jobs.append(dict(corpus="twitter", trace_id=row["trace_id"], trace=public / (row["trace_id"] + ".csv"),
            pattern="twitter", capacity=int(row["node_capacity"]), start=0, end=int(row["window_count"]),
            predictions=ROOT / "data/predictions/twitter-utility-lstm-confirmation-long.csv",
            probability=.5, mode="guarded-residual", margin=100., inference=.09815))
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--corpus", choices=("all", "synthetic", "twitter"), default="all")
    parser.add_argument("--max-traces", type=int, default=0)
    parser.add_argument("--common-history", type=int, default=0)
    args = parser.parse_args()
    if args.workers < 1 or args.horizon < 1 or args.max_traces < 0 or args.common_history < 0: parser.error("invalid worker/horizon/limit")
    root = args.output_dir.resolve(); root.mkdir(parents=True, exist_ok=False)
    jobs = [j for j in specifications() if args.corpus == "all" or j["corpus"] == args.corpus]
    if args.max_traces: jobs = jobs[:args.max_traces]
    for job in jobs:
        job["start"] = max(job["start"], args.common_history)
        if job["start"] >= job["end"]: raise ValueError("history requirement exceeds available trace")
    executable = args.executable.resolve()
    settings = dict(status="running", horizon=args.horizon, ttl=3, workers=args.workers, common_history=args.common_history,
        binary_sha256=digest(executable), policy_names=POLICIES,
        cost=dict(bucket_mib=4., bandwidth_mib_per_ms=.012051368554152328, metadata_ms=2.33723710530255),
        scope="Post-hoc diagnostic on already inspected corpora. Greedy finite-horizon references, NOT theoretical bounds or final-test learning gains. Logical placement/cost model without the display allocator's physical-RAM constraint. Legacy synchronous write fanout, NOT remote-KV invalidation. Search CPU time excluded from diagnostic service-time reference and separately recorded.",
        sources={str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__).resolve(), ROOT / "scripts/hindsight_main.cpp",
            ROOT / "src/hindsight.cpp", ROOT / "src/cluster.cpp", ROOT / "src/counterfactual.cpp", ROOT / "src/policies.cpp"]},
        inputs=[{k: str(v) if isinstance(v, Path) else v for k, v in j.items()} |
            dict(trace_sha256=digest(j["trace"]), prediction_sha256=digest(j["predictions"])) for j in jobs], completed=[])
    def save(): (root / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    for relative in settings["sources"]:
        target = root / "source" / relative; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    save()
    rows = []
    def run(job):
        directory = root / "runs" / job["trace_id"]
        command = [str(executable), "--trace", str(job["trace"].relative_to(ROOT)), "--output-dir", str(directory.relative_to(ROOT)),
            "--node-capacity", str(job["capacity"]), "--start", str(job["start"]), "--end", str(job["end"]),
            "--horizon", str(args.horizon), "--ttl", "3", "--predictions", str(job["predictions"].relative_to(ROOT)),
            "--lstm-probability", str(job["probability"]), "--lstm-mode", job["mode"], "--lstm-margin", str(job["margin"]),
            "--lstm-inference-ms", str(job["inference"])]
        if "synthetic" in job:
            spec = job["synthetic"]
            for flag, field in (("--synthetic-seed", "seed"), ("--pattern", "pattern"), ("--requests", "requests"),
                ("--read-ratio", "read_ratio"), ("--hotspot-share", "hotspot_share"), ("--hotspot-duration", "duration")):
                command.extend([flag, str(spec[field])])
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=600)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "stdout.log").write_text(result.stdout); (directory / "stderr.log").write_text(result.stderr)
        (directory / "command.json").write_text(json.dumps(command, indent=2))
        if result.returncode: raise RuntimeError(result.stderr)
        summaries = read_csv(directory / "summary.csv")
        if [r["policy"] for r in summaries] != list(POLICIES): raise ValueError("missing policy comparison")
        for summary in summaries:
            log = read_csv(directory / (summary["policy"] + ".csv"))
            for field, log_field in (("total_completion_ms", "completion_ms"), ("copy_cost_ms", "copy_cost_ms"), ("inference_charge_ms", "inference_ms")):
                if not math.isclose(float(summary[field]), sum(float(r[log_field]) for r in log), rel_tol=1e-9, abs_tol=1e-5):
                    raise ValueError("window totals disagree with summary")
        audit = audit_hindsight(directory, job["trace"], job["start"], job["end"], args.horizon, 3)
        (directory / "audit.json").write_text(json.dumps(audit, indent=2))
        baseline = float(next(r for r in summaries if r["policy"] == "recent-window")["total_completion_ms"])
        return [dict(corpus=job["corpus"], trace_id=job["trace_id"], pattern=job["pattern"], **row,
            change_vs_recent_pct=100 * (baseline - float(row["total_completion_ms"])) / baseline,
            trace_sha256=digest(job["trace"]), result_sha256=digest(directory / (row["policy"] + ".csv"))) for row in summaries]
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run, job): job for job in jobs}
            for future in as_completed(futures):
                job = futures[future]
                rows.extend(future.result()); rows.sort(key=lambda r: (r["corpus"], r["trace_id"], POLICIES.index(r["policy"])))
                write_csv(root / "summary.csv", rows)
                settings["completed"].append(job["trace_id"]); save()
                print(f"[{len(settings['completed'])}/{len(jobs)}] {job['trace_id']} audited", flush=True)
        settings["status"] = "complete"
    except Exception as error:
        settings.update(status="failed", error=repr(error)); raise
    finally: save()


if __name__ == "__main__": main()
