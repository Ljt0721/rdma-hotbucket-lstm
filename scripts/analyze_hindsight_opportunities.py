"""Describe hindsight actions using past-only counts; do not label them learnable by assumption."""
import argparse
import json
from pathlib import Path

from run_hindsight_study import read_csv, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    root = parser.parse_args().input_dir.resolve()
    settings = json.loads((root / "settings.json").read_text())
    if settings["status"] != "complete": raise ValueError("unfinished study")
    rows = []
    for job in settings["inputs"]:
        source = read_csv(Path(job["trace"]))
        counts = {(int(r["window_id"]), int(r["bucket_id"])): (int(r["get_count"]), int(r["put_count"])) for r in source}
        threshold = int(source[0]["severe_get_threshold"])
        predictions = {(int(r["window_id"]), int(r["bucket_id"])) for r in read_csv(Path(job["predictions"]))
                       if r["trace_id"] == job["trace_id"]}
        for row in read_csv(root / "runs" / job["trace_id"] / "hindsight-all-buckets.csv"):
            if not int(row["copy_applied"]): continue
            w, bucket, lookahead = [int(row[k]) for k in ("window", "bucket", "lookahead_windows")]
            past = [counts[t, bucket] for t in range(max(0, w - 6), w)]
            future = [counts[t, bucket] for t in range(w, w + lookahead)]
            current = past[-1][0] if past else None
            rows.append(dict(corpus=job["corpus"], trace_id=job["trace_id"], window=w, bucket=bucket,
                closed_history_windows=len(past), current_gets=current, threshold=threshold,
                current_get_ratio=None if current is None else current / threshold,
                six_window_zero_reads=len(past) == 6 and sum(p[0] for p in past) == 0,
                past_six_reads=sum(p[0] for p in past), past_six_writes=sum(p[1] for p in past),
                future_reads=sum(p[0] for p in future), future_writes=sum(p[1] for p in future),
                frozen_prediction_present=(w, bucket) in predictions,
                local_counterfactual_net_ms=float(row["local_net_ms"])))
    output = root / "aggregate"; output.mkdir(exist_ok=True)
    write_csv(output / "hindsight-actions.csv", rows)
    result = []
    for corpus in sorted({r["corpus"] for r in rows}):
        selected = [r for r in rows if r["corpus"] == corpus]
        closed = [r for r in selected if r["closed_history_windows"] == 6]
        result.append(dict(corpus=corpus, all_hindsight_copies=len(selected), copies_with_six_windows=len(closed),
            six_window_zero_read_copies=sum(r["six_window_zero_reads"] for r in closed),
            copies_below_quarter_severe=sum(r["current_get_ratio"] < .25 for r in closed),
            copies_below_severe=sum(r["current_get_ratio"] < 1 for r in closed)))
    (output / "opportunity-audit.json").write_text(json.dumps(dict(status="complete", groups=result,
        scope="Descriptive action-context counts. Future fields belong only to hindsight diagnostics. Local overlapping lookahead gains must not be summed as realized global improvement. Low past reads do not prove learnable precursors exist."), indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
