"""Reconstruct bucket-window read prefixes from the released request order."""
from __future__ import annotations

from collections import Counter
from array import array
from pathlib import Path

import numpy as np

from ml.import_twitter_trace import READ_OPERATIONS, parse_twitter_request, stable_bucket
from ml.screen_forecasters import digest


def read_prefix_grid(path: Path, buckets: int, windows: int, seconds: int):
    if min(buckets, windows, seconds) <= 0:
        raise ValueError("invalid trace dimensions")
    records = array("q")
    rejected = Counter()
    first = previous = None
    accepted = out_of_order = 0
    final = 0
    with Path(path).open(encoding="utf-8", newline="") as source:
        for row_number, line in enumerate(source):
            request, reason = parse_twitter_request(line.rstrip("\r\n").split(","))
            if request is None:
                rejected[reason] += 1
                continue
            timestamp = int(request["timestamp"])
            if first is None:
                first = timestamp
            if timestamp < first:
                rejected["timestamp_before_trace_start"] += 1
                continue
            if previous is not None and timestamp < previous:
                out_of_order += 1
            previous = timestamp
            final = max(final, timestamp)
            window = (timestamp - first) // seconds
            if window >= windows:
                raise ValueError("request lies outside aggregate grid")
            bucket = stable_bucket(str(request["key"]), buckets)
            records.extend((timestamp, row_number, bucket * windows + window,
                            int(request["operation"] in READ_OPERATIONS)))
            accepted += 1
    if not accepted:
        raise ValueError("empty original trace")
    rows = np.frombuffer(records, dtype=np.int64).reshape(-1, 4)
    ordered = rows[np.lexsort((rows[:, 1], rows[:, 0]))]
    cells, reads = ordered[:, 2], ordered[:, 3] == 1
    ranks = np.arange(accepted)
    first_write = np.full(buckets * windows, accepted, dtype=np.int64)
    np.minimum.at(first_write, cells[~reads], ranks[~reads])
    prefix = np.bincount(cells[reads & (ranks < first_write[cells])], minlength=buckets * windows)
    gets = np.bincount(cells[reads], minlength=buckets * windows)
    puts = np.bincount(cells[~reads], minlength=buckets * windows)
    counts = np.stack((gets.reshape(buckets, windows), puts.reshape(buckets, windows)), axis=1)
    return counts, prefix.reshape(buckets, windows), {"accepted_rows": accepted, "rejected_rows": dict(rejected),
        "first_timestamp": first, "last_timestamp": final, "out_of_order_timestamp_pairs": out_of_order,
        "ordering": "Stable ascending (timestamp, original row number). Same-second file order is not proven distributed happens-before.",
        "assumptions": "Offered GETs, not known cache hits. Every observed non-read invalidates the whole bucket; operation success is unavailable."}


def _entry_grid(entry):
    path = Path(entry["source"])
    counts, prefixes, meta = read_prefix_grid(path, int(entry["bucket_count"]),
        int(entry["window_count"]), int(entry["window_seconds"]))
    meta["source_sha256"] = digest(path)
    return entry["trace_id"], (counts, prefixes, meta)


def read_prefix_grids(entries, workers):
    from concurrent.futures import ProcessPoolExecutor
    if not 1 <= workers <= 12:
        raise ValueError("preparation workers must be between 1 and 12")
    if workers == 1:
        return dict(_entry_grid(entry) for entry in entries)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        result = {}
        for trace, grid in pool.map(_entry_grid, entries):
            result[trace] = grid
            print(f"ordered original requests: {trace}, {grid[2]['accepted_rows']} rows", flush=True)
        return result


def verify_rehashed_counts(rehashed, original):
    if (rehashed.ndim != 3 or original.ndim != 3 or rehashed.shape[1:] != original.shape[1:]
            or rehashed.shape[0] % original.shape[0]):
        raise ValueError("new bucket count must be a multiple of the original")
    # CRC32(key) % new_count folded by old_count must preserve every window/op count.
    folded = rehashed.reshape(-1, original.shape[0], *original.shape[1:]).sum(axis=0)
    if not np.array_equal(folded, original):
        raise ValueError("original requests do not match aggregate counts after rehashing")
