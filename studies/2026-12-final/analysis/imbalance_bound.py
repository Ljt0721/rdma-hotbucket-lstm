"""Upper bound on what ANY read-balancing (replication) policy can save.

Model (matches the cloud replay): GETs are issued in batches of 32; within a batch
duplicate keys are coalesced; each node serves its share serially and nodes run in
parallel, so batch time ~ max per-node GET count. Perfect balancing would give
ceil(total/N). Headroom = 1 - sum(ideal)/sum(actual). Writes are ignored (they only
reduce what replicas can absorb), so this is an optimistic bound.
Only development clusters are read; the 15 held-out clusters are never opened.
"""
import sys, zlib, math, numpy as np, pandas as pd
from pathlib import Path
SRC = Path(sys.argv[1]); ROWS = int(sys.argv[2]) if len(sys.argv) > 2 else 200_000
HELD_OUT = {21,23,25,27,28,29,33,36,40,41,43,46,47,51,52}
BATCH = 32
rows = []
for f in sorted(SRC.glob('cluster0*')):
    cid = int(f.name[7:])
    if cid in HELD_OUT: continue
    df = pd.read_csv(f, header=None, nrows=ROWS, usecols=[1, 5], names=['key', 'op'], dtype=str)
    keys = df.loc[df.op.isin(['get', 'gets']), 'key'].to_numpy()
    if len(keys) < BATCH * 50: continue
    h = np.fromiter((zlib.crc32(k.encode()) for k in keys), dtype=np.uint64, count=len(keys))
    n_batches = len(keys) // BATCH
    for N in (3, 8, 16, 32):
        for label, B in (('B80', 80), ('B16N', 16 * N)):
            bucket = (h % B).astype(np.int64); node = bucket % N
            actual = ideal = hot_split = 0
            for i in range(n_batches):
                sl = slice(i * BATCH, (i + 1) * BATCH)
                _, first = np.unique(keys[sl], return_index=True)   # coalesce duplicates
                nd = node[sl][first]; bk = bucket[sl][first]
                cnt = np.bincount(nd, minlength=N)
                actual += cnt.max(); tot = len(first); ideal += math.ceil(tot / N)
                # one replica of the single hottest bucket, reads split evenly with its home
                bc = np.bincount(bk); hb = bc.argmax(); hn = hb % N
                c2 = cnt.copy(); move = bc[hb] // 2
                c2[hn] -= move; tgt = np.argmin(np.where(np.arange(N) == hn, 10**9, c2)); c2[tgt] += move
                hot_split += c2.max()
            rows.append(dict(cluster=cid, N=N, buckets=label, gets=len(keys),
                             perfect_balance_headroom=1 - ideal / actual,
                             one_hot_replica_headroom=1 - hot_split / actual))
out = pd.DataFrame(rows)
out.to_csv(Path(sys.argv[3]) if len(sys.argv) > 3 else 'imbalance_bound.csv', index=False)
pd.set_option('display.width', 200)
print(out.groupby(['N', 'buckets'])[['perfect_balance_headroom', 'one_hot_replica_headroom']]
      .describe(percentiles=[.5, .9]).round(3).to_string())
print('clusters analysed:', out.cluster.nunique())
