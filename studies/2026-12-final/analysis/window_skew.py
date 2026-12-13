"""Window-level node skew: in a saturated server model, a window's completion time is
set by the busiest node, so headroom = 1 - mean/max of per-node GET load per window.
Also: share of that excess caused by the single hottest bucket (what one replica can fix)."""
import sys, zlib, numpy as np, pandas as pd
from pathlib import Path
SRC = Path(sys.argv[1]); ROWS = int(sys.argv[2]); W = int(sys.argv[3])
HELD_OUT = {21,23,25,27,28,29,33,36,40,41,43,46,47,51,52}
rows = []
for f in sorted(SRC.glob('cluster0*')):
    cid = int(f.name[7:])
    if cid in HELD_OUT: continue
    df = pd.read_csv(f, header=None, nrows=ROWS, usecols=[1, 5], names=['key', 'op'], dtype=str)
    keys = df.loc[df.op.isin(['get', 'gets']), 'key'].to_numpy()
    h = np.fromiter((zlib.crc32(k.encode()) for k in keys), dtype=np.uint64, count=len(keys))
    if len(keys) < W * 5: continue
    for N in (3, 8, 16, 32):
        B = 16 * N; bucket = (h % B).astype(np.int64); node = bucket % N
        act = ideal = fix1 = fixk = 0
        for i in range(len(keys) // W):
            sl = slice(i * W, (i + 1) * W)
            bc = np.bincount(bucket[sl], minlength=B).astype(float)
            cnt = np.bincount(node[sl], weights=None, minlength=N).astype(float)
            act += cnt.max(); ideal += cnt.mean()
            # greedy: replicate hottest buckets (home keeps half) up to k=1 and k=N/2 replicas
            for k, acc in ((1, 'f1'), (max(1, N // 2), 'fk')):
                c = cnt.copy()
                for b in np.argsort(bc)[::-1][:k]:
                    hn = b % N; move = bc[b] / 2; c[hn] -= move
                    t = np.argmin(np.where(np.arange(N) == hn, np.inf, c)); c[t] += move
                if acc == 'f1': fix1 += c.max()
                else: fixk += c.max()
        rows.append(dict(cluster=cid, N=N, perfect=1 - ideal / act, one_replica=1 - fix1 / act, k_replicas=1 - fixk / act))
out = pd.DataFrame(rows); out.to_csv(f'window_skew_W{W}.csv', index=False)
print(out.groupby('N')[['perfect', 'one_replica', 'k_replicas']].describe(percentiles=[.5, .9]).round(3).to_string())
