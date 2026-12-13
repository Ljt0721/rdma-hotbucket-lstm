"""Feasibility gate: with a budget of k replicas per window chosen ONLY from past windows,
how much of the same-window oracle saving does each simple predictor capture?
Saturated-node model: window time = busiest node's GET load."""
import sys, zlib, numpy as np, pandas as pd
from pathlib import Path
SRC = Path(sys.argv[1]); ROWS = int(sys.argv[2]); W = int(sys.argv[3])
HELD_OUT = {21,23,25,27,28,29,33,36,40,41,43,46,47,51,52}
def apply(cnt, bc, chosen, N):
    c = cnt.copy()
    for b in chosen:
        hn = b % N; move = bc[b] / 2; c[hn] -= move
        t = np.argmin(np.where(np.arange(N) == hn, np.inf, c)); c[t] += move
    return c.max()
rows = []
for f in sorted(SRC.glob('cluster0*')):
    cid = int(f.name[7:])
    if cid in HELD_OUT: continue
    df = pd.read_csv(f, header=None, nrows=ROWS, usecols=[1, 5], names=['key', 'op'], dtype=str)
    keys = df.loc[df.op.isin(['get', 'gets']), 'key'].to_numpy()
    if len(keys) < W * 8: continue
    h = np.fromiter((zlib.crc32(k.encode()) for k in keys), dtype=np.uint64, count=len(keys))
    for N in (8, 16, 32):
        B = 16 * N; k = N // 2; bucket = (h % B).astype(np.int64)
        T = len(keys) // W
        BC = np.stack([np.bincount(bucket[i*W:(i+1)*W], minlength=B).astype(float) for i in range(T)])
        NC = np.stack([np.bincount(np.arange(B) % N, weights=BC[i], minlength=N) for i in range(T)])
        ew = BC[0].copy(); acc = dict(none=0, oracle=0, last=0, rw=0, ewma=0)
        for t in range(2, T):
            ew = 0.5 * BC[t-1] + 0.5 * ew
            preds = dict(oracle=BC[t], last=BC[t-1], rw=np.maximum(0, 2*BC[t-1] - BC[t-2]), ewma=ew)
            acc['none'] += NC[t].max()
            for name, p in preds.items():
                acc[name] += apply(NC[t], BC[t], np.argsort(p)[::-1][:k], N)
        r = dict(cluster=cid, N=N, k=k)
        for name in ('oracle', 'last', 'rw', 'ewma'): r[name] = 1 - acc[name] / acc['none']
        rows.append(r)
out = pd.DataFrame(rows); out.to_csv(f'causal_gate_W{W}.csv', index=False)
print(out.groupby('N')[['oracle', 'last', 'rw', 'ewma']].agg(['mean', 'median']).round(3).to_string())
g = out.assign(ewma_minus_rw=out.ewma - out.rw)
print(g.groupby('N').ewma_minus_rw.describe().round(4).to_string())
