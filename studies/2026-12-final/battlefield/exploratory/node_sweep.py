"""EXPLORATORY: sensitivity of the replication benefit to the number of logical nodes N (k = N/2, 256 buckets).
Non-learned methods only (oracle reference, copy-last, EWMA alpha in {0.1,0.3,0.7,0.9} best per dataset), evaluation sets.
Usage: python node_sweep.py v1|v4|ais  -> results/node_sweep_<ds>.csv"""
import sys, zlib, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent; BF = HERE.parent; AIS = BF.parent / 'ais'
NS = [2, 4, 8, 16, 32, 64, 128]; B = 256
def score(Gt, Pt, pred, N, start):
    nm = np.array([zlib.crc32(str(c).encode()) % N for c in range(B)]); k = max(1, N // 2); ts = np.arange(start, len(Gt)); n = len(ts)
    oh = np.zeros((B, N)); oh[np.arange(B), nm] = 1; NW = (Gt[ts] + Pt[ts]) @ oh; c3 = NW.copy(); r = np.arange(n)
    ch = np.argsort(pred[ts], axis=1)[:, ::-1][:, :k]
    for j in range(k):
        b = ch[:, j]; hn = nm[b]; mv = Gt[ts, b] / 2; wb = Pt[ts, b]
        m3 = c3.copy(); m3[r, hn] = np.inf; tg = m3.argmin(1); c3[r, hn] -= mv; c3[r, tg] += mv + wb
    base = NW.max(1).sum(); return 1 - c3.max(1).sum() / base, (NW.max(1) / NW.mean(1)).mean()
def lag(x, H): e = np.zeros_like(x); e[H:] = x[:-H]; return e
def ewma(g, H, a):
    sm = np.empty_like(g); acc = g[0].copy()
    for t in range(len(g)):
        if t: acc = a * g[t] + (1 - a) * acc
        sm[t] = acc
    return lag(sm, H)
ds = sys.argv[1]
if ds == 'v1': files = [BF / f'scenarios/scenario_{s:03d}.npz' for s in range(50, 60)]; H, start = 20, 27
elif ds == 'v4': files = [BF / f'scenarios_v4/scenario_{s:03d}.npz' for s in range(50, 60)]; H, start = 120, 239
else:
    keep = [1, 2, 3, 4, 6, 7]; files = [AIS / f'data/r{r}_d{d:02d}.npz' for r in keep for d in range(17, 22)]; H, start = 5, 179
a0, a1 = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, len(files)); files = files[a0:a1]; tag = f'_{a0}' if len(sys.argv) > 3 else ''
rows = []
for f in files:
    z = np.load(f); g, p = z['gets'].astype(float), z['puts'].astype(float)
    preds = {'oracle': g, 'last': lag(g, H), **{f'ewma{a}': ewma(g, H, a) for a in (0.1, 0.3, 0.7, 0.9)}}
    for N in NS:
        for m, pr in preds.items():
            s, imb = score(g, p, pr, N, start); rows.append(dict(dataset=ds, file=f.name, N=N, method=m, saving=s, imbalance=imb))
    print(f.name, flush=True)
pd.DataFrame(rows).to_csv(HERE / f'results/node_sweep_{ds}{tag}.csv', index=False)
