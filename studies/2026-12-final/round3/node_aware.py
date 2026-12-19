"""EXPLORATORY: node-aware replication rule vs the thesis rule, using the SAME predictions (exported by gen_gate.py).
thesis rule  : replicate the k buckets with the highest predicted demand (global ranking).
node-aware   : k times - take the node with the highest PREDICTED load, replicate its hottest predicted bucket
               to the node with the lowest predicted load, update the predicted loads.
Both rules place replicas using predicted loads only (deployable).  Scoring uses true reads and writes
(write-aware, the replica absorbs the bucket's writes), N = 16 and 32, k = N/2.  Output: results/NODE_AWARE.txt"""
import zlib, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent; OUT = HERE / 'results'; CLOUD = HERE.parent; G = 16
def node_map(N): return np.array([zlib.crc32(str(c).encode()) % N for c in range(G * G)])
def path_of(name, key):
    if name.startswith('rpgm'): return HERE / 'rpgm_scenarios' / f'scenario_{int(key):03d}.npz'
    if name.startswith('ais_july'): r, d = eval(key); return HERE / 'ais_july' / 'data' / f'r{r}_d{d:02d}.npz'
    if name.startswith('export_ais_jan'): r, d = eval(key); return CLOUD / 'ais' / 'data' / f'r{r}_d{d:02d}.npz'
    if name.startswith('export_v1'): return CLOUD / 'battlefield' / 'scenarios' / f'scenario_{int(key):03d}.npz'
    return CLOUD / 'battlefield' / 'scenarios_v4' / f'scenario_{int(key):03d}.npz'
def plans(pred, N, rule):
    """pred: [n, B] demand on a common scale; returns chosen buckets and targets [n, k]."""
    nm = node_map(N); k = max(1, N // 2); n = len(pred); oh = np.zeros((G * G, N)); oh[np.arange(G * G), nm] = 1
    load = pred @ oh; used = np.zeros_like(pred, dtype=bool); B = np.zeros((n, k), int); Tg = np.zeros((n, k), int); r = np.arange(n)
    order = np.argsort(-pred, axis=1)
    for j in range(k):
        if rule == 'thesis': b = order[:, j]
        else:
            busiest = load.argmax(1); cand = np.where((nm[None, :] == busiest[:, None]) & ~used, pred, -np.inf)
            b = cand.argmax(1); none = ~np.isfinite(cand.max(1)); b[none] = np.where(used[none], -np.inf, pred[none]).argmax(1)
        used[r, b] = True; hn = nm[b]; mv = pred[r, b] / 2
        load[r, hn] -= mv; m = load.copy(); m[r, hn] = np.inf; tg = m.argmin(1); load[r, tg] += mv; B[:, j] = b; Tg[:, j] = tg
    return B, Tg
def score_plan(Gt, Pt, B, Tg, N):
    nm = node_map(N); oh = np.zeros((G * G, N)); oh[np.arange(G * G), nm] = 1; NW = (Gt + Pt) @ oh; c = NW.copy(); r = np.arange(len(Gt))
    for j in range(B.shape[1]):
        b = B[:, j]; c[r, nm[b]] -= Gt[r, b] / 2; c[r, Tg[:, j]] += Gt[r, b] / 2 + Pt[r, b]
    return 1 - c.max(1).sum() / NW.max(1).sum(), (c.max(1) < NW.max(1) - 1e-9).mean()
rows = []
for f in sorted(OUT.glob('pred_*.npz')):
    z = np.load(f); name = f.stem[5:]; st = int(z['start'])
    for i, key in enumerate(z['keys']):
        Gt, Pt = (np.load(path_of(name, str(key)))[x].astype(np.float64)[st:] for x in ('gets', 'puts'))
        preds = {'oracle': Gt, 'ewma': z['ewma'][i].astype(np.float64)[st:],
                 'ridge_nb': np.expm1(z['ridge_nb'][i].astype(np.float64)[st:]), 'lstm': np.expm1(z['lstm'][i].astype(np.float64)[st:])}
        for N in (16, 32):
            for m, p in preds.items():
                for rule in ('thesis', 'node_aware'):
                    B, Tg = plans(np.maximum(p, 0), N, rule); s, frac = score_plan(Gt, Pt, B, Tg, N)
                    rows.append(dict(run=name, key=str(key), N=N, method=m, rule=rule, saving=100 * s, improved_windows=100 * frac))
d = pd.DataFrame(rows); d.to_csv(OUT / 'node_aware.csv', index=False)
t = d.pivot_table(index=['run', 'N', 'method'], columns='rule', values=['saving', 'improved_windows']).round(2)
lines = ['EXPLORATORY node-aware rule (evaluation sets; saving %, write-aware; improved_windows = % of windows whose busiest-node load fell)', t.to_string()]
for (run, N, m), g in d.groupby(['run', 'N', 'method']):
    p = g.pivot_table(index='key', columns='rule', values='saving'); dd = p.node_aware - p.thesis
    lines.append(f'{run} N={N} {m}: node-aware - thesis {dd.mean():+.2f} pt, better in {(dd > 0).sum()}/{len(dd)}')
(OUT / 'NODE_AWARE.txt').write_text('\n'.join(lines), encoding='utf-8'); print('\n'.join(lines[-12:]))
