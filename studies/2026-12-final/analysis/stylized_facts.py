"""Workload 'stylized facts' compared across all datasets used in the thesis (real and generated).
Read counts only.  For each dataset: concentration, persistence of the hot set, temporal autocorrelation,
spatial autocorrelation (Moran's I on the 16 x 16 layout; a control for hashed, non-spatial data).
Output: stylized_facts.csv and STYLIZED_FACTS.txt.  Purely descriptive; no model is trained."""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; G = 16; K = 8
NB = []
for c in range(G * G):
    x, y = divmod(c, G); NB.append([(x + dx) * G + y + dy for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx or dy) and 0 <= x + dx < G and 0 <= y + dy < G])
def datasets():
    for s in range(40, 50): yield 'battlefield v1 (generated)', 0.5, np.load(ROOT / f'battlefield/scenarios/scenario_{s:03d}.npz')['gets']
    for s in range(40, 50): yield 'battlefield v4 (generated)', 0.5, np.load(ROOT / f'battlefield/scenarios_v4/scenario_{s:03d}.npz')['gets']
    R = np.load(ROOT / 'alibaba/buckets_B256.npz')['R']
    for i in range(len(R)): yield 'Alibaba block storage (real)', 5, R[i]
    C = np.load(ROOT / 'analysis/wiki_buckets_B256.npz')['counts']
    for i in range(len(C)): yield 'Wikipedia page views (real)', 60, C[i]
    ais = ROOT / 'ais/data'
    if ais.exists():
        for f in sorted(ais.glob('r*_d1[7-9].npz')) + sorted(ais.glob('r*_d2[01].npz')): yield 'NOAA AIS vessels (real)', 1, np.load(f)['gets']
def topk(x): return np.argsort(x, axis=1)[:, ::-1][:, :K]
def overlap(T, lag):
    if lag >= len(T): return np.nan
    a, b = T[:-lag], T[lag:]; return np.mean([len(set(p) & set(q)) / K for p, q in zip(a, b)])
def moran(x):
    x = x - x.mean(); den = (x ** 2).sum()
    if den == 0: return np.nan
    num = sum(x[c] * x[NB[c]].sum() for c in range(G * G)); W = sum(len(n) for n in NB)
    return (G * G / W) * num / den
rows = []
for name, wmin, g in datasets():
    g = g.astype(np.float64); g = g[g.sum(1) > 0]; tot = g.sum(1, keepdims=True); sh = g / tot
    T = topk(g); srt = np.sort(sh, axis=1)[:, ::-1]
    lagw = lambda m: max(1, int(round(m / wmin))) if m >= wmin else None
    rec = dict(dataset=name, window_min=wmin, windows=len(g),
               top8_share=srt[:, :K].sum(1).mean(), top26_share=srt[:, :26].sum(1).mean(),
               overlap_1win=overlap(T, 1))
    for m in (10, 60, 360):
        l = lagw(m); rec[f'overlap_{m}min'] = overlap(T, l) if l else np.nan
    # temporal autocorrelation of each bucket's share at one window and at 60 min, averaged over buckets
    def ac(l):
        if l is None or l >= len(sh): return np.nan
        a, b = sh[:-l], sh[l:]; a = a - a.mean(0); b = b - b.mean(0); d = np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0)); ok = d > 0
        return float(((a * b).sum(0)[ok] / d[ok]).mean())
    rec['autocorr_1win'] = ac(1); rec['autocorr_60min'] = ac(lagw(60))
    idx = np.linspace(0, len(g) - 1, min(200, len(g))).astype(int); rec['moran_I'] = np.nanmean([moran(sh[i]) for i in idx])
    rows.append(rec)
d = pd.DataFrame(rows); out = d.groupby('dataset', sort=False).mean(numeric_only=True)
out.to_csv(Path(__file__).with_name('stylized_facts.csv'))
pd.set_option('display.width', 200)
txt = ('Workload stylized facts (read counts; mean over scenarios / layouts / region-days). top8_share = share of reads in the 8 hottest of 256 buckets;\n'
       'overlap_X = fraction of the hottest 8 that are still among the hottest 8 X later; autocorr = per-bucket share autocorrelation; moran_I = spatial autocorrelation on the 16x16 layout (~0 for hashed data).\n\n'
       + out.round(3).to_string())
Path(__file__).with_name('STYLIZED_FACTS.txt').write_text(txt, encoding='utf-8'); print(txt)
