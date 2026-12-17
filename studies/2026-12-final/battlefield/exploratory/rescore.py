"""EXPLORATORY (post hoc) sensitivity of the scoring assumptions. CPU only, no retraining.
(a) read share moved to a replica: 30 / 50 / 70 %   - re-scores the decisions exported by the formal evaluation runs
(b) time granularity: 30 s, 1 min, 5 min windows     - non-learned methods only (oracle, copy-last, EWMA)
(c) bucket granularity: 256 vs 64 buckets            - non-learned methods only
All on evaluation scenarios 50-59 (already opened), N = 16, write-aware metric. Output: results/RESCORE_SUMMARY.txt"""
import zlib, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent; BF = HERE.parent; LOGS = BF.parent / 'logs'; OUT = HERE / 'results'; OUT.mkdir(exist_ok=True)
EVAL = range(50, 60)
def node_map(B, N): return np.array([zlib.crc32(str(c).encode()) % N for c in range(B)])
def score(Gt, Pt, chosen, N, share=0.5):
    B = Gt.shape[1]; nm = node_map(B, N); T = len(Gt); r = np.arange(T); oh = np.zeros((B, N)); oh[np.arange(B), nm] = 1
    NW = (Gt + Pt) @ oh; c3 = NW.copy()
    for j in range(chosen.shape[1]):
        b = chosen[:, j]; hn = nm[b]; mv = Gt[r, b] * share; wb = Pt[r, b]
        m3 = c3.copy(); m3[r, hn] = np.inf; tg = m3.argmin(1); c3[r, hn] -= mv; c3[r, tg] += mv + wb
    return 1 - c3.max(1).sum() / NW.max(1).sum()
def top(pred, k): return np.argsort(pred, axis=1, kind='quicksort')[:, ::-1][:, :k]
def ewma(g, H, a):
    sm = np.empty_like(g); acc = g[0].copy()
    for t in range(len(g)):
        if t: acc = a * g[t] + (1 - a) * acc
        sm[t] = acc
    e = np.zeros_like(g); e[H:] = sm[:-H]; return e
def load(data, s):
    z = np.load(BF / data / f'scenario_{s:03d}.npz'); return z['gets'].astype(np.float64), z['puts'].astype(np.float64)
lines = ['EXPLORATORY rescoring on evaluation scenarios 50-59, N = 16, write-aware saving % (mean over scenarios)']

# (a) read share
lines.append('\n(a) Share of a bucket\'s reads moved to its replica (exported decisions, no retraining)')
rows = []
for wl, data, dec, Hs in (('v1', 'scenarios', 'decisions_scenarios_H{H}_N16.npz', [10, 20]), ('v4', 'scenarios_v4', 'decisions_scenarios_v4_H{H}_N16.npz', [60, 120])):
    for H in Hs:
        dz = np.load(LOGS / dec.format(H=H)); st = int(dz['start'])
        for i, s in enumerate(dz['scenarios']):
            g, p = load(data, int(s)); g, p = g[st:], p[st:]
            for m in ('oracle', 'lstm', 'ridge_nb', 'ewma', 'last'):
                ch = dz[m][i].astype(np.int64)[:len(g)]
                for sh in (0.3, 0.5, 0.7): rows.append(dict(wl=wl, minutes=H / 2, method=m, share=sh, s=int(s), v=100 * score(g[:len(ch)], p[:len(ch)], ch, 16, sh)))
d = pd.DataFrame(rows)
for (wl, mi), g in d.groupby(['wl', 'minutes']):
    t = g.pivot_table(index='method', columns='share', values='v').reindex(['oracle', 'lstm', 'ridge_nb', 'ewma', 'last'])
    lines.append(f'\n  {wl} lead {mi:g} min\n' + t.round(2).to_string())
    for sh in (0.3, 0.5, 0.7):
        a = g[(g.method == 'lstm') & (g.share == sh)].set_index('s').v; b = g[(g.method == 'ewma') & (g.share == sh)].set_index('s').v; dd = a - b
        lines.append(f'    share {sh:.0%}: LSTM - EWMA {dd.mean():+.2f} pt, better in {(dd > 0).sum()}/10')

# (b) + (c) granularity, non-learned methods
def coarse_t(x, a): T = len(x) // a * a; return x[:T].reshape(-1, a, x.shape[1]).sum(1)
def coarse_b(x):  # 16x16 -> 8x8 buckets (2x2 merge)
    return x.reshape(len(x), 8, 2, 8, 2).sum((2, 4)).reshape(len(x), 64)
lines.append('\n(b) Time granularity and (c) bucket granularity, non-learned methods, same lead time in minutes')
for wl, data, minutes in (('v1', 'scenarios', 10), ('v4', 'scenarios_v4', 60)):
    for label, a, cb in (('30 s, 256 buckets', 1, False), ('1 min, 256 buckets', 2, False), ('5 min, 256 buckets', 10, False), ('30 s, 64 buckets', 1, True)):
        H = int(minutes * 2 / a); acc = {k: [] for k in ('oracle', 'last', 'ewma')}
        for s in EVAL:
            g, p = load(data, s); g, p = coarse_t(g, a), coarse_t(p, a)
            if cb: g, p = coarse_b(g), coarse_b(p)
            st = H + 8
            preds = dict(oracle=g, last=np.r_[np.zeros((H, g.shape[1])), g[:-H]],
                         ewma=max((ewma(g, H, al) for al in (0.1, 0.3, 0.7)), key=lambda e: score(g[st:], p[st:], top(e[st:], 8), 16)))
            for k, v in preds.items(): acc[k].append(100 * score(g[st:], p[st:], top(v[st:], 8), 16))
        m = {k: np.mean(v) for k, v in acc.items()}
        lines.append(f'  {wl} lead {minutes} min, {label:20s}: oracle {m["oracle"]:6.2f}  copy-last {m["last"]:6.2f}  EWMA {m["ewma"]:6.2f}  headroom (oracle - copy-last) {m["oracle"] - m["last"]:5.2f} pt')
lines.append('\nNote: EWMA alpha in (b)/(c) is the best of {0.1, 0.3, 0.7} on the same scenarios (optimistic for EWMA).')
(OUT / 'RESCORE_SUMMARY.txt').write_text('\n'.join(lines), encoding='utf-8'); print('\n'.join(lines))
