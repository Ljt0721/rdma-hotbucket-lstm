"""EXPLORATORY robustness checks for the main results (no retraining). Outputs results/ROBUSTNESS.txt + CSVs.
A. Statistics on the registered comparisons: paired sign-flip permutation test on the mean difference
   (exact for n<=16, 200k random flips otherwise), exact two-sided sign test, bootstrap 95% CI, Holm correction per dataset.
B. Hash layout: exported N=16 decisions re-scored under 5 different bucket-to-node hash salts.
C. Write cost carried by a replica: 0, 0.5, 1 (registered), 2 times the bucket's writes.
D. Replication budget k = 2, 4, 8 (registered) of the exported top-8 decisions.
E. Greedy placement vs the perfect-balance bound (no method can beat it)."""
import zlib, itertools, numpy as np, pandas as pd
from pathlib import Path
from math import comb
HERE = Path(__file__).resolve().parent; BF = HERE.parent; LOGS = BF.parent / 'logs'; AIS = BF.parent / 'ais'; OUT = HERE / 'results'
rng = np.random.default_rng(0); L = []
def say(s=''): print(s, flush=True); L.append(s)
# ---------------- A
def perm_p(d):
    d = np.asarray(d); n = len(d); obs = abs(d.mean())
    if n <= 16: S = np.array(list(itertools.product([-1, 1], repeat=n)))
    else: S = rng.choice([-1, 1], size=(200000, n))
    return float((np.abs((S * d).mean(1)) >= obs - 1e-15).mean())
def sign_p(d):
    d = np.asarray(d); d = d[d != 0]; n = len(d); w = int((d > 0).sum()); m = min(w, n - w)
    return min(1.0, 2 * sum(comb(n, i) for i in range(m + 1)) / 2 ** n)
def boot(d):
    d = np.asarray(d); b = rng.choice(d, size=(20000, len(d))).mean(1); return np.percentile(b, [2.5, 97.5])
def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (m - r) * ps[i])); adj[i] = run
    return adj
tests = []
d = pd.read_csv(LOGS / 'bf_gate2_scenarios_20261212-170857.csv'); d = d[(d.split == 'EVALUATION') & (d.N == 16)]
for lead in (1, 5, 10, 20):
    x = d[d.lead == lead]
    for b in ('ewma_rw', 'ridge_nb_rw'): tests.append(('battlefield v1', lead / 2, b.replace('_rw', ''), (x.lstm_rw - x[b]).values * 100))
for var, tag in (('v4 base', ''), ('v4 low', '_low'), ('v4 high', '_high')):
    for H in (1, 5, 10, 20, 60, 120):
        x = pd.read_csv(LOGS / f'bf_gate4_scenarios_v4{tag}_H{H}.csv'); x = x[(x.split == 'EVALUATION') & (x.N == 16)]
        for b in ('ewma_rw', 'ridge_nb_rw'): tests.append((f'battlefield {var}', H / 2, b.replace('_rw', ''), (x.lstm_rw - x[b]).values * 100))
for H in (5, 10, 30, 60):
    x = pd.read_csv(AIS / f'results/ais_H{H}.csv'); x = x[(x.split == 'evaluation') & (x.N == 16)].pivot_table(index=['region', 'day'], columns='method', values='saving_rw')
    for b in ('ewma', 'ridge_nb'): tests.append(('NOAA AIS', H, b, (x.lstm - x[b]).values * 100))
rows = []
for ds, lead, b, dd in tests:
    lo, hi = boot(dd); rows.append(dict(dataset=ds, lead_min=lead, vs=b, n=len(dd), mean_pt=dd.mean(), ci_lo=lo, ci_hi=hi, wins=int((dd > 0).sum()), p_perm=perm_p(dd), p_sign=sign_p(dd)))
R = pd.DataFrame(rows); R['p_holm'] = np.nan
for ds, g in R.groupby('dataset'): R.loc[g.index, 'p_holm'] = holm(g.p_perm.values)
R.to_csv(OUT / 'robust_A_stats.csv', index=False)
say('A. LSTM minus baseline, N=16, write-aware, evaluation sets. p_perm = paired sign-flip permutation test; p_holm = Holm-adjusted within dataset.')
say(R.round({'lead_min': 1, 'mean_pt': 3, 'ci_lo': 3, 'ci_hi': 3, 'p_perm': 4, 'p_sign': 4, 'p_holm': 4}).to_string(index=False))
# ---------------- B-E on exported decisions
def nm_salt(N, salt): return np.array([zlib.crc32((str(c) if salt == 0 else f'{salt}:{c}').encode()) % N for c in range(256)])
def score(G, P, ch, N, nm, wcost=1.0, share=0.5):
    T = len(G); r = np.arange(T); oh = np.zeros((256, N)); oh[np.arange(256), nm] = 1; NW = (G + P) @ oh; c = NW.copy()
    for j in range(ch.shape[1]):
        b = ch[:, j]; hn = nm[b]; mv = G[r, b] * share; wb = P[r, b] * wcost
        m = c.copy(); m[r, hn] = np.inf; tg = m.argmin(1); c[r, hn] -= mv; c[r, tg] += mv + wb
    return 1 - c.max(1).sum() / NW.max(1).sum(), 1 - ((G + P).sum(1) / N).sum() / NW.max(1).sum()
sets = [('battlefield v1', 'scenarios', 'decisions_scenarios_H{H}_N16.npz', 20), ('battlefield v4 base', 'scenarios_v4', 'decisions_scenarios_v4_H{H}_N16.npz', 120)]
B, C, D, E = [], [], [], []
for ds, data, dec, H in sets:
    z = np.load(LOGS / dec.format(H=H)); st = int(z['start'])
    for i, s in enumerate(z['scenarios']):
        f = np.load(BF / data / f'scenario_{int(s):03d}.npz'); G, P = f['gets'].astype(float)[st:], f['puts'].astype(float)[st:]
        n = min(len(G), z['lstm'].shape[1]); G, P = G[:n], P[:n]
        for m in ('oracle', 'lstm', 'ridge_nb', 'ewma', 'last'):
            ch = z[m][i][:n].astype(np.int64)
            for salt in range(5): B.append(dict(dataset=ds, s=int(s), method=m, salt=salt, v=100 * score(G, P, ch, 16, nm_salt(16, salt))[0]))
            for w in (0, 0.5, 1, 2): C.append(dict(dataset=ds, s=int(s), method=m, wcost=w, v=100 * score(G, P, ch, 16, nm_salt(16, 0), wcost=w)[0]))
            for k in (2, 4, 8): D.append(dict(dataset=ds, s=int(s), method=m, k=k, v=100 * score(G, P, ch[:, :k], 16, nm_salt(16, 0))[0]))
        E.append(dict(dataset=ds, s=int(s), oracle=100 * score(G, P, z['oracle'][i][:n].astype(np.int64), 16, nm_salt(16, 0))[0], bound=100 * score(G, P, z['oracle'][i][:n].astype(np.int64), 16, nm_salt(16, 0))[1]))
def table(rows, key, name):
    t = pd.DataFrame(rows); t.to_csv(OUT / f'robust_{name}.csv', index=False)
    for ds, g in t.groupby('dataset', sort=False):
        p = g.pivot_table(index=['s', key], columns='method', values='v')
        res = []
        for kv, q in p.groupby(level=1):
            d1 = q.lstm - q.ewma; d2 = q.lstm - q.ridge_nb
            res.append(dict(**{key: kv}, oracle=q.oracle.mean(), ewma=q.ewma.mean(), ridge=q.ridge_nb.mean(), lstm=q.lstm.mean(),
                            lstm_minus_ewma=f'{d1.mean():+.2f} ({(d1 > 0).sum()}/10)', lstm_minus_ridge=f'{d2.mean():+.2f} ({(d2 > 0).sum()}/10)'))
        say(f'\n  {ds} (lead {"10" if "v1" in ds else "60"} min)\n' + pd.DataFrame(res).round(2).to_string(index=False))
say('\nB. Bucket-to-node hash layout (salt 0 = registered layout)'); table(B, 'salt', 'B_hash')
say('\nC. Writes a replica must absorb (1 = registered)'); table(C, 'wcost', 'C_writecost')
say('\nD. Replication budget k at N=16 (8 = registered)'); table(D, 'k', 'D_budget')
e = pd.DataFrame(E); e.to_csv(OUT / 'robust_E_bound.csv', index=False)
say('\nE. Greedy oracle vs perfect-balance bound (saving %, mean over evaluation scenarios)')
for ds, g in e.groupby('dataset', sort=False): say(f'  {ds}: greedy oracle {g.oracle.mean():.2f} vs bound {g.bound.mean():.2f} -> captures {100 * (g.oracle / g.bound).mean():.0f}% of the bound')
(OUT / 'ROBUSTNESS.txt').write_text('\n'.join(L), encoding='utf-8')
