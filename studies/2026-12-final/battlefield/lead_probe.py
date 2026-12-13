"""Validation-only probe: how much does 'copy only takes effect H windows after the decision'
(lead time) open the gap between persistence and the oracle? Uses scenarios 40-49 only."""
import numpy as np, zlib
G = 16
def load(s): return np.load(f'scenarios/scenario_{s:03d}.npz')['gets'].astype(float)
for N in (16, 32):
    nm = np.array([zlib.crc32(str(c).encode()) % N for c in range(G * G)]); k = N // 2
    for H in (1, 5, 10, 20, 40):
        tot = dict(oracle=0, last=0, ewma=0); none = 0
        for s in range(40, 50):
            g = load(s); e = np.zeros_like(g); acc = g[0].copy()
            for t in range(1, len(g)): e[t] = acc; acc = 0.9 * g[t] + 0.1 * acc
            for t in range(45, len(g)):
                NC = np.bincount(nm, weights=g[t], minlength=N); none += NC.max()
                for n, p in (('oracle', g[t]), ('last', g[t - H]), ('ewma', e[t - H + 1])):
                    c2 = NC.copy()
                    for b in np.argsort(p)[::-1][:k]:
                        hn = nm[b]; mv = g[t, b] / 2; c2[hn] -= mv
                        c2[np.argmin(np.where(np.arange(N) == hn, np.inf, c2))] += mv
                    tot[n] += c2.max()
        r = {n: 1 - v / none for n, v in tot.items()}
        print(f'N={N:2d} lead={H:2d} windows ({H*30/60:4.1f} min): oracle {r["oracle"]:.3f}  last {r["last"]:.3f}  ewma {r["ewma"]:.3f}  gap(oracle-last) {r["oracle"]-r["last"]:.3f}', flush=True)
