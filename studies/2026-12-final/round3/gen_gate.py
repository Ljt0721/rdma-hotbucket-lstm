"""Round 3 (protocol: PROTOCOL_ROUND3_CN.md).  One command runs, in order:
  1. RPGM gate      - pre-registered, independent generator (rpgm_sim.py)
  2. AIS-July gate  - pre-registered replication of the January AIS test on July 2023 data
  3. exports        - exploratory: retrain the same models on v1 / v4 / AIS-January and save evaluation-set
                      predictions for the node-aware replication analysis (node_aware.py, run on CPU afterwards)
Same pipeline as bf_gate4 / ais_gate: 16x16 buckets, true 8-neighbour inputs, greedy placement, k = N/2,
write-aware primary metric, 3 LSTM configurations chosen on validation, seed 7.
Usage:  python gen_gate.py        (resumable; a smoke test runs first)
"""
import sys, os, time, json, zlib, hashlib, ctypes, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent; CLOUD = HERE.parent; OUT = HERE / 'results'; OUT.mkdir(exist_ok=True)
import torch, torch.nn as nn
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
if os.name == 'nt': ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
G = 16; L = 8; SEED, LR, BATCH = 7, 1e-3, 8192
CONFIGS = [(32, 1, 12, 0.0), (64, 1, 12, 0.5), (64, 2, 15, 0.5)]
ALPHAS = [0.01, 0.03, 0.1, 0.3, 0.5, 0.7, 0.9]
LOG = OUT / 'round3_log.txt'
def say(*a):
    s = time.strftime('%H:%M:%S ') + ' '.join(str(x) for x in a); print(s, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f: f.write(s + '\n')

# ------------------------------------------------------------------ datasets
def bf(dirname): return lambda k: CLOUD / 'battlefield' / dirname / f'scenario_{k:03d}.npz'
def ais(folder): return lambda k: folder / f'r{k[0]}_d{k[1]:02d}.npz'
def ais_keys(folder, days, min_rate=100, train_days=range(1, 13)):
    st = pd.read_csv(folder / 'region_day_stats.csv'); m = st[st.day.isin(list(train_days))].groupby('region').reports_per_min.mean()
    keep = [r for r in range(8) if m.get(r, 0) >= min_rate]
    return [(r, d) for d in days for r in keep], {int(r): float(m.get(r, 0)) for r in range(8)}
AISJ = HERE / 'ais_july' / 'data'; AIS1 = CLOUD / 'ais' / 'data'
SPECS = {
    'rpgm':      dict(kind='confirm', path=lambda k: HERE / 'rpgm_scenarios' / f'scenario_{k:03d}.npz', split=(range(0, 40), range(40, 50), range(50, 60)),
                      H=[10, 20, 60], minutes_per_window=0.5, stride=2, ablation=True, yesterday=False),
    'ais_july':  dict(kind='confirm', path=ais(AISJ), split='ais_july', H=[5, 10, 30, 60], minutes_per_window=1, stride=10, ablation=True, yesterday=True),
    'export_v1': dict(kind='export', path=bf('scenarios'), split=(range(0, 40), range(40, 50), range(50, 60)), H=[20], start=27, minutes_per_window=0.5, stride=2, ablation=False, yesterday=False),
    'export_v4': dict(kind='export', path=bf('scenarios_v4'), split=(range(0, 40), range(40, 50), range(50, 60)), H=[120], start=239, minutes_per_window=0.5, stride=30, ablation=False, yesterday=False),
    'export_ais_jan': dict(kind='export', path=ais(AIS1), split='ais_jan', H=[5], start=179, minutes_per_window=1, stride=10, ablation=False, yesterday=True),
}
def split_of(name, spec):
    if spec['split'] == 'ais_july':
        tr, info = ais_keys(AISJ, range(1, 13)); va, _ = ais_keys(AISJ, range(13, 17)); ev, _ = ais_keys(AISJ, range(17, 22))
        say('AIS-July regions (reports/min on training days):', info); return tr, va, ev
    if spec['split'] == 'ais_jan':
        return ais_keys(AIS1, range(1, 13))[0], ais_keys(AIS1, range(13, 17))[0], ais_keys(AIS1, range(17, 22))[0]
    return [list(x) for x in spec['split']]

# ------------------------------------------------------------------ shared pieces (identical to bf_gate4 / ais_gate)
NB_TRUE = np.full((G * G, 8), -1)
for c in range(G * G):
    x, y = divmod(c, G); j = 0
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == dy == 0: continue
            if 0 <= x + dx < G and 0 <= y + dy < G: NB_TRUE[c, j] = (x + dx) * G + y + dy
            j += 1
_r = np.random.default_rng(20261217)
NB_RAND = np.array([_r.choice(np.setdiff1d(np.arange(G * G), [c]), 8, replace=False) for c in range(G * G)])
def relog(Gt): return np.log1p(Gt / np.maximum(Gt.mean(1, keepdims=True), 1e-9))
def STEP(H): return 1 if H <= 20 else 15
def first_target(H): return H + (L - 1) * STEP(H) + STEP(H) - 1
def features(Gt, nbt):
    R = relog(Gt)
    if nbt is None: return R[..., None].astype(np.float32)
    Rp = np.concatenate([R, np.zeros((len(R), 1))], axis=1)
    return np.concatenate([R[..., None], Rp[:, nbt]], axis=-1).astype(np.float32)
def feat_H(Gt, H, nbt):
    st = STEP(H)
    if st == 1: return features(Gt, nbt)
    c = np.cumsum(np.r_[np.zeros((1, Gt.shape[1])), Gt], axis=0); Gs = Gt.copy(); Gs[st - 1:] = (c[st:] - c[:-st]) / st
    return features(Gs, nbt)
def windows_X(F, ts, H):
    st = STEP(H); return np.stack([F[t - H - (L - 1) * st:t - H + 1:st].transpose(1, 0, 2) for t in ts])
def node_map(N): return np.array([zlib.crc32(str(c).encode()) % N for c in range(G * G)])
def score(Gt, Pt, pred, N, start):
    nm = node_map(N); k = max(1, N // 2); ts = np.arange(start, len(Gt)); n = len(ts)
    onehot = np.zeros((G * G, N)); onehot[np.arange(G * G), nm] = 1
    NC = Gt[ts] @ onehot; NW = (Gt[ts] + Pt[ts]) @ onehot; none, none_rw = NC.max(1).sum(), NW.max(1).sum()
    chosen = np.argsort(pred[ts], axis=1, kind='quicksort')[:, ::-1][:, :k]; c2, c3 = NC.copy(), NW.copy(); r = np.arange(n)
    for j in range(k):
        b = chosen[:, j]; hn = nm[b]; mv = Gt[ts, b] / 2; wb = Pt[ts, b]
        c2[r, hn] -= mv; m2 = c2.copy(); m2[r, hn] = np.inf; tg = m2.argmin(1); c2[r, tg] += mv
        m3 = c3.copy(); m3[r, hn] = np.inf; tg3 = m3.argmin(1); c3[r, hn] -= mv; c3[r, tg3] += mv + wb
    return 1 - c2.max(1).sum() / max(none, 1e-9), 1 - c3.max(1).sum() / max(none_rw, 1e-9)
_cache = {}
def load(path):
    if path not in _cache:
        z = np.load(path); _cache[path] = (z['gets'].astype(np.float64), z['puts'].astype(np.float64))
    return _cache[path]
def lag(x, H): e = np.zeros_like(x); e[H:] = x[:-H]; return e
def ewma_pred(Gt, H, a):
    sm = np.empty_like(Gt); acc = Gt[0].copy()
    for t in range(len(Gt)):
        if t: acc = a * Gt[t] + (1 - a) * acc
        sm[t] = acc
    return lag(sm, H)
def cummean_pred(Gt, H): return lag(np.cumsum(Gt, 0) / np.arange(1, len(Gt) + 1)[:, None], H)
def fit_ridge(paths, H, nbt):
    XtX = 0; XtY = 0
    for p in paths:
        Gt = load(p)[0]; F = feat_H(Gt, H, nbt); Y = relog(Gt); t0 = first_target(H)
        for a in range(t0, len(Gt), 400):
            ts = range(a, min(len(Gt), a + 400)); X = windows_X(F, ts, H).reshape(len(ts) * G * G, -1).astype(np.float64)
            A = np.c_[X, np.ones(len(X))]; XtX = XtX + A.T @ A; XtY = XtY + A.T @ Y[a:a + len(ts)].reshape(-1)
    return np.linalg.solve(XtX + np.eye(len(XtY)), XtY)
def ridge_pred(Gt, H, nbt, w):
    F = feat_H(Gt, H, nbt); t0 = first_target(H); n = len(Gt) - t0; st = STEP(H); D = F.shape[-1]
    W = w[:-1].reshape(L, D); acc = np.full((n, G * G), w[-1])
    for l in range(L): b0 = t0 - H - (L - 1 - l) * st; acc += F[b0:b0 + n].astype(np.float64) @ W[l]
    out = np.zeros_like(Gt); out[t0:] = acc; return out
class Net(nn.Module):
    def __init__(s, d, h, layers): super().__init__(); s.l = nn.LSTM(d, h, num_layers=layers, batch_first=True); s.o = nn.Linear(h, 1)
    def forward(s, x): o, _ = s.l(x); return s.o(o[:, -1]).squeeze(-1)
def xy(paths, H, nbt, stride):
    Xs, Ys = [], []
    for i, p in enumerate(paths):
        Gt = load(p)[0]; F = feat_H(Gt, H, nbt); Y = relog(Gt).astype(np.float32)
        ts = range(first_target(H) + (7 * i) % stride, len(Gt), stride)
        Xs.append(windows_X(F, ts, H).reshape(-1, L, F.shape[-1])); Ys.append(np.stack([Y[t] for t in ts]).reshape(-1))
    return np.concatenate(Xs), np.concatenate(Ys)
def train_lstm(tr, va, H, nbt, cfg, stride, epochs=None):
    h, layers, ep, hot = cfg; ep = epochs or ep
    Xtr, Ytr = xy(tr, H, nbt, stride); Xva, Yva = xy(va, H, nbt, stride * 2)
    xt, yt = torch.tensor(Xtr, device=dev), torch.tensor(Ytr, device=dev); xv, yv = torch.tensor(Xva, device=dev), torch.tensor(Yva, device=dev); del Xtr, Xva
    torch.manual_seed(SEED); np.random.seed(SEED)
    m = Net(xt.shape[-1], h, layers).to(dev); opt = torch.optim.Adam(m.parameters(), LR); best, state = 1e9, None; t1 = time.time()
    for e in range(ep):
        m.train(); perm = torch.randperm(len(xt), device=dev)
        for i in range(0, len(xt), BATCH):
            j = perm[i:i + BATCH]; y = yt[j]; w = 1 + hot * torch.expm1(y)
            loss = (w * (m(xt[j]) - y) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            pv = torch.cat([m(xv[i:i + 65536]) for i in range(0, len(xv), 65536)]); vl = ((1 + hot * torch.expm1(yv)) * (pv - yv) ** 2).mean().item()
        if vl < best: best, state = vl, {k: v.clone() for k, v in m.state_dict().items()}
        print(f'      epoch {e + 1}/{ep} validation loss {vl:.4f} ({time.time() - t1:.0f}s, {len(xt):,} samples)', flush=True)
    m.load_state_dict(state); m.eval(); del xt, yt, xv, yv
    if dev == 'cuda': torch.cuda.empty_cache()
    return m
def lstm_pred(net, Gt, H, nbt):
    F = feat_H(Gt, H, nbt); t0 = first_target(H); out = np.zeros_like(Gt)
    with torch.no_grad():
        for a in range(t0, len(Gt), 256):
            ts = range(a, min(len(Gt), a + 256)); x = torch.tensor(windows_X(F, ts, H).reshape(-1, L, F.shape[-1]), device=dev)
            out[a:a + len(ts)] = net(x).float().cpu().numpy().reshape(len(ts), G * G)
    return out

# ------------------------------------------------------------------ one (dataset, lead time)
def run_one(name, spec, H, keys, smoke=False):
    tag = f'{name}_H{H}'; f = OUT / f'{tag}.csv'
    if f.exists() and not smoke: say(f'{tag}: already done, skipped'); return
    trk, vak, evk = keys
    if smoke: trk, vak, evk = trk[:3], vak[:2], evk[:2]
    P = spec['path']; tr = [P(k) for k in trk]; va = [P(k) for k in vak]; ev = [P(k) for k in evk]
    start = spec.get('start') or max(first_target(h) for h in spec['H'])
    sc = lambda p, pred: score(*load(p), pred, 16, start)
    rows = []; t0 = time.time()
    def add(method, preds, paths, keys_, split):
        for p, k in zip(paths, keys_):
            Gt, Pt = load(p)
            for N in (16, 32):
                ro, rw = score(Gt, Pt, preds[p], N, start)
                rows.append(dict(dataset=name, split=split, H=H, minutes=H * spec['minutes_per_window'], method=method, key=str(k), N=N, saving_rw=rw, saving_reads=ro))
    a = max(ALPHAS, key=lambda a: np.mean([sc(p, ewma_pred(load(p)[0], H, a))[1] for p in va]))
    say(f'{tag}: EWMA alpha chosen on validation = {a}')
    for split, S, K in (('validation', va, vak), ('evaluation', ev, evk)):
        add('oracle', {p: load(p)[0] for p in S}, S, K, split)
        add('last', {p: lag(load(p)[0], H) for p in S}, S, K, split)
        add('ewma', {p: ewma_pred(load(p)[0], H, a) for p in S}, S, K, split)
        add('mean_so_far', {p: cummean_pred(load(p)[0], H) for p in S}, S, K, split)
        if spec['yesterday']:
            prev = lambda k: P((k[0], k[1] - 1))
            add('yesterday', {p: load(prev(k))[0] for p, k in zip(S, K)}, S, K, split)
    ridge = {}
    for nbname, nbt in (('nb', NB_TRUE),) + ((('self', None), ('rand', NB_RAND)) if spec['ablation'] else ()):
        w = fit_ridge(tr, H, nbt)
        for split, S, K in (('validation', va, vak), ('evaluation', ev, evk)):
            pr = {p: ridge_pred(load(p)[0], H, nbt, w) for p in S}; add(f'ridge_{nbname}', pr, S, K, split)
            if nbname == 'nb' and split == 'evaluation': ridge = pr
    say(f'{tag}: baselines and ridge done ({time.time() - t0:.0f}s)')
    best = None
    for cfg in CONFIGS:
        say(f'{tag}: training LSTM {cfg} on {dev}')
        net = train_lstm(tr, va, H, NB_TRUE, cfg, spec['stride'] * (10 if smoke else 1), 1 if smoke else None)
        v = np.mean([sc(p, lstm_pred(net, load(p)[0], H, NB_TRUE))[1] for p in va])
        say(f'{tag}: {cfg} validation saving {100 * v:.3f}%')
        if best is None or v > best[0]: best = (v, cfg, net)
        if smoke: break
    _, cfg, net = best; say(f'{tag}: chosen configuration {cfg}')
    lp = {}
    for split, S, K in (('validation', va, vak), ('evaluation', ev, evk)):
        pr = {p: lstm_pred(net, load(p)[0], H, NB_TRUE) for p in S}; add('lstm', pr, S, K, split)
        if split == 'evaluation': lp = pr
    if spec['ablation'] and not smoke:
        for nbname, nbt in (('self', None), ('rand', NB_RAND)):
            say(f'{tag}: ablation LSTM ({nbname})'); n2 = train_lstm(tr, va, H, nbt, cfg, spec['stride'])
            add(f'lstm_{nbname}', {p: lstm_pred(n2, load(p)[0], H, nbt) for p in ev}, ev, evk, 'evaluation')
    if not smoke:
        np.savez_compressed(OUT / f'pred_{tag}.npz', keys=np.array([str(k) for k in evk]), start=start, ewma_alpha=a,
                            lstm=np.stack([lp[p] for p in ev]).astype(np.float16), ridge_nb=np.stack([ridge[p] for p in ev]).astype(np.float16),
                            ewma=np.stack([ewma_pred(load(p)[0], H, a) for p in ev]).astype(np.float32))
        df = pd.DataFrame(rows); df['config'] = str(cfg); df['ewma_alpha'] = a; df.to_csv(f, index=False)
    say(f'{tag}: finished in {(time.time() - t0) / 60:.1f} min')

def verdict():
    L_ = ['Round 3 results (PROTOCOL_ROUND3_CN.md). Evaluation sets, mean saving %, write-aware metric, N=16 unless stated.']
    for name in ('rpgm', 'ais_july'):
        fs = sorted(OUT.glob(f'{name}_H*.csv'))
        if not fs: continue
        d = pd.concat([pd.read_csv(f) for f in fs]); e = d[(d.split == 'evaluation') & (d.N == 16)]
        L_.append(f'\n=== {name} (pre-registered) ===\n' + (e.pivot_table(index='method', columns='minutes', values='saving_rw') * 100).round(3).to_string())
        for H in sorted(e.H.unique()):
            x = e[e.H == H].set_index(['key', 'method']).saving_rw.unstack(); res = []
            for b in ('ewma', 'ridge_nb'):
                dd = (x['lstm'] - x[b]) * 100; res.append((b, dd.mean(), int((dd > 0).sum()), len(dd)))
            ok = all(m > 0 and w >= 0.6 * n for _, m, w, n in res); small = ok and min(m for _, m, _, _ in res) < 0.5
            head = (x['oracle'] - x['last']).mean() * 100; nb = ((x['lstm'] - x['lstm_self']) * 100).mean() if 'lstm_self' in x else float('nan')
            L_.append(f'  lead {e[e.H == H].minutes.iloc[0]:g} min: ' + '; '.join(f'LSTM - {b}: {m:+.3f} pt ({w}/{n})' for b, m, w, n in res)
                      + f'; headroom {head:.2f} pt; neighbour gain {nb:+.3f} pt -> ' + ('PASS' + (' (practically small, < 0.5 pt)' if small else '') if ok else 'FAIL'))
    (OUT / 'ROUND3_SUMMARY.txt').write_text('\n'.join(L_), encoding='utf-8'); print('\n'.join(L_))

def check_frozen():
    f = HERE / 'FROZEN_SHA256_ROUND3.txt'
    if not f.exists(): say('WARNING: FROZEN_SHA256_ROUND3.txt missing'); return
    for line in f.read_text(encoding='utf-8').splitlines():
        if '  ' not in line or line.startswith('#'): continue
        h, name = line.split('  ', 1); p = HERE / name.strip()
        say(f'frozen check {name.strip()}: ' + ('OK' if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == h else 'CHANGED'))

if __name__ == '__main__':
    say(f'=== round 3 start, device {dev} ==='); check_frozen()
    sys.path.insert(0, str(HERE))
    import rpgm_sim
    if len(list((HERE / 'rpgm_scenarios').glob('*.npz'))) < 60:
        say('generating 60 RPGM scenarios'); (HERE / 'rpgm_scenarios').mkdir(exist_ok=True)
        for s in range(60):
            p = HERE / 'rpgm_scenarios' / f'scenario_{s:03d}.npz'
            if not p.exists(): g, q = rpgm_sim.simulate(s); np.savez_compressed(p, gets=g, puts=q)
    try:
        run_one('rpgm', SPECS['rpgm'], 10, split_of('rpgm', SPECS['rpgm']), smoke=True); _cache.clear(); say('smoke test PASSED')
    except Exception as e:
        import traceback; traceback.print_exc(); say(f'SMOKE TEST FAILED: {type(e).__name__}: {e}'); sys.exit(1)
    T0 = time.time()
    for H in SPECS['rpgm']['H']: run_one('rpgm', SPECS['rpgm'], H, split_of('rpgm', SPECS['rpgm'])); _cache.clear()
    need = [d for d in range(1, 22) for r in range(8) if not (AISJ / f'r{r}_d{d:02d}.npz').exists()]
    if need:
        say('downloading and preparing NOAA AIS July 2023 (about 6-7 GB, resumable)')
        sys.path.insert(0, str(HERE / 'ais_july')); import ais_prep_july; ais_prep_july.main()
    kj = split_of('ais_july', SPECS['ais_july'])
    for H in SPECS['ais_july']['H']: run_one('ais_july', SPECS['ais_july'], H, kj); _cache.clear()
    verdict()
    for name in ('export_v1', 'export_v4', 'export_ais_jan'):
        sp = SPECS[name]; keys = split_of(name, sp)
        for H in sp['H']: run_one(name, sp, H, keys); _cache.clear()
    verdict(); say(f'=== round 3 done in {(time.time() - T0) / 60:.0f} min; see results/ROUND3_SUMMARY.txt ===')
