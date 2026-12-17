"""Pre-registered test on REAL spatial entity-state data (NOAA AIS vessel positions). Protocol: PROTOCOL_AIS_CN.md.
Same pipeline as the battlefield gate: 16 x 16 buckets, true 8-neighbour inputs, greedy placement, k = N/2,
write-aware primary metric.  Train on days 1-12, choose settings on days 13-16, evaluate ONCE on days 17-21.

Usage (from the ais folder):   python ais_gate.py
Downloads and prepares the data first if needed (about 6 GB), runs a smoke test, then the full gate.
Re-running skips finished parts.
"""
import sys, os, time, json, zlib, hashlib, ctypes, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent; DATA = HERE / 'data'; OUT = HERE / 'results'; OUT.mkdir(exist_ok=True)
import torch, torch.nn as nn
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
if os.name == 'nt': ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)

G = 16; L = 8; R_ALL = list(range(8))
TRAIN_D, VAL_D, EVAL_D = list(range(1, 13)), list(range(13, 17)), list(range(17, 22))
HS = [5, 10, 30, 60]                      # lead time in one-minute windows
CONFIGS = [(32, 1, 12, 0.0), (64, 1, 12, 0.5), (64, 2, 15, 0.5)]   # hidden, layers, epochs, hot weight (as in the battlefield gate)
ALPHAS = [0.01, 0.03, 0.1, 0.3, 0.5, 0.7, 0.9]
MIN_REPORTS_PER_MIN = 100                  # region kept only if its TRAINING days average at least this many reports per minute
TRAIN_STRIDE, INNER_STRIDE, SEED, LR, BATCH = 10, 20, 7, 1e-3, 8192
LOG = OUT / 'ais_gate_log.txt'
def say(*a):
    s = time.strftime('%H:%M:%S ') + ' '.join(str(x) for x in a); print(s, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f: f.write(s + '\n')

# ---------------------------------------------------------------- shared pieces (identical to the battlefield gate)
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
START = max(first_target(H) for H in HS)   # 179: every method and lead time is scored on the same minutes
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
def score(Gt, Pt, pred, N, start=START):
    nm = node_map(N); k = max(1, N // 2); ts = np.arange(start, len(Gt)); n = len(ts)
    onehot = np.zeros((G * G, N)); onehot[np.arange(G * G), nm] = 1
    NC = Gt[ts] @ onehot; NW = (Gt[ts] + Pt[ts]) @ onehot; none, none_rw = NC.max(1).sum(), NW.max(1).sum()
    chosen = np.argsort(pred[ts], axis=1, kind='quicksort')[:, ::-1][:, :k]; c2, c3 = NC.copy(), NW.copy(); r = np.arange(n)
    for j in range(k):
        b = chosen[:, j]; hn = nm[b]; mv = Gt[ts, b] / 2; wb = Pt[ts, b]
        c2[r, hn] -= mv; m2 = c2.copy(); m2[r, hn] = np.inf; tg = m2.argmin(1); c2[r, tg] += mv
        m3 = c3.copy(); m3[r, hn] = np.inf; tg3 = m3.argmin(1); c3[r, hn] -= mv; c3[r, tg3] += mv + wb
    return 1 - c2.max(1).sum() / max(none, 1e-9), 1 - c3.max(1).sum() / max(none_rw, 1e-9)

# ---------------------------------------------------------------- data
_cache = {}
def load(r, d):
    if (r, d) not in _cache:
        z = np.load(DATA / f'r{r}_d{d:02d}.npz'); _cache[(r, d)] = (z['gets'].astype(np.float64), z['puts'].astype(np.float64))
    return _cache[(r, d)]
def scen(regions, days): return [(r, d) for d in days for r in regions]

# ---------------------------------------------------------------- baselines
def lag(x, H): e = np.zeros_like(x); e[H:] = x[:-H]; return e
def ewma_pred(Gt, H, a):
    sm = np.empty_like(Gt); acc = Gt[0].copy()
    for t in range(len(Gt)):
        if t: acc = a * Gt[t] + (1 - a) * acc
        sm[t] = acc
    return lag(sm, H)
def cummean_pred(Gt, H): return lag(np.cumsum(Gt, 0) / np.arange(1, len(Gt) + 1)[:, None], H)
def yesterday_pred(r, d): return load(r, d - 1)[0]       # same minute on the previous day (known in advance)

# ---------------------------------------------------------------- learned models
def fit_ridge(train, H, nbt):
    XtX = 0; XtY = 0
    for s in train:
        Gt = load(*s)[0]; F = feat_H(Gt, H, nbt); Y = relog(Gt); t0 = first_target(H)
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
def xy(scens, H, nbt, stride):
    Xs, Ys = [], []
    for i, s in enumerate(scens):
        Gt = load(*s)[0]; F = feat_H(Gt, H, nbt); Y = relog(Gt).astype(np.float32)
        ts = range(first_target(H) + (7 * i) % stride, len(Gt), stride)
        Xs.append(windows_X(F, ts, H).reshape(-1, L, F.shape[-1])); Ys.append(np.stack([Y[t] for t in ts]).reshape(-1))
    return np.concatenate(Xs), np.concatenate(Ys)
def train_lstm(train, inner, H, nbt, cfg, epochs=None):
    h, layers, ep, hot = cfg; ep = epochs or ep
    Xtr, Ytr = xy(train, H, nbt, TRAIN_STRIDE); Xva, Yva = xy(inner, H, nbt, INNER_STRIDE)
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

# ---------------------------------------------------------------- the gate
def rows_for(name, H, preds, scens, split):
    out = []
    for s in scens:
        Gt, Pt = load(*s)
        for N in (16, 32):
            ro, rw = score(Gt, Pt, preds[s], N)
            out.append(dict(split=split, H=H, method=name, region=s[0], day=s[1], N=N, saving_rw=rw, saving_reads=ro))
    return out

def run_H(H, regions, smoke=False):
    f = OUT / f'ais_H{H}.csv'
    if f.exists() and not smoke: say(f'H={H}: already done, skipped'); return
    tr = scen(regions, TRAIN_D); va = scen(regions, VAL_D); ev = scen(regions, EVAL_D)
    if smoke: tr, va, ev = tr[:3], va[:2], ev[:2]
    inner = va                      # validation days pick the epoch, the configuration and the EWMA alpha
    rows = []; t0 = time.time()
    a = max(ALPHAS, key=lambda a: np.mean([score(*load(*s), ewma_pred(load(*s)[0], H, a), 16)[1] for s in va]))
    say(f'H={H} min: EWMA alpha chosen on validation days = {a}')
    for split, S in (('validation', va), ('evaluation', ev)):
        rows += rows_for('oracle', H, {s: load(*s)[0] for s in S}, S, split)
        rows += rows_for('last', H, {s: lag(load(*s)[0], H) for s in S}, S, split)
        rows += rows_for('ewma', H, {s: ewma_pred(load(*s)[0], H, a) for s in S}, S, split)
        rows += rows_for('mean_so_far', H, {s: cummean_pred(load(*s)[0], H) for s in S}, S, split)
        rows += rows_for('yesterday', H, {s: yesterday_pred(*s) for s in S}, S, split)
    for nbname, nbt in (('nb', NB_TRUE), ('self', None), ('rand', NB_RAND)):
        w = fit_ridge(tr, H, nbt)
        for split, S in (('validation', va), ('evaluation', ev)): rows += rows_for(f'ridge_{nbname}', H, {s: ridge_pred(load(*s)[0], H, nbt, w) for s in S}, S, split)
    say(f'H={H} min: baselines and ridge done ({time.time() - t0:.0f}s)')
    # LSTM: choose the configuration on the validation days (true neighbours), evaluate the chosen one once
    best = None
    for ci, cfg in enumerate(CONFIGS):
        say(f'H={H} min: training LSTM configuration {cfg} on {dev}')
        net = train_lstm(tr, inner, H, NB_TRUE, cfg, 1 if smoke else None)
        v = np.mean([score(*load(*s), lstm_pred(net, load(*s)[0], H, NB_TRUE), 16)[1] for s in va])
        say(f'H={H} min: configuration {cfg}: validation saving {100 * v:.3f}%')
        if best is None or v > best[0]: best = (v, cfg, net)
        if smoke: break
    _, cfg, net = best; say(f'H={H} min: chosen configuration {cfg}')
    for split, S in (('validation', va), ('evaluation', ev)): rows += rows_for('lstm', H, {s: lstm_pred(net, load(*s)[0], H, NB_TRUE) for s in S}, S, split)
    # secondary (ablation, not part of the verdict): same configuration, own bucket only / random neighbours
    if not smoke:
        for nbname, nbt in (('self', None), ('rand', NB_RAND)):
            say(f'H={H} min: ablation LSTM ({nbname})'); n2 = train_lstm(tr, inner, H, nbt, cfg)
            rows += rows_for(f'lstm_{nbname}', H, {s: lstm_pred(n2, load(*s)[0], H, nbt) for s in ev}, ev, 'evaluation')
    df = pd.DataFrame(rows); df['config'] = str(cfg); df['ewma_alpha'] = a
    if not smoke: df.to_csv(f, index=False)
    say(f'H={H} min finished in {(time.time() - t0) / 60:.1f} min')
    return df

def verdict():
    fs = sorted(OUT.glob('ais_H*.csv'))
    if not fs: return
    d = pd.concat([pd.read_csv(f) for f in fs]); lines = ['AIS gate (pre-registered, PROTOCOL_AIS_CN.md). Evaluation days 17-21, mean saving %, write-aware metric.']
    for N in (16, 32):
        e = d[(d.split == 'evaluation') & (d.N == N)]
        t = e.pivot_table(index='method', columns='H', values='saving_rw') * 100
        lines.append(f'\nN={N}   (columns: lead time in minutes)\n' + t.round(3).to_string())
        for H in sorted(e.H.unique()):
            x = e[e.H == H].set_index(['region', 'day', 'method']).saving_rw.unstack()
            res = []
            for b in ('ewma', 'ridge_nb'):
                dd = (x['lstm'] - x[b]) * 100; res.append((b, dd.mean(), (dd > 0).sum(), len(dd)))
            ok = all(m > 0 and w >= 0.6 * n for _, m, w, n in res)
            head = (x['oracle'] - x['last']).mean() * 100
            s = '; '.join(f'LSTM - {b}: {m:+.3f} pt, better in {w}/{n}' for b, m, w, n in res)
            dy = (x['lstm'] - x['yesterday']) * 100; s += f'; [secondary] LSTM - yesterday: {dy.mean():+.3f} pt, better in {(dy > 0).sum()}/{len(dy)}'
            lines.append(f'  lead {H:>2} min: {s}; headroom (oracle - copy-last) {head:.2f} pt -> ' + ('PASS' if ok else 'FAIL') + (' (registered criterion applies to N=16)' if N == 32 else ''))
    (OUT / 'AIS_SUMMARY.txt').write_text('\n'.join(lines), encoding='utf-8'); print('\n'.join(lines))

def check_frozen():
    f = HERE / 'FROZEN_SHA256_AIS.txt'
    if not f.exists(): say('WARNING: FROZEN_SHA256_AIS.txt missing'); return
    for line in f.read_text(encoding='utf-8').splitlines():
        if '  ' not in line or line.startswith('#'): continue
        h, name = line.split('  ', 1); p = HERE / name.strip()
        now = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else 'missing'
        say(f'frozen check {name.strip()}: ' + ('OK' if now == h else f'CHANGED ({now[:12]})'))

def kept_regions():
    st = pd.read_csv(DATA / 'region_day_stats.csv'); st = st[st.day.isin(TRAIN_D)]
    m = st.groupby('region').reports_per_min.mean(); keep = [r for r in R_ALL if m.get(r, 0) >= MIN_REPORTS_PER_MIN]
    for r in R_ALL: say(f'region {r}: {m.get(r, 0):8.1f} reports/min on training days -> ' + ('kept' if r in keep else 'EXCLUDED (below threshold)'))
    return keep

if __name__ == '__main__':
    say(f'=== AIS gate start, device {dev} ==='); check_frozen()
    need = [(r, d) for r in R_ALL for d in range(1, 22) if not (DATA / f'r{r}_d{d:02d}.npz').exists()]
    if need:
        say(f'{len(need)} region-day files missing: downloading and preparing NOAA AIS data (about 6 GB, resumable)')
        sys.path.insert(0, str(HERE)); import ais_prep; ais_prep.main()
    regions = kept_regions()
    try:
        run_H(5, regions, smoke=True); _cache.clear(); say('smoke test PASSED')
    except Exception as e:
        import traceback; traceback.print_exc(); say(f'SMOKE TEST FAILED: {type(e).__name__}: {e}'); sys.exit(1)
    T0 = time.time()
    for H in HS: run_H(H, regions); _cache.clear()
    verdict(); say(f'=== AIS gate done in {(time.time() - T0) / 60:.0f} min; see results/AIS_SUMMARY.txt ===')
