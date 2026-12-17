"""EXPLORATORY (post hoc) ablation and time-shuffle study. Not part of any pre-registered protocol.

Question 1 (neighbour ablation): does the spatial neighbourhood carry predictive information?
    LSTM and ridge with (a) own bucket only, (b) the 8 true map neighbours, (c) 8 random fixed buckets.
Question 2 (time shuffle): does the LSTM's advantage depend on temporal order?
    Every scenario's windows are permuted (same permutation for reads and writes), then everything is re-run.

Hygiene: train on scenarios 0-35, choose the epoch on 36-39, REPORT ON THE VALIDATION SCENARIOS 40-49.
The evaluation scenarios 50-59 are not touched.  One LSTM configuration (64 units x 2 layers, 15 epochs,
hot-sample weight 0.5 - the one selected most often in the formal runs); seeds 7 and 8 for the ablation.
Scoring is identical to bf_gate4 (greedy placement, k = N/2, write-aware primary metric).

Usage (from claude-cloud/battlefield/exploratory):   python ablation_gate.py
Re-running skips finished combinations.  A 1-epoch smoke test runs first and stops the script if anything fails.
"""
import sys, os, time, json, zlib, ctypes, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent; BF = HERE.parent; OUT = HERE / 'results'; OUT.mkdir(exist_ok=True)
import torch, torch.nn as nn
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
if os.name == 'nt': ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # keep the PC awake while running

G = 16; L = 8; NB_COUNT = 8
TRAIN, INNER, REPORT = list(range(0, 36)), list(range(36, 40)), list(range(40, 50))
COMBOS = [('v1', 'scenarios', 10), ('v1', 'scenarios', 20), ('v4', 'scenarios_v4', 120)]   # (workload, data dir, lead H in windows)
CFG = dict(hidden=64, layers=2, epochs=15, hot=0.5, lr=1e-3, batch=8192)
SEEDS = [7, 8]
LOG = OUT / 'ablation_log.txt'
def say(*a):
    s = time.strftime('%H:%M:%S ') + ' '.join(str(x) for x in a); print(s, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f: f.write(s + '\n')

# ---------------------------------------------------------------- neighbourhoods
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
NEIGH = {'self': None, 'nb': NB_TRUE, 'rand': NB_RAND}

# ---------------------------------------------------------------- data
_cache = {}
def load(data, s, shuffle):
    key = (data, s, shuffle)
    if key not in _cache:
        z = np.load(BF / data / f'scenario_{s:03d}.npz'); g, p = z['gets'].astype(np.float32), z['puts'].astype(np.float32)
        if shuffle:
            perm = np.random.default_rng(1000 + s).permutation(len(g)); g, p = g[perm], p[perm]
        _cache[key] = (g, p)
    g, p = _cache[key]; return g.astype(np.float64), p.astype(np.float64)

def relog(Gt): return np.log1p(Gt / np.maximum(Gt.mean(1, keepdims=True), 1e-9))
def STEP(H): return 1 if H <= 20 else 15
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
def first_target(H): return H + (L - 1) * STEP(H) + STEP(H) - 1
def windows_X(F, ts, H):
    st = STEP(H); return np.stack([F[t - H - (L - 1) * st:t - H + 1:st].transpose(1, 0, 2) for t in ts])
def node_map(N): return np.array([zlib.crc32(str(c).encode()) % N for c in range(G * G)])

def score(Gt, Pt, pred, N, start):
    nm = node_map(N); k = max(1, N // 2); T = len(Gt); ts = np.arange(start, T); n = len(ts)
    onehot = np.zeros((G * G, N)); onehot[np.arange(G * G), nm] = 1
    NC = Gt[ts] @ onehot; NW = (Gt[ts] + Pt[ts]) @ onehot; none, none_rw = NC.max(1).sum(), NW.max(1).sum()
    chosen = np.argsort(pred[ts], axis=1, kind='quicksort')[:, ::-1][:, :k]; c2, c3 = NC.copy(), NW.copy(); r = np.arange(n)
    for j in range(k):
        b = chosen[:, j]; hn = nm[b]; mv = Gt[ts, b] / 2; wb = Pt[ts, b]
        c2[r, hn] -= mv; m2 = c2.copy(); m2[r, hn] = np.inf; tg = m2.argmin(1); c2[r, tg] += mv
        m3 = c3.copy(); m3[r, hn] = np.inf; tg3 = m3.argmin(1); c3[r, hn] -= mv; c3[r, tg3] += mv + wb
    return 1 - c2.max(1).sum() / none, 1 - c3.max(1).sum() / none_rw

def ewma_pred(Gt, H, a):
    sm = np.empty_like(Gt); acc = Gt[0].copy()
    for t in range(len(Gt)):
        if t: acc = a * Gt[t] + (1 - a) * acc
        sm[t] = acc
    e = np.zeros_like(Gt); e[H:] = sm[:-H]; return e

# ---------------------------------------------------------------- models
class Net(nn.Module):
    def __init__(s, d, h, layers): super().__init__(); s.l = nn.LSTM(d, h, num_layers=layers, batch_first=True); s.o = nn.Linear(h, 1)
    def forward(s, x): o, _ = s.l(x); return s.o(o[:, -1]).squeeze(-1)

def xy(data, scen, H, nbt, stride, shuffle):
    Xs, Ys = [], []
    for s in scen:
        Gt = load(data, s, shuffle)[0]; F = feat_H(Gt, H, nbt); Y = relog(Gt).astype(np.float32)
        ts = range(first_target(H) + (7 * s) % stride, len(Gt), stride)
        Xs.append(windows_X(F, ts, H).reshape(-1, L, F.shape[-1])); Ys.append(np.stack([Y[t] for t in ts]).reshape(-1))
    return np.concatenate(Xs), np.concatenate(Ys)

def fit_ridge(data, H, nbt, shuffle, start_scen=TRAIN):
    XtX = 0; XtY = 0
    for s in start_scen:
        Gt = load(data, s, shuffle)[0]; F = feat_H(Gt, H, nbt); Y = relog(Gt); t0 = first_target(H)
        for a in range(t0, len(Gt), 500):
            ts = range(a, min(len(Gt), a + 500)); X = windows_X(F, ts, H).reshape(len(ts) * G * G, -1).astype(np.float64)
            A = np.c_[X, np.ones(len(X))]; XtX = XtX + A.T @ A; XtY = XtY + A.T @ Y[a:a + len(ts)].reshape(-1)
    return np.linalg.solve(XtX + np.eye(len(XtY)), XtY)

def ridge_pred(Gt, H, nbt, w):
    F = feat_H(Gt, H, nbt); t0 = first_target(H); n = len(Gt) - t0; st = STEP(H); D = F.shape[-1]
    W = w[:-1].reshape(L, D); acc = np.full((n, G * G), w[-1])
    for l in range(L): b0 = t0 - H - (L - 1 - l) * st; acc += F[b0:b0 + n].astype(np.float64) @ W[l]
    out = np.zeros_like(Gt); out[t0:] = acc; return out

def lstm_pred(net, Gt, H, nbt):
    F = feat_H(Gt, H, nbt); t0 = first_target(H); out = np.zeros_like(Gt)
    with torch.no_grad():
        for a in range(t0, len(Gt), 256):
            ts = range(a, min(len(Gt), a + 256)); x = torch.tensor(windows_X(F, ts, H).reshape(-1, L, F.shape[-1]), device=dev)
            out[a:a + len(ts)] = net(x).float().cpu().numpy().reshape(len(ts), G * G)
    return out

def train_lstm(data, H, nbt, shuffle, seed, epochs, stride, inner_stride):
    Xtr, Ytr = xy(data, TRAIN, H, nbt, stride, shuffle); Xva, Yva = xy(data, INNER, H, nbt, inner_stride, shuffle)
    xt, yt = torch.tensor(Xtr, device=dev), torch.tensor(Ytr, device=dev); xv, yv = torch.tensor(Xva, device=dev), torch.tensor(Yva, device=dev)
    del Xtr, Xva
    torch.manual_seed(seed); np.random.seed(seed)
    m = Net(xt.shape[-1], CFG['hidden'], CFG['layers']).to(dev); opt = torch.optim.Adam(m.parameters(), CFG['lr']); best, state = 1e9, None; t1 = time.time()
    for e in range(epochs):
        m.train(); perm = torch.randperm(len(xt), device=dev)
        for i in range(0, len(xt), CFG['batch']):
            j = perm[i:i + CFG['batch']]; y = yt[j]; w = 1 + CFG['hot'] * torch.expm1(y)
            loss = (w * (m(xt[j]) - y) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            pv = torch.cat([m(xv[i:i + 65536]) for i in range(0, len(xv), 65536)]); vl = ((1 + CFG['hot'] * torch.expm1(yv)) * (pv - yv) ** 2).mean().item()
        if vl < best: best, state = vl, {k: v.clone() for k, v in m.state_dict().items()}
        print(f'      epoch {e + 1}/{epochs} inner-val loss {vl:.4f} ({time.time() - t1:.0f}s)', flush=True)
    m.load_state_dict(state); m.eval(); n = len(yt); del xt, yt, xv, yv
    if dev == 'cuda': torch.cuda.empty_cache()
    return m, n

# ---------------------------------------------------------------- one combination
def run_combo(wl, data, H, smoke=False):
    tag = f'{wl}_H{H}'; done_f = OUT / f'done_{tag}.json'; res_f = OUT / f'ablation_{tag}.csv'
    done = set(json.loads(done_f.read_text())) if (done_f.exists() and not smoke) else set()
    report = REPORT[:2] if smoke else REPORT; stride = (2 if wl == 'v1' else 30) * (10 if smoke else 1); inner_stride = stride * 2
    epochs = 1 if smoke else CFG['epochs']; start = 27 if wl == 'v1' else first_target(H)   # same scoring start as the formal runs
    rows = []; _cache.clear()
    def record(name, preds_by_scen, shuffle):
        for s in report:
            Gt, Pt = load(data, s, shuffle)
            for N in (16, 32):
                ro, rw = score(Gt, Pt, preds_by_scen[s], N, start)
                rows.append(dict(workload=wl, H=H, minutes=H * 0.5, variant=name, scenario=s, N=N, saving_rw=rw, saving_reads=ro))
    def item(name, fn):
        if name in done: say(f'  {tag} {name}: already done, skipped'); return
        t = time.time(); fn(); done.add(name)
        if not smoke:
            df = pd.DataFrame(rows); old = pd.read_csv(res_f) if res_f.exists() else None
            (pd.concat([old, df]) if old is not None else df).to_csv(res_f, index=False); rows.clear()
            done_f.write_text(json.dumps(sorted(done)))
        say(f'  {tag} {name}: finished in {time.time() - t:.0f}s')
    for shuffle in (False, True):
        sx = '_shuf' if shuffle else ''
        def base():
            # EWMA alpha chosen on the inner scenarios (not on the reported ones)
            a = max([0.1, 0.2, 0.3, 0.5, 0.7, 0.9], key=lambda a: np.mean([score(*load(data, s, shuffle), ewma_pred(load(data, s, shuffle)[0], H, a), 16, start)[1] for s in INNER]))
            for name, fn in (('oracle', lambda g: g), ('last', lambda g: np.r_[np.zeros((H, g.shape[1])), g[:-H]]), ('ewma', lambda g: ewma_pred(g, H, a))):
                record(name + sx, {s: fn(load(data, s, shuffle)[0]) for s in report}, shuffle)
            say(f'  {tag} baselines{sx}: EWMA alpha {a}')
        item('baselines' + sx, base)
        for nbname in (('self', 'nb', 'rand') if not shuffle else ('nb',)):
            nbt = NEIGH[nbname]
            def rid(nbname=nbname, nbt=nbt):
                w = fit_ridge(data, H, nbt, shuffle, TRAIN[:4] if smoke else TRAIN)
                record(f'ridge_{nbname}{sx}', {s: ridge_pred(load(data, s, shuffle)[0], H, nbt, w) for s in report}, shuffle)
            item(f'ridge_{nbname}{sx}', rid)
            for seed in (SEEDS if not (shuffle or smoke) else SEEDS[:1]):
                def lst(nbname=nbname, nbt=nbt, seed=seed):
                    say(f'  {tag} training LSTM {nbname}{sx} seed {seed} on {dev} ...')
                    net, n = train_lstm(data, H, nbt, shuffle, seed, epochs, stride, inner_stride)
                    record(f'lstm_{nbname}{sx}_s{seed}', {s: lstm_pred(net, load(data, s, shuffle)[0], H, nbt) for s in report}, shuffle)
                    say(f'  {tag} LSTM {nbname}{sx} seed {seed}: {n:,} training samples')
                item(f'lstm_{nbname}{sx}_s{seed}', lst)
            if smoke: break
        if smoke: break
    return rows

def summarise():
    fs = sorted(OUT.glob('ablation_*.csv'))
    if not fs: return
    d = pd.concat([pd.read_csv(f) for f in fs]); d['family'] = d.variant.str.replace(r'_s\d+$', '', regex=True)
    lines = ['EXPLORATORY ablation, reported on validation scenarios 40-49 (mean over scenarios; LSTM averaged over seeds), write-aware saving %']
    for (wl, H, N), g in d.groupby(['workload', 'H', 'N']):
        m = g.groupby('family').saving_rw.mean() * 100
        lines.append(f'\n{wl}  lead {H * 0.5:g} min  N={N}')
        for fam in ['oracle', 'last', 'ewma', 'ridge_self', 'ridge_nb', 'ridge_rand', 'lstm_self', 'lstm_nb', 'lstm_rand',
                    'oracle_shuf', 'last_shuf', 'ewma_shuf', 'ridge_nb_shuf', 'lstm_nb_shuf']:
            if fam in m: lines.append(f'  {fam:15s} {m[fam]:7.2f}')
        for a, b in (('lstm_nb', 'lstm_self'), ('lstm_nb', 'lstm_rand'), ('lstm_nb', 'ewma'), ('lstm_nb_shuf', 'ewma_shuf')):
            if a in m and b in m:
                pa = g[g.family == a].groupby('scenario').saving_rw.mean(); pb = g[g.family == b].groupby('scenario').saving_rw.mean()
                dd = (pa - pb).dropna() * 100; lines.append(f'  {a} - {b}: {dd.mean():+.2f} pt, better in {(dd > 0).sum()}/{len(dd)} scenarios')
    (OUT / 'ABLATION_SUMMARY.txt').write_text('\n'.join(lines), encoding='utf-8'); print('\n'.join(lines))

if __name__ == '__main__':
    say(f'=== exploratory ablation start, device {dev} ===')
    try:
        run_combo('v1', 'scenarios', 20, smoke=True); say('smoke test PASSED')
    except Exception as e:
        import traceback; traceback.print_exc(); say(f'SMOKE TEST FAILED: {type(e).__name__}: {e}'); sys.exit(1)
    T0 = time.time()
    for wl, data, H in COMBOS:
        say(f'--- {wl} lead {H * 0.5:g} min ---'); run_combo(wl, data, H)
    summarise(); say(f'=== all done in {(time.time() - T0) / 60:.0f} min; see results/ABLATION_SUMMARY.txt ===')
