"""Battlefield gate for the v4 workload. Pre-registered protocol: PROTOCOL_V4_CN.md (same rules as RULES_CN.md sections 6-7).
Scenarios 0-39 train, 40-49 validation (choices only), 50-59 evaluation.  Lead H: decide with data up to window t-H, replica serves window t.
Cell -> node by crc32 % N, N in {3, 16, 32}; k = max(1, N//2) replicas per window; saturated-node model.
Primary metric: reads+writes (columns *_rw); reads-only reported as secondary.
Compared with bf_gate2: identical decision and scoring rules, but scoring is vectorised over windows, features are built in chunks,
predictions are computed once per (scenario, H), LSTM training windows are subsampled (stride 30 -> ~3 M samples, as in v1),
results are saved after every H and finished H are skipped on restart.
Usage: python bf_gate4.py --data scenarios_v4 [--smoke] [--no-lstm] [--leads 1,5,10,20] [--force]"""
import sys, time, zlib, json, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent; LOG = HERE.parent / 'logs'; LOG.mkdir(exist_ok=True)
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
DATA_DIR = arg('--data', 'scenarios_v4'); SMOKE = '--smoke' in sys.argv; FORCE = '--force' in sys.argv
G, L = 16, 8; NS = (3, 16, 32)
TRAIN, VAL, EVAL = list(range(0, 40)), list(range(40, 50)), list(range(50, 60))
LEADS = [int(x) for x in arg('--leads', '1,5,10,20,60,120').split(',')]
def STEP(H): return 1 if H <= 20 else 15          # H >= 60: inputs are 8 steps of 7.5-min averages (60 min of history)
TR_STRIDE, VA_STRIDE = 30, 60
CONFIGS = [(32, 1, 12, 0.0), (64, 1, 12, 0.5), (64, 2, 15, 0.5)]                 # hidden, layers, epochs, hot_weight (as v1)
TMAX = None
if SMOKE:                                    # pipeline self-test: train/validation scenarios only, short, 1 epoch; evaluation never touched
    TRAIN, VAL, EVAL = [0, 1], [40], []; LEADS = [20, 120]; NS = (3, 16); TMAX = 1500; TR_STRIDE, VA_STRIDE = 10, 20
    CONFIGS = [(32, 1, 1, 0.0), (64, 2, 1, 0.5)]
try:
    import torch, torch.nn as nn; HAVE_TORCH = '--no-lstm' not in sys.argv
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
except ImportError:
    HAVE_TORCH = False; dev = 'none'
tag = DATA_DIR + ('_smoke' if SMOKE else ''); stamp = tag + '_' + time.strftime('%Y%m%d-%H%M%S'); lines = []
def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); lines.append(s)
    (LOG / f'bf_gate4_{stamp}.log').write_text('\n'.join(lines), encoding='utf-8')
_cache = {}
def load_both(s):
    if s not in _cache:
        z = np.load(HERE / DATA_DIR / f'scenario_{s:03d}.npz'); g, p = z['gets'].astype(np.float32), z['puts'].astype(np.float32)
        _cache[s] = (g[:TMAX], p[:TMAX]) if TMAX else (g, p)
    g, p = _cache[s]; return g.astype(np.float64), p.astype(np.float64)

NB = np.full((G * G, 8), -1)
for c in range(G * G):
    x, y = divmod(c, G); j = 0
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == dy == 0: continue
            if 0 <= x + dx < G and 0 <= y + dy < G: NB[c, j] = (x + dx) * G + y + dy
            j += 1
def relog(Gt): return np.log1p(Gt / np.maximum(Gt.mean(1, keepdims=True), 1e-9))
def features(Gt):
    R = relog(Gt); Rp = np.concatenate([R, np.zeros((len(R), 1))], axis=1)
    return np.concatenate([R[..., None], Rp[:, NB]], axis=-1).astype(np.float32)   # T x 256 x 9
def feat_H(Gt, H):
    st = STEP(H)
    if st == 1: return features(Gt)
    c = np.cumsum(np.r_[np.zeros((1, Gt.shape[1])), Gt], axis=0); Gs = Gt.copy()
    Gs[st - 1:] = (c[st:] - c[:-st]) / st                                     # causal mean of the last st windows
    return features(Gs)
def first_target(H): return H + (L - 1) * STEP(H) + STEP(H) - 1
def windows_X(F, ts, H):                                                        # len(ts) x 256 x L x 9, same layout as bf_gate2
    st = STEP(H); return np.stack([F[t - H - (L - 1) * st:t - H + 1:st].transpose(1, 0, 2) for t in ts])
def xy(Gt, H, stride, offset=0):
    F = feat_H(Gt, H); Y = relog(Gt).astype(np.float32); ts = range(first_target(H) + offset, len(Gt), stride)
    return windows_X(F, ts, H).reshape(-1, L, 9), np.stack([Y[t] for t in ts]).reshape(-1)
def node_map(N): return np.array([zlib.crc32(str(c).encode()) % N for c in range(G * G)])

def ewma_pred(Gt, H, alpha):
    sm = np.empty_like(Gt); acc = Gt[0].copy()
    for t in range(len(Gt)):
        if t: acc = alpha * Gt[t] + (1 - alpha) * acc
        sm[t] = acc
    e = np.zeros_like(Gt); e[H:] = sm[:-H]; return e
def predictions(Gt, H, alpha, ridge, net, only=None):
    T = len(Gt); t0 = first_target(H); out = {}
    want = lambda n: only is None or n in only
    if want('oracle'): out['oracle'] = Gt
    if want('last'): last = np.zeros_like(Gt); last[H:] = Gt[:-H]; out['last'] = last
    if want('recent_window'):
        rw = np.zeros_like(Gt); rw[H + 1:] = np.maximum(0, Gt[1:-H] + H * (Gt[1:-H] - Gt[:-H - 1])); out['recent_window'] = rw
    if want('ewma'): out['ewma'] = ewma_pred(Gt, H, alpha)
    if want('ridge_nb') or (want('lstm') and net is not None):
        F = feat_H(Gt, H)
    if want('ridge_nb'):
        w = ridge[:-1].reshape(L, 9); rp = np.zeros_like(Gt); n = T - t0
        acc = np.full((n, G * G), ridge[-1])
        st = STEP(H)
        for l in range(L): b0 = t0 - H - (L - 1 - l) * st; acc += F[b0:b0 + n].astype(np.float64) @ w[l]
        rp[t0:] = acc; out['ridge_nb'] = rp
    if want('lstm') and net is not None:
        lp = np.zeros_like(Gt)
        with torch.no_grad():
            for a in range(t0, T, 256):
                ts = range(a, min(T, a + 256)); x = torch.tensor(windows_X(F, ts, H).reshape(-1, L, 9), device=dev)
                lp[a:a + len(ts)] = net(x).float().cpu().numpy().reshape(len(ts), G * G)
        out['lstm'] = lp
    return out

def score(Gt, Pt, pred, N, start):
    """Vectorised over windows; identical to bf_gate2 (greedy, chosen buckets in descending predicted order)."""
    nm = node_map(N); k = max(1, N // 2); T = len(Gt); ts = np.arange(start, T); n = len(ts)
    onehot = np.zeros((G * G, N)); onehot[np.arange(G * G), nm] = 1
    NC = Gt[ts] @ onehot; NW = (Gt[ts] + Pt[ts]) @ onehot
    none, none_rw = NC.max(1).sum(), NW.max(1).sum()
    chosen = np.argsort(pred[ts], axis=1, kind='quicksort')[:, ::-1][:, :k]
    c2, c3 = NC.copy(), NW.copy(); r = np.arange(n)
    for j in range(k):
        b = chosen[:, j]; hn = nm[b]; mv = Gt[ts, b] / 2; wb = Pt[ts, b]
        c2[r, hn] -= mv; m2 = c2.copy(); m2[r, hn] = np.inf; tg = m2.argmin(1); c2[r, tg] += mv
        m3 = c3.copy(); m3[r, hn] = np.inf; tg3 = m3.argmin(1); c3[r, hn] -= mv; c3[r, tg3] += mv + wb
    return 1 - c2.max(1).sum() / none, 1 - c3.max(1).sum() / none_rw, chosen.astype(np.int16)

def gate(scen, H, alpha, ridge, net, Ns, names=None, export=None, split=''):
    rows = []; start = max(first_target(h) for h in LEADS)
    for s in scen:
        Gt, Pt = load_both(s); P = predictions(Gt, H, alpha, ridge, net, names)
        for N in Ns:
            row = {'split': split, 'scenario': s, 'N': N, 'lead': H}
            for n, p in P.items():
                a, b, ch = score(Gt, Pt, p, N, start); row[n] = a; row[n + '_rw'] = b
                if export is not None and N == 16: export.setdefault(n, []).append(ch)
            rows.append(row)
        if export is not None: export.setdefault('scenario', []).append(s)
    return pd.DataFrame(rows)

if HAVE_TORCH:
    class Net(nn.Module):
        def __init__(s, h, layers): super().__init__(); s.l = nn.LSTM(9, h, num_layers=layers, batch_first=True); s.o = nn.Linear(h, 1)
        def forward(s, x): o, _ = s.l(x); return s.o(o[:, -1]).squeeze(-1)

def verdict(r, suffix):
    out = []
    for ref in ('ewma', 'ridge_nb'):
        d = r['lstm' + suffix] - r[ref + suffix]; out.append((ref, d.mean(), int((d > 0).sum()), len(d)))
    ok = all(m > 0 and w > n / 2 for _, m, w, n in out)
    return ok, out

T0 = time.time()
say(f'bf_gate4  data={DATA_DIR}  smoke={SMOKE}  leads={LEADS}  N={NS}  torch={HAVE_TORCH} device={dev}  evaluation opened: {bool(EVAL)}')
say('pre-registered protocol: PROTOCOL_V4_CN.md; primary metric reads+writes (*_rw)')
missing = [s for s in TRAIN + VAL + EVAL if not (HERE / DATA_DIR / f'scenario_{s:03d}.npz').exists()]
if missing: say('MISSING scenario files:', missing); sys.exit(1)
summary = []
for H in LEADS:
    out_csv = LOG / f'bf_gate4_{tag}_H{H}.csv'
    if out_csv.exists() and not FORCE and not SMOKE:
        say(f'\nH={H}: already finished ({out_csv.name}), skipped'); summary.append(pd.read_csv(out_csv)); continue
    t_h = time.time(); say(f'\n################ lead time H = {H} windows ({H * 0.5:g} min); input = {L} steps of {STEP(H)} window(s) ################')
    XtX = 0; XtY = 0
    for s in TRAIN:
        Gt = load_both(s)[0]; F = feat_H(Gt, H); Y = relog(Gt); t0 = first_target(H)
        for a in range(t0, len(Gt), 500):
            ts = range(a, min(len(Gt), a + 500)); X = windows_X(F, ts, H).reshape(len(ts) * G * G, -1).astype(np.float64)
            A = np.c_[X, np.ones(len(X))]; XtX = XtX + A.T @ A; XtY = XtY + A.T @ Y[a:a + len(ts)].reshape(-1)
    ridge = np.linalg.solve(XtX + 1.0 * np.eye(len(XtY)), XtY)
    alpha = max([0.1, 0.2, 0.3, 0.5, 0.7, 0.9], key=lambda a: gate(VAL, H, a, ridge, None, (16,), ['ewma'])['ewma'].mean())
    say(f'ridge_nb fitted on all training windows; EWMA alpha chosen on validation (N=16): {alpha}  ({time.time() - t_h:.0f}s)')
    net = None
    if HAVE_TORCH:
        Xtr, Ytr = map(np.concatenate, zip(*[xy(load_both(s)[0], H, TR_STRIDE, offset=(7 * s) % TR_STRIDE) for s in TRAIN]))
        Xva, Yva = map(np.concatenate, zip(*[xy(load_both(s)[0], H, VA_STRIDE) for s in VAL]))
        xt, yt = torch.tensor(Xtr, device=dev), torch.tensor(Ytr, device=dev); xv, yv = torch.tensor(Xva, device=dev), torch.tensor(Yva, device=dev)
        del Xtr, Xva
        say(f'LSTM training samples {len(yt)}, validation samples {len(yv)}, device {dev}')
        cands = []
        for h, layers, ep, wh in CONFIGS:
            torch.manual_seed(7); m = Net(h, layers).to(dev); opt = torch.optim.Adam(m.parameters(), 1e-3); t1 = time.time(); best, state = 1e9, None
            for e in range(ep):
                m.train(); perm = torch.randperm(len(xt), device=dev)
                for i in range(0, len(xt), 8192):
                    j = perm[i:i + 8192]; y = yt[j]; w = 1 + wh * torch.expm1(y)
                    loss = (w * (m(xt[j]) - y) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
                m.eval()
                with torch.no_grad():
                    pv = torch.cat([m(xv[i:i + 65536]) for i in range(0, len(xv), 65536)])
                    vl = ((1 + wh * torch.expm1(yv)) * (pv - yv) ** 2).mean().item()
                if vl < best: best, state = vl, {k: v.clone() for k, v in m.state_dict().items()}
                print(f'    H={H} hidden={h} layers={layers} epoch {e + 1}/{ep} val_loss {vl:.4f} ({time.time() - t1:.0f}s)', flush=True)
            m.load_state_dict(state); m.eval()
            vg = gate(VAL, H, alpha, ridge, m, (16,), ['lstm'])['lstm_rw'].mean()
            say(f'  LSTM hidden={h} layers={layers} epochs={ep} hot_weight={wh}: val_loss={best:.4f} val_gate_rw(N=16)={vg:.4f} ({time.time() - t1:.0f}s)')
            cands.append((vg, m, (h, layers)))
        vg, net, cfg = max(cands, key=lambda c: c[0]); say(f'  selected on validation: hidden={cfg[0]} layers={cfg[1]}')
        del xt, yt, xv, yv
        if dev == 'cuda': torch.cuda.empty_cache()
    cols = ['oracle', 'last', 'recent_window', 'ewma', 'ridge_nb'] + (['lstm'] if net is not None else [])
    res = []
    for name, scen in (('VALIDATION', VAL), ('EVALUATION', EVAL)):
        if not scen: continue
        ex = {} if name == 'EVALUATION' else None
        r = gate(scen, H, alpha, ridge, net, NS, export=ex, split=name); r['alpha'] = alpha; res.append(r)
        for N in NS:
            rN = r[r.N == N]
            for suffix, label in (('_rw', 'reads+writes [primary]'), ('', 'reads only')):
                mm = rN[[c + suffix for c in cols]].mean()
                say(f'{name:10s} N={N:2d} {label:23s}: ' + '  '.join(f'{c} {mm[c + suffix]:.4f}' for c in cols))
                if net is not None:
                    ok, vs = verdict(rN, suffix)
                    say(f'{"":10s}       ' + '; '.join(f'LSTM - {ref}: {d:+.4f} (better in {w}/{n})' for ref, d, w, n in vs) + f'  -> criterion met: {ok}')
        if ex:
            np.savez_compressed(LOG / f'decisions_{tag}_H{H}_N16.npz', scenarios=np.array(ex['scenario']), start=max(first_target(h) for h in LEADS),
                                **{n: np.stack(v) for n, v in ex.items() if n != 'scenario'})
    rH = pd.concat(res); summary.append(rH)
    if not SMOKE: rH.to_csv(out_csv, index=False)
    say(f'H={H} finished in {time.time() - t_h:.0f}s')
allr = pd.concat(summary); allr.to_csv(LOG / f'bf_gate4_{stamp}_all.csv', index=False)
if SMOKE:
    ok = HAVE_TORCH and 'lstm' in allr.columns and np.isfinite(allr.select_dtypes('number').values).all()
    say('\nSMOKE TEST ' + ('PASSED' if ok else 'FAILED (no LSTM column or non-finite values)') + f' in {time.time() - T0:.0f}s')
else:
    say(f'\ndone in {time.time() - T0:.0f}s')
