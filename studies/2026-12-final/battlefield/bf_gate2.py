"""Battlefield gate, pre-registered protocol RULES_CN.md sections 6 and 7.
Scenarios 0-39 train, 40-49 validation (hyper-parameter choice only), 50-59 evaluation.
Lead time H: the decision is taken with data up to window t-H and the replica serves window t.
Cell -> node by crc32 % N; N in {3, 16, 32}; k = max(1, N//2) replicas per window.
Saturated-node model: window time = busiest node's GETs.
Usage: python bf_gate2.py [--data scenarios|scenarios_v2] [--val-only] [--no-lstm] [--leads 1,5,10,20]
v2 of the runner: adds write-aware scoring (columns *_rw) and exports N=16 evaluation decisions.
"""
import sys, time, zlib, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent; LOG = HERE.parent / 'logs'; LOG.mkdir(exist_ok=True)
G, L = 16, 8; TRAIN, VAL, EVAL = range(0, 40), range(40, 50), range(50, 60); NS = (3, 16, 32)
VAL_ONLY = '--val-only' in sys.argv
DATA_DIR = sys.argv[sys.argv.index('--data') + 1] if '--data' in sys.argv else 'scenarios'
LEADS = [1, 5, 10, 20]
if '--leads' in sys.argv: LEADS = [int(x) for x in sys.argv[sys.argv.index('--leads') + 1].split(',')]
try:
    import torch, torch.nn as nn; HAVE_TORCH = '--no-lstm' not in sys.argv
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
except ImportError:
    HAVE_TORCH = False
stamp = DATA_DIR + '_' + time.strftime('%Y%m%d-%H%M%S'); lines = []
def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); lines.append(s)
    (LOG / f'bf_gate2_{stamp}.log').write_text('\n'.join(lines), encoding='utf-8')
_cache = {}
def load_both(s):
    if s not in _cache:
        z = np.load(HERE / DATA_DIR / f'scenario_{s:03d}.npz'); _cache[s] = (z['gets'].astype(np.float64), z['puts'].astype(np.float64))
    return _cache[s]
def load(s): return load_both(s)[0]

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
    return np.concatenate([R[..., None], Rp[:, NB]], axis=-1)                # T x 256 x 9
def first_target(H): return L + H - 1                                          # earliest t with a full input window
def xy(Gt, H, stride=1):
    F = features(Gt); Y = relog(Gt); ts = range(first_target(H), len(Gt), stride)
    X = np.stack([F[t - H - L + 1:t - H + 1].transpose(1, 0, 2) for t in ts])   # n x 256 x L x 9
    return X.reshape(-1, L, 9).astype(np.float32), np.stack([Y[t] for t in ts]).reshape(-1).astype(np.float32)
def node_map(N): return np.array([zlib.crc32(str(c).encode()) % N for c in range(G * G)])

def predictions(Gt, H, alpha, ridge, net):
    T = len(Gt); t0 = first_target(H); out = {'oracle': Gt}
    last = np.zeros_like(Gt); last[H:] = Gt[:-H]; out['last'] = last
    rw = np.zeros_like(Gt); rw[H + 1:] = np.maximum(0, Gt[1:-H] + H * (Gt[1:-H] - Gt[:-H - 1])); out['recent_window'] = rw
    e = np.zeros_like(Gt); acc = Gt[0].copy(); sm = np.zeros_like(Gt)
    for t in range(T): acc = alpha * Gt[t] + (1 - alpha) * acc if t else acc; sm[t] = acc
    e[H:] = sm[:-H]; out['ewma'] = e
    F = features(Gt)
    X = np.stack([F[t - H - L + 1:t - H + 1].transpose(1, 0, 2).reshape(G * G, -1) for t in range(t0, T)])
    rp = np.zeros_like(Gt); rp[t0:] = (np.c_[X.reshape(-1, X.shape[-1]), np.ones(X.shape[0] * X.shape[1])] @ ridge).reshape(T - t0, G * G)
    out['ridge_nb'] = rp
    if net is not None:
        x = torch.tensor(X.reshape(-1, L, 9), dtype=torch.float32, device=dev)
        with torch.no_grad(): p = torch.cat([net(x[i:i + 65536]) for i in range(0, len(x), 65536)]).cpu().numpy()
        lp = np.zeros_like(Gt); lp[t0:] = p.reshape(T - t0, G * G); out['lstm'] = lp
    return out

def gate(scen, N, H, alpha, ridge, net, names=None, export=None):
    nm = node_map(N); k = max(1, N // 2); rows = []; start = first_target(max(LEADS))
    for s in scen:
        Gt, Pt = load_both(s); P = predictions(Gt, H, alpha, ridge, net)
        if names: P = {n: P[n] for n in names}
        tot = {n: 0.0 for n in P}; tot_rw = {n: 0.0 for n in P}; none = 0.0; none_rw = 0.0
        if export is not None: export.setdefault('scenario', []).append(s)
        for t in range(start, len(Gt)):
            NC = np.bincount(nm, weights=Gt[t], minlength=N); none += NC.max()
            NW = np.bincount(nm, weights=Gt[t] + Pt[t], minlength=N); none_rw += NW.max()
            for n, p in P.items():
                chosen = np.argsort(p[t])[::-1][:k]; c2 = NC.copy(); c3 = NW.copy()
                for b in chosen:
                    hn = nm[b]; mv = Gt[t, b] / 2
                    c2[hn] -= mv; c2[np.argmin(np.where(np.arange(N) == hn, np.inf, c2))] += mv
                    tg = np.argmin(np.where(np.arange(N) == hn, np.inf, c3)); c3[hn] -= mv; c3[tg] += mv + Pt[t, b]
                tot[n] += c2.max(); tot_rw[n] += c3.max()
                if export is not None: export.setdefault(n, []).append(chosen.astype(np.int16))
        rows.append({'scenario': s, 'N': N, 'lead': H, **{n: 1 - v / none for n, v in tot.items()},
                     **{n + '_rw': 1 - v / none_rw for n, v in tot_rw.items()}})
    return pd.DataFrame(rows)

class Net(nn.Module if HAVE_TORCH else object):
    def __init__(s, h, layers): super().__init__(); s.l = nn.LSTM(9, h, num_layers=layers, batch_first=True); s.o = nn.Linear(h, 1)
    def forward(s, x): o, _ = s.l(x); return s.o(o[:, -1]).squeeze(-1)

T0 = time.time(); say('pre-registered protocol: RULES_CN.md sections 6-7; leads', LEADS, '; evaluation opened:', not VAL_ONLY)
all_rows = []
for H in LEADS:
    say(f'\n################ lead time H = {H} windows ({H * 0.5:g} min) ################')
    XtX = 0; XtY = 0
    for s in TRAIN:
        X, Y = xy(load(s), H); A = np.c_[X.reshape(len(X), -1), np.ones(len(X))]; XtX = XtX + A.T @ A; XtY = XtY + A.T @ Y
    ridge = np.linalg.solve(XtX + 1.0 * np.eye(len(XtY)), XtY)
    alpha = max([0.1, 0.2, 0.3, 0.5, 0.7, 0.9], key=lambda a: gate(VAL, 16, H, a, ridge, None, ['ewma'])['ewma'].mean())
    say('EWMA alpha chosen on validation (N=16):', alpha)
    net = None
    if HAVE_TORCH:
        Xtr, Ytr = map(np.concatenate, zip(*[xy(load(s), H, stride=2) for s in TRAIN]))
        Xva, Yva = map(np.concatenate, zip(*[xy(load(s), H, stride=4) for s in VAL]))
        xt, yt = torch.tensor(Xtr, device=dev), torch.tensor(Ytr, device=dev)
        xv, yv = torch.tensor(Xva, device=dev), torch.tensor(Yva, device=dev)
        say(f'LSTM training samples {len(Xtr)}, validation samples {len(Xva)}, device {dev}')
        cands = []
        for h, layers, ep, wh in [(32, 1, 12, 0.0), (64, 1, 12, 0.5), (64, 2, 15, 0.5)]:
            torch.manual_seed(7); m = Net(h, layers).to(dev); opt = torch.optim.Adam(m.parameters(), 1e-3); t1 = time.time()
            best, state = 1e9, None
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
                print(f'    epoch {e + 1}/{ep} val_loss {vl:.4f} ({time.time() - t1:.0f}s)', flush=True)
            m.load_state_dict(state); m.eval()
            vg = gate(VAL, 16, H, alpha, ridge, m, ['lstm'])['lstm'].mean()
            say(f'  LSTM hidden={h} layers={layers} epochs={ep} hot_weight={wh}: val_loss={best:.4f} val_gate(N=16)={vg:.4f} ({time.time() - t1:.0f}s)')
            cands.append((vg, m))
        net = max(cands, key=lambda c: c[0])[1]
        del xt, yt, xv, yv; torch.cuda.empty_cache() if dev == 'cuda' else None
    cols = ['oracle', 'last', 'recent_window', 'ewma', 'ridge_nb'] + (['lstm'] if net is not None else [])
    for name, scen in (('VALIDATION', VAL),) + ((('EVALUATION', EVAL),) if not VAL_ONLY else ()):
        for N in NS:
            ex = {} if (name == 'EVALUATION' and N == 16) else None
            r = gate(scen, N, H, alpha, ridge, net, export=ex); r['split'] = name; all_rows.append(r)
            for suffix, label in (('', 'reads only'), ('_rw', 'reads+writes')):
                m = r[[c + suffix for c in cols]].mean()
                say(f'{name:10s} N={N:2d} [{label}]: ' + '  '.join(f'{c} {m[c + suffix]:.4f}' for c in cols))
                if net is not None:
                    for ref in ('ewma', 'ridge_nb'):
                        d = r['lstm' + suffix] - r[ref + suffix]; say(f'{"":10s}       LSTM - {ref}: {d.mean():+.4f} (better in {(d > 0).sum()}/{len(d)} scenarios)')
            if ex is not None:
                per = len(ex['scenario'])
                np.savez_compressed(LOG / f'decisions_{DATA_DIR}_H{H}_N16.npz', scenarios=np.array(ex['scenario']), start=first_target(max(LEADS)),
                                    **{n: np.stack(v).reshape(per, -1, max(1, 16 // 2)) for n, v in ex.items() if n != 'scenario'})
    pd.concat(all_rows).to_csv(LOG / f'bf_gate2_{stamp}.csv', index=False)
say('\ndone in', round(time.time() - T0), 's;', 'LSTM included' if HAVE_TORCH else 'no PyTorch: LSTM skipped')
