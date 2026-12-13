"""Wikipedia hourly gate. Window = 1 hour; replicas re-planned every hour.
Saturated-node model (window time = busiest node's reads), k = N/2 replicas per hour,
chosen from forecasts that use ONLY past hours. Time split: train days 1-8,
validation days 10-11, evaluation days 12-14 (evaluation hours never used for fitting).
Bucket layouts: 4 independent hash seeds (same pages, different key->bucket maps).
Predictors: oracle (not deployable), last hour, recent-window, EWMA (alpha tuned on val),
same-hour-yesterday, ridge AR (24 lags + hour-of-day), LSTM (if PyTorch is available).
"""
import time, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent; LOG = HERE.parent / 'logs'; LOG.mkdir(exist_ok=True)
L = 24; TRAIN, VAL, EVAL = range(1, 9), range(10, 12), range(12, 15)
try:
    import torch, torch.nn as nn; HAVE_TORCH = True; dev = 'cuda' if torch.cuda.is_available() else 'cpu'
except ImportError:
    HAVE_TORCH = False
lines = []
def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); lines.append(s)

def hours_of(days): return [ (d - 1) * 24 + h for d in days for h in range(24)]
def usable(C, t):  # target hour t and its L-hour history must all exist
    return t >= L + 1 and not np.isnan(C[t - L - 1:t + 1]).any()
def rel(C):  # demand relative to mean bucket in that hour
    return C / C.mean(axis=-1, keepdims=True)
def hod_feats(t):
    a = 2 * np.pi * ((t % 24) / 24); return np.sin(a), np.cos(a)

def predictors(C, R, ridge, net, alpha):
    """Return dict name -> function(t) giving a forecast vector for hour t (uses < t only)."""
    def ewma(t):
        e = None
        for s in range(t - L - 1, t):
            e = C[s].copy() if e is None else alpha * C[s] + (1 - alpha) * e
        return e
    P = {
        'oracle': lambda t: C[t],
        'last': lambda t: C[t - 1],
        'recent_window': lambda t: np.maximum(0, 2 * C[t - 1] - C[t - 2]),
        'ewma': ewma,
        'yesterday': lambda t: C[t - 24],
        'ridge_ar': lambda t: np.c_[np.log1p(R[t - L:t]).T, np.tile(hod_feats(t), (R.shape[1], 1)), np.ones(R.shape[1])] @ ridge,
    }
    if net is not None:
        def lstm(t):
            x = np.log1p(R[t - L:t]).T[..., None]
            s, c = zip(*[hod_feats(u) for u in range(t - L, t)])
            x = np.concatenate([x, np.broadcast_to(np.array([s, c]).T, (R.shape[1], L, 2))], axis=-1)
            with torch.no_grad(): return net(torch.tensor(x, dtype=torch.float32, device=dev)).cpu().numpy()
        P['lstm'] = lstm
    return P

def gate(Cs, hours, N, ridge, net, alpha):
    k = N // 2; res = []
    for si, C in enumerate(Cs):
        B = C.shape[1]; R = rel(C); node_of = np.arange(B) % N
        P = predictors(C, R, ridge, net, alpha); tot = {n: 0.0 for n in P}; none = 0.0; used = 0
        for t in hours:
            if not usable(C, t): continue
            used += 1; NC = np.bincount(node_of, weights=C[t], minlength=N); none += NC.max()
            for n, f in P.items():
                c2 = NC.copy()
                for b in np.argsort(f(t))[::-1][:k]:
                    hn = b % N; mv = C[t, b] / 2; c2[hn] -= mv
                    tg = np.argmin(np.where(np.arange(N) == hn, np.inf, c2)); c2[tg] += mv
                tot[n] += c2.max()
        res.append({'seed': si, 'N': N, 'hours': used, **{n: 1 - v / none for n, v in tot.items()}})
    return pd.DataFrame(res)

def build_xy(Cs, hours):
    X, Y = [], []
    for C in Cs:
        R = np.log1p(rel(C))
        for t in hours:
            if not usable(C, t): continue
            s, c = zip(*[hod_feats(u) for u in range(t - L, t)])
            x = np.concatenate([R[t - L:t].T[..., None], np.broadcast_to(np.array([s, c]).T, (C.shape[1], L, 2))], axis=-1)
            X.append(x); Y.append(R[t])
    return np.concatenate(X).astype(np.float32), np.concatenate(Y).astype(np.float32)

t0 = time.time()
for B, N in ((256, 16), (512, 32)):
    d = np.load(HERE / f'wiki_buckets_B{B}.npz'); Cs = list(d['counts'])
    say(f'\n##### B={B}, N={N}, available days:', [int(x) for x, ok in zip(d['days'], ~np.isnan(Cs[0][::24, 0])) if ok])
    # ridge AR on log1p relative demand + hour-of-day (training days only)
    Xtr, Ytr = build_xy(Cs, hours_of(TRAIN))
    A = np.c_[Xtr[:, :, 0], Xtr[:, -1, 1:] * 0 + np.array([0, 0]), np.ones(len(Xtr))]  # placeholder replaced below
    # use the TARGET hour's hour-of-day (known in advance), not the last input hour's
    A = []; Yr = []
    for C in Cs:
        R = rel(C)
        for t in hours_of(TRAIN):
            if not usable(C, t): continue
            A.append(np.c_[np.log1p(R[t - L:t]).T, np.tile(hod_feats(t), (B, 1)), np.ones(B)]); Yr.append(R[t])
    A = np.concatenate(A); Yr = np.concatenate(Yr)
    ridge = np.linalg.solve(A.T @ A + 1.0 * np.eye(A.shape[1]), A.T @ Yr)   # predicts relative demand (ranking only)
    alpha = max([0.1, 0.2, 0.3, 0.5, 0.7], key=lambda a: gate(Cs, hours_of(VAL), N, ridge, None, a)['ewma'].mean())
    say('EWMA alpha chosen on validation:', alpha)
    net = None
    if HAVE_TORCH:
        Xva, Yva = build_xy(Cs, hours_of(VAL))
        class Net(nn.Module):
            def __init__(s, h): super().__init__(); s.l = nn.LSTM(3, h, batch_first=True); s.o = nn.Linear(h, 1)
            def forward(s, x): o, _ = s.l(x); return s.o(o[:, -1]).squeeze(-1)
        best = None
        for h, ep, wh in [(32, 30, 0.0), (32, 30, 0.5), (64, 40, 0.5)]:
            torch.manual_seed(7); m = Net(h).to(dev); opt = torch.optim.Adam(m.parameters(), 1e-3)
            xt, yt = torch.tensor(Xtr, device=dev), torch.tensor(Ytr, device=dev)
            bl, bs = 1e9, None
            for e in range(ep):
                m.train(); perm = torch.randperm(len(xt), device=dev)
                for i in range(0, len(xt), 2048):
                    j = perm[i:i + 2048]; p = m(xt[j]); y = yt[j]; w = 1 + wh * torch.expm1(y)
                    loss = (w * (p - y) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
                m.eval()
                with torch.no_grad():
                    pv = m(torch.tensor(Xva, device=dev)); yv = torch.tensor(Yva, device=dev)
                    vl = ((1 + wh * torch.expm1(yv)) * (pv - yv) ** 2).mean().item()
                if vl < bl: bl, bs = vl, {k: v.clone() for k, v in m.state_dict().items()}
            m.load_state_dict(bs); m.eval()
            v = gate(Cs, hours_of(VAL), N, ridge, m, alpha)['lstm'].mean()
            say(f'LSTM h={h} ep={ep} hotw={wh}: val_loss={bl:.4f} val_gate={v:.4f}')
            if best is None or v > best[0]: best = (v, m)
        net = best[1]
    for name, days in (('VALIDATION', VAL), ('EVALUATION', EVAL)):
        r = gate(Cs, hours_of(days), N, ridge, net, alpha); r.to_csv(LOG / f'wiki_gate_{name.lower()}_N{N}.csv', index=False)
        cols = [c for c in ['oracle', 'last', 'recent_window', 'ewma', 'yesterday', 'ridge_ar', 'lstm'] if c in r]
        say(f'--- {name} (days {list(days)}), mean over 4 hash layouts, hours used per layout: {int(r.hours.mean())}')
        say(r[cols].mean().round(4).to_string())
        if 'lstm' in r: say('LSTM - EWMA per layout:', (r.lstm - r.ewma).round(4).tolist(), ' LSTM - ridge:', (r.lstm - r.ridge_ar).round(4).tolist())
(LOG / f'wiki_gate_{time.strftime("%Y%m%d-%H%M%S")}.log').write_text('\n'.join(lines), encoding='utf-8')
say('done in', round(time.time() - t0), 's', '(LSTM included)' if HAVE_TORCH else '(no PyTorch: LSTM skipped)')
