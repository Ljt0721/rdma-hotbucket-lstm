"""Alibaba block-trace gate, pre-registered in PROTOCOL_CN.md.
5-minute windows, 24 days (288 windows/day). Train days 1-14, validation 15-18, evaluation 19-24.
Write-aware saturated-node model: node load = reads + writes; replicating bucket b to node j moves
half of b's reads to j and adds all of b's writes to j. k = N/2 replicas per window, chosen by
predicted reads; target = least-loaded other node. Lead H: decide with data up to t-H.
Usage: python ali_gate.py [--val-only] [--no-lstm] [--leads 1,3,6,12]
"""
import sys, time, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent; LOG = HERE.parent / 'logs'; LOG.mkdir(exist_ok=True)
D, L = 288, 12
TRAIN, VAL, EVAL = range(1, 15), range(15, 19), range(19, 25)
VAL_ONLY = '--val-only' in sys.argv
LEADS = [1, 3, 6, 12]
if '--leads' in sys.argv: LEADS = [int(x) for x in sys.argv[sys.argv.index('--leads') + 1].split(',')]
try:
    import torch, torch.nn as nn; HAVE_TORCH = '--no-lstm' not in sys.argv
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
except ImportError:
    HAVE_TORCH = False
stamp = time.strftime('%Y%m%d-%H%M%S'); lines = []
def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); lines.append(s)
    (LOG / f'ali_gate_{stamp}.log').write_text('\n'.join(lines), encoding='utf-8')
DATA = {B: np.load(HERE / f'buckets_B{B}.npz') for B in (256, 512)}
def series(B, s): return DATA[B]['R'][s].astype(np.float64), DATA[B]['W'][s].astype(np.float64)
def windows_of(days): return [w for d in days for w in range((d - 1) * D, d * D)]
def rel(X): return np.log1p(X / np.maximum(X.mean(1, keepdims=True), 1e-9))
def first_ok(H): return D + L + H          # need yesterday + L history

def feats(R, W, H, ts):
    """Sequence features (L steps x 3: reads, writes, yesterday reads at that step) and static
    features (yesterday reads at the target, hour-of-day and day-of-week of the target)."""
    rR, rW = rel(R), rel(W); B = R.shape[1]; seq, st = [], []
    for t in ts:
        steps = range(t - H - L + 1, t - H + 1)
        seq.append(np.stack([rR[steps], rW[steps], rR[[u - D for u in steps]]], -1).transpose(1, 0, 2))  # B x L x 3
        hod = 2 * np.pi * ((t % D) / D); dow = 2 * np.pi * (((t // D) + 2) % 7 / 7)   # 2020-01-01 was a Wednesday
        st.append(np.c_[rR[t - D], np.tile([np.sin(hod), np.cos(hod), np.sin(dow), np.cos(dow)], (B, 1))])
    return np.stack(seq).astype(np.float32), np.stack(st).astype(np.float32)   # n x B x L x 3, n x B x 5

def preds(R, W, H, ts, alpha, ridge, net):
    out = {'oracle': R[ts], 'last': R[[t - H for t in ts]],
           'recent_window': np.maximum(0, R[[t - H for t in ts]] + H * (R[[t - H for t in ts]] - R[[t - H - 1 for t in ts]])),
           'yesterday': R[[t - D for t in ts]]}
    sm = np.zeros_like(R); acc = R[0].copy()
    for t in range(len(R)): acc = alpha * R[t] + (1 - alpha) * acc; sm[t] = acc
    out['ewma'] = sm[[t - H for t in ts]]
    S, T = feats(R, W, H, ts); n, B = S.shape[:2]
    X = np.c_[S.reshape(n * B, -1), T.reshape(n * B, -1), np.ones(n * B)]
    out['ridge'] = (X @ ridge).reshape(n, B)
    if net is not None:
        with torch.no_grad():
            s_, t_ = torch.tensor(S.reshape(n * B, L, 3), device=dev), torch.tensor(T.reshape(n * B, 5), device=dev)
            out['lstm'] = torch.cat([net(s_[i:i + 65536], t_[i:i + 65536]) for i in range(0, n * B, 65536)]).cpu().numpy().reshape(n, B)
    return out

def gate(days, N, H, alpha, ridge, net, names=None):
    B = 16 * N; k = N // 2; rows = []
    ts = [t for t in windows_of(days) if t >= first_ok(max(LEADS))]
    for s in range(4):
        R, W = series(B, s); P = preds(R, W, H, ts, alpha, ridge, net)
        if names: P = {n: P[n] for n in names}
        tot = {n: 0.0 for n in P}; none = 0.0; nodes = np.arange(B) % N
        for i, t in enumerate(ts):
            NC = np.bincount(nodes, weights=R[t] + W[t], minlength=N); none += NC.max()
            for n, p in P.items():
                c2 = NC.copy()
                for b in np.argsort(p[i])[::-1][:k]:
                    hn = b % N; tg = np.argmin(np.where(np.arange(N) == hn, np.inf, c2))
                    c2[hn] -= R[t, b] / 2; c2[tg] += R[t, b] / 2 + W[t, b]
                tot[n] += c2.max()
        rows.append({'seed': s, 'N': N, 'lead': H, **{n: 1 - v / none for n, v in tot.items()}})
    return pd.DataFrame(rows)

if HAVE_TORCH:
    class Net(nn.Module):
        def __init__(s, h, layers):
            super().__init__(); s.l = nn.LSTM(3, h, num_layers=layers, batch_first=True); s.o = nn.Sequential(nn.Linear(h + 5, h), nn.ReLU(), nn.Linear(h, 1))
        def forward(s, x, st): o, _ = s.l(x); return s.o(torch.cat([o[:, -1], st], 1)).squeeze(-1)

def training_xy(days, H, stride):
    Xs, Xt, Y = [], [], []
    for s in range(4):
        R, W = series(256, s); ts = [t for t in windows_of(days) if t >= first_ok(H)][::stride]
        S, T = feats(R, W, H, ts); n, B = S.shape[:2]
        Xs.append(S.reshape(n * B, L, 3)); Xt.append(T.reshape(n * B, 5)); Y.append(rel(R)[ts].reshape(-1).astype(np.float32))
    return np.concatenate(Xs), np.concatenate(Xt), np.concatenate(Y)

T0 = time.time(); all_rows = []
say('pre-registered protocol: alibaba/PROTOCOL_CN.md; leads', LEADS, '; evaluation opened:', not VAL_ONLY)
for H in LEADS:
    say(f'\n######## lead H = {H} windows ({5 * H} min) ########')
    Xs, Xt, Y = training_xy(TRAIN, H, stride=2)
    A = np.c_[Xs.reshape(len(Xs), -1), Xt, np.ones(len(Xs))]
    ridge = np.linalg.solve(A.T @ A + 1.0 * np.eye(A.shape[1]), A.T @ Y); del A
    alpha = max([0.1, 0.3, 0.5, 0.7, 0.9], key=lambda a: gate(VAL, 16, H, a, ridge, None, ['ewma'])['ewma'].mean())
    say('EWMA alpha chosen on validation (N=16):', alpha)
    net = None
    if HAVE_TORCH:
        Vs, Vt, Vy = training_xy(VAL, H, stride=4)
        xs, xt_, yt = (torch.tensor(a, device=dev) for a in (Xs, Xt, Y)); vs, vt, vy = (torch.tensor(a, device=dev) for a in (Vs, Vt, Vy))
        say(f'LSTM training samples {len(Y)}, validation samples {len(Vy)}, device {dev}')
        cands = []
        for h, layers, ep in [(32, 1, 10), (64, 1, 12), (64, 2, 12)]:
            torch.manual_seed(7); m = Net(h, layers).to(dev); opt = torch.optim.Adam(m.parameters(), 1e-3); t1 = time.time(); best, state = 1e9, None
            for e in range(ep):
                m.train(); perm = torch.randperm(len(yt), device=dev)
                for i in range(0, len(yt), 8192):
                    j = perm[i:i + 8192]; loss = ((m(xs[j], xt_[j]) - yt[j]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
                m.eval()
                with torch.no_grad(): vl = torch.cat([(m(vs[i:i + 65536], vt[i:i + 65536]) - vy[i:i + 65536]) ** 2 for i in range(0, len(vy), 65536)]).mean().item()
                if vl < best: best, state = vl, {k_: v.clone() for k_, v in m.state_dict().items()}
                print(f'    epoch {e + 1}/{ep} val_loss {vl:.4f} ({time.time() - t1:.0f}s)', flush=True)
            m.load_state_dict(state); m.eval(); vg = gate(VAL, 16, H, alpha, ridge, m, ['lstm'])['lstm'].mean()
            say(f'  LSTM hidden={h} layers={layers}: val_loss={best:.4f} val_gate(N=16)={vg:.4f} ({time.time() - t1:.0f}s)'); cands.append((vg, m))
        net = max(cands, key=lambda c: c[0])[1]; del xs, xt_, yt, vs, vt, vy
    cols = ['oracle', 'last', 'recent_window', 'ewma', 'yesterday', 'ridge'] + (['lstm'] if net is not None else [])
    for name, days in (('VALIDATION', VAL),) + ((('EVALUATION', EVAL),) if not VAL_ONLY else ()):
        for N in (16, 32):
            r = gate(days, N, H, alpha, ridge, net); r['split'] = name; all_rows.append(r); m_ = r[cols].mean()
            say(f'{name:10s} N={N:2d}: ' + '  '.join(f'{c} {m_[c]:.4f}' for c in cols))
            if net is not None:
                for ref in ('ewma', 'yesterday', 'ridge'):
                    d = r.lstm - r[ref]; say(f'{"":10s}       LSTM - {ref}: {d.mean():+.4f} (better in {(d > 0).sum()}/{len(d)} hash layouts)')
    pd.concat(all_rows).to_csv(LOG / f'ali_gate_{stamp}.csv', index=False)
say('\ndone in', round(time.time() - T0), 's;', 'LSTM included' if HAVE_TORCH else 'no PyTorch: LSTM skipped')
