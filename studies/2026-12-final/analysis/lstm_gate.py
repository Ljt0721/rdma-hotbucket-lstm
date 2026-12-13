"""LSTM feasibility gate (development clusters only; the 15 held-out clusters are never read).

Saturated-node model: each window = 4096 GETs; window time = busiest node's GET load.
Each window we may add k = N/2 replicas (home keeps half of the bucket's reads, the
other half goes to the currently least-loaded other node). Buckets are chosen from a
forecast that uses ONLY past windows. Score = saving vs no replication.
Predictors: oracle (same window, not deployable), last, recent-window (2x last - prev),
EWMA (alpha tuned on validation), AR-ridge on last L windows, LSTM.
Split BY CLUSTER: train / validation / evaluation. Features are topology free
(bucket demand / mean bucket demand), so one model serves N=16 and N=32.
Optimistic: writes/invalidation and copy cost are ignored.
"""
import sys, zlib, time, json, numpy as np, pandas as pd, torch, torch.nn as nn
from pathlib import Path
HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / 'rdma-hotbucket-lstm/third_party/cache-trace/samples/2020Mar'
LOG = HERE.parent / 'logs'; LOG.mkdir(exist_ok=True)
HELD_OUT = {21,23,25,27,28,29,33,36,40,41,43,46,47,51,52}
W, L, ROWS, SEED = 4096, 8, 1_000_000, 7
torch.manual_seed(SEED); np.random.seed(SEED)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
log_lines = []
def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); log_lines.append(s)

# ---------- load bucket series ----------
t0 = time.time(); hashes = {}
for f in sorted(SRC.glob('cluster0*')):
    cid = int(f.name[7:])
    if cid in HELD_OUT: continue
    df = pd.read_csv(f, header=None, nrows=ROWS, usecols=[1, 5], names=['key', 'op'], dtype=str)
    keys = df.loc[df.op.isin(['get', 'gets']), 'key'].to_numpy()
    if len(keys) < W * 20: continue
    hashes[cid] = np.fromiter((zlib.crc32(k.encode()) for k in keys), dtype=np.uint64, count=len(keys))
say(f'loaded {len(hashes)} dev clusters in {time.time()-t0:.0f}s on {dev}')
ids = sorted(hashes); val_ids = ids[1::5]; eval_ids = ids[3::5]
train_ids = [c for c in ids if c not in val_ids and c not in eval_ids]
say('train', train_ids); say('val', val_ids); say('eval', eval_ids)

def series(cid, B):
    h = hashes[cid]; T = len(h) // W; b = (h[:T*W] % B).astype(np.int64).reshape(T, W)
    BC = np.stack([np.bincount(r, minlength=B) for r in b]).astype(np.float32)
    return BC  # T x B

def rel(BC):  # demand relative to the mean bucket in that window (topology free)
    return BC / (W / BC.shape[1])

# ---------- training data for LSTM / ridge (B=256, i.e. N=16) ----------
def samples(cids, B=256):
    X, Y = [], []
    for c in cids:
        R = np.log1p(rel(series(c, B)))
        T = R.shape[0]
        for t in range(L, T):
            X.append(R[t-L:t].T); Y.append(R[t])
    return np.concatenate(X)[..., None], np.concatenate(Y)
Xtr, Ytr = samples(train_ids); Xva, Yva = samples(val_ids)
say('train samples', len(Xtr), 'val samples', len(Xva))

# ridge AR baseline on log1p relative demand
A = np.c_[Xtr[..., 0], np.ones(len(Xtr))]
ridge = np.linalg.solve(A.T @ A + 1.0 * np.eye(A.shape[1]), A.T @ Ytr)

class Net(nn.Module):
    def __init__(s, h=32):
        super().__init__(); s.lstm = nn.LSTM(1, h, batch_first=True); s.out = nn.Linear(h, 1)
    def forward(s, x):
        o, _ = s.lstm(x); return s.out(o[:, -1]).squeeze(-1)

def train(hidden, epochs, lr, weight_hot):
    net = Net(hidden).to(dev); opt = torch.optim.Adam(net.parameters(), lr=lr)
    xt = torch.tensor(Xtr, device=dev); yt = torch.tensor(Ytr, device=dev)
    xv = torch.tensor(Xva, device=dev); yv = torch.tensor(Yva, device=dev)
    best, state = 1e9, None
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(xt), device=dev)
        for i in range(0, len(xt), 4096):
            j = perm[i:i+4096]; p = net(xt[j]); y = yt[j]
            w = 1 + weight_hot * torch.expm1(y)          # emphasise hot buckets (ranking matters at the top)
            loss = (w * (p - y) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            pv = torch.cat([net(xv[i:i+65536]) for i in range(0, len(xv), 65536)])
            wv = 1 + weight_hot * torch.expm1(yv); vl = (wv * (pv - yv) ** 2).mean().item()
        if vl < best: best, state = vl, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state); return net, best

def lstm_predict(net, R):  # R: T x B log1p rel; returns T x B predictions (rows < L are zero)
    T, B = R.shape; P = np.zeros_like(R)
    X = np.stack([R[t-L:t].T for t in range(L, T)]).reshape(-1, L, 1)
    with torch.no_grad():
        x = torch.tensor(X, device=dev)
        p = torch.cat([net(x[i:i+65536]) for i in range(0, len(x), 65536)]).cpu().numpy()
    P[L:] = p.reshape(T - L, B); return P

def gate(cids, N, predictors):
    B = 16 * N; k = N // 2; res = []
    for c in cids:
        BC = series(c, B); R = np.log1p(rel(BC)); T = BC.shape[0]
        node_of = np.arange(B) % N
        NC = np.stack([np.bincount(node_of, weights=BC[t], minlength=N) for t in range(T)])
        preds = {name: fn(BC, R) for name, fn in predictors.items()}
        tot = {name: 0.0 for name in preds}; none = 0.0
        for t in range(L, T):
            none += NC[t].max()
            for name, P in preds.items():
                c2 = NC[t].copy()
                for b in np.argsort(P[t])[::-1][:k]:
                    hn = b % N; mv = BC[t, b] / 2; c2[hn] -= mv
                    tg = np.argmin(np.where(np.arange(N) == hn, np.inf, c2)); c2[tg] += mv
                tot[name] += c2.max()
        res.append({'cluster': c, 'N': N, **{n: 1 - v / none for n, v in tot.items()}})
    return pd.DataFrame(res)

def ewma_fn(alpha):
    def f(BC, R):
        P = np.zeros_like(BC); e = BC[0].copy()
        for t in range(1, BC.shape[0]): P[t] = e; e = alpha * BC[t] + (1 - alpha) * e
        return P
    return f
base = {
    'oracle': lambda BC, R: BC,
    'last': lambda BC, R: np.vstack([BC[:1] * 0, BC[:-1]]),
    'recent_window': lambda BC, R: np.vstack([BC[:2] * 0, np.maximum(0, 2 * BC[1:-1] - BC[:-2])]),
    'ridge_ar': lambda BC, R: np.vstack([np.zeros((L, BC.shape[1])),
                    np.stack([np.c_[R[t-L:t].T, np.ones(BC.shape[1])] @ ridge for t in range(L, BC.shape[0])])]),
}
# tune EWMA alpha on validation (N=16)
best_a = max([0.2, 0.3, 0.5, 0.7], key=lambda a: gate(val_ids, 16, {'e': ewma_fn(a)})['e'].mean())
base['ewma'] = ewma_fn(best_a); say('EWMA alpha chosen on validation:', best_a)

# small LSTM sweep, chosen by VALIDATION gate score (decision metric, not MSE)
cands = []
for hidden, epochs, lr, wh in [(32, 12, 1e-3, 0.0), (32, 12, 1e-3, 0.5), (64, 12, 1e-3, 0.5), (64, 20, 5e-4, 1.0)]:
    t1 = time.time(); net, vl = train(hidden, epochs, lr, wh)
    v = gate(val_ids, 16, {'lstm': lambda BC, R, net=net: lstm_predict(net, R)})['lstm'].mean()
    say(f'LSTM h={hidden} ep={epochs} lr={lr} hotw={wh}: val_loss={vl:.4f} val_gate={v:.4f} ({time.time()-t1:.0f}s)')
    cands.append((v, net, (hidden, epochs, lr, wh)))
v, net, cfg = max(cands, key=lambda x: x[0]); say('selected LSTM', cfg, 'val_gate', round(v, 4))
preds = dict(base); preds['lstm'] = lambda BC, R: lstm_predict(net, R)
cols = ['oracle', 'last', 'recent_window', 'ewma', 'ridge_ar', 'lstm']
for split, cids in (('VALIDATION', val_ids), ('EVALUATION', eval_ids)):
    out = pd.concat([gate(cids, N, preds) for N in (16, 32)])
    out.to_csv(LOG / f'lstm_gate_{split.lower()}.csv', index=False)
    say(f'\n=== {split} clusters: saving vs no replication (mean over clusters) ===')
    say(out.groupby('N')[cols].mean().round(4).to_string())
    out['lstm_minus_ewma'] = out.lstm - out.ewma; out['lstm_minus_rw'] = out.lstm - out.recent_window
    out['captured_gap'] = (out.lstm - out.ewma) / (out.oracle - out.ewma)
    say(out.groupby('N')[['lstm_minus_ewma', 'lstm_minus_rw']].agg(['mean', 'min', 'max']).round(4).to_string())
    say('per-cluster LSTM - EWMA:'); say(out[['cluster', 'N', 'lstm_minus_ewma']].round(4).to_string(index=False))
(LOG / f'lstm_gate_{time.strftime("%Y%m%d-%H%M%S")}.log').write_text('\n'.join(log_lines), encoding='utf-8')
say('done in', round(time.time() - t0), 's')
