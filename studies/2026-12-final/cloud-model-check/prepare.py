"""Model-vs-measured check on the cloud prototype (3 memory nodes). Builds every input BEFORE the cloud run and
freezes them: replay traces, replication plans, model predictions, run order and the pre-registered criteria.

Question: does the saturated-node evaluation model predict the wall-clock saving that replication produces on real
eRDMA hardware?  Predicted savings are spread from negative to positive on purpose (5 plans per segment).
Read-only traces (the prototype invalidates replicas on writes; the model's read-only metric is the matching one).
"""
import csv, json, hashlib, random, zlib
import numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; BASE = HERE.parent / 'cloud'
B, NODES, KEYS_PER_BUCKET, PER_WINDOW, W, BATCH, REPS, SEED = 256, 3, 4, 1536, 40, 64, 5, 20261218
NM = np.arange(B) % NODES          # prototype placement: node = bucket % nodes
SEGMENTS = [('v1', s, BASE / f'battlefield/scenarios/scenario_{s:03d}.npz', 127) for s in (50, 51, 52, 53)] + \
           [('v4', s, BASE / f'battlefield/scenarios_v4/scenario_{s:03d}.npz', 4300) for s in (50, 51, 52, 53)] + \
           [('ais', r, BASE / f'ais/data/r{r}_d17.npz', 840) for r in (2, 3, 6, 7)]
ARMS = ['none', 'oracle', 'ewma', 'oracle_k2', 'adverse']

def counts(path, first):
    g = np.load(path)['gets'].astype(np.float64)
    hist, seg = g[first - 40:first], g[first:first + W]        # 40 earlier windows feed the EWMA forecast only
    scale = PER_WINDOW * W / seg.sum(); out = np.zeros_like(seg, dtype=np.int64)
    for t in range(W):                                           # largest-remainder rounding keeps proportions
        x = seg[t] * scale; fl = np.floor(x).astype(np.int64); r = int(round(x.sum())) - fl.sum()
        fl[np.argsort(-(x - fl), kind='stable')[:max(r, 0)]] += 1; out[t] = fl
    return hist * scale, out

def plan_for(arm, hist, G):
    plans = []
    ew = hist[0].copy()
    for row in hist[1:]: ew = 0.5 * row + 0.5 * ew
    for t in range(W):
        load = np.bincount(NM, weights=G[t], minlength=NODES).astype(float)
        if arm == 'none': chosen = []
        elif arm in ('oracle', 'oracle_k2'): chosen = list(np.argsort(-G[t], kind='stable')[:1 if arm == 'oracle' else 2])
        elif arm == 'ewma': chosen = [int(np.argmax(ew))]
        else: chosen = None
        if arm == 'adverse':          # hottest bucket of the least-loaded node, copied to the busiest node: predicted harm
            lo, hi = int(np.argmin(load)), int(np.argmax(load))
            cand = [b for b in np.argsort(-G[t], kind='stable') if NM[b] == lo]
            plans.append([(t + 1, int(cand[0]), hi)] if hi != lo else [])
        else:                          # thesis rule: each chosen bucket to the currently least-loaded other node
            rows = []
            for b in chosen:
                b = int(b); home = NM[b]; load[home] -= G[t, b] / 2
                masked = load.copy(); masked[home] = np.inf; tg = int(np.argmin(masked)); load[tg] += G[t, b] / 2
                rows.append((t + 1, b, tg))
            plans.append(rows)
        ew = 0.5 * G[t] + 0.5 * ew      # forecast for t+1 uses data up to t only
    return [r for rows in plans for r in rows]

def model_window(G, plan):          # thesis evaluation model (read-only), window level
    rep = {}; [rep.setdefault(w, []).append((b, tg)) for w, b, tg in plan]
    tot = 0.0
    for t in range(W):
        load = np.bincount(NM, weights=G[t], minlength=NODES).astype(float)
        for b, tg in rep.get(t + 1, []): load[NM[b]] -= G[t, b] / 2; load[tg] += G[t, b] / 2
        tot += load.max()
    return tot

def trace_and_batches(G, plan, rng_seed):
    """Exact replay order + exact prototype routing (round-robin over primary and live replicas per bucket)."""
    rng = random.Random(rng_seed); rows = []; idx = 0
    keys = [b + B * j for j in range(KEYS_PER_BUCKET) for b in range(B)]
    vrng = random.Random(SEED)
    for k in keys: rows.append([idx, 0, 'CREATE', k, '%032x' % vrng.getrandbits(128)]); idx += 1
    rows.append([idx, 0, 'WINDOW', 0, '']); idx += 1
    for k in keys[:256]: rows.append([idx, 0, 'GET', k, '']); idx += 1   # warm-up, not measured
    rep = {}; [rep.setdefault(w, []).append((b, tg)) for w, b, tg in plan]
    cursor = np.zeros(B, dtype=np.int64); nxt = np.zeros(B, dtype=np.int64)
    for k in keys[:256]: cursor[k % B] += 1
    sim = 0
    for t in range(W):
        w = t + 1; rows.append([idx, w, 'WINDOW', 0, '']); idx += 1
        routes = {}
        for b, tg in rep.get(w, []): routes.setdefault(b, [])
        for b, tg in rep.get(w, []):
            routes[b] = [r for r in routes[b] if r != tg] + [tg]
        ops = [b for b in range(B) for _ in range(int(G[t, b]))]; rng.shuffle(ops)
        for i in range(0, len(ops), BATCH):
            per = np.zeros(NODES)
            for b in ops[i:i + BATCH]:
                r = routes.get(b, []); c = cursor[b] % (len(r) + 1); cursor[b] += 1
                per[NM[b] if c == 0 else r[c - 1]] += 1
                rows.append([idx, w, 'GET', b + B * int(nxt[b] % KEYS_PER_BUCKET), '']); nxt[b] += 1; idx += 1
            sim += per.max()
    rows.append([idx, W + 1, 'WINDOW', 0, '']); idx += 1
    return rows, sim

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
proto = dict(created='2026-12-18', question='Does the saturated-node evaluation model predict real wall-clock savings of replication?',
             setup=dict(buckets=B, nodes=NODES, keys_per_bucket=KEYS_PER_BUCKET, gets_per_window=PER_WINDOW, windows=W, read_batch=BATCH, reps=REPS, ttl=1, arms=ARMS),
             outcome='measured saving = 1 - T(arm)/T(none) in the same block, T = sum of read-batch elapsed time over windows 1..40 (replica installs reported separately and in a cost-inclusive variant)',
             criteria=dict(primary='Pearson r between batch-level predicted saving and measured saving over the 48 (segment, non-none arm) cells >= 0.80',
                           secondary=['sign agreement >= 80% for cells with |predicted| >= 1 percentage point',
                                      'OLS slope of measured on window-level (thesis) predicted saving in [0.5, 1.5]: magnitude calibrated; otherwise direction only',
                                      'cost-inclusive saving reported for every arm'],
                           note='If the primary criterion fails, the report states that the evaluation model is not validated on hardware at this scale.'),
             segments={}, order=[])
for ds, sid, path, first in SEGMENTS:
    hist, G = counts(path, first); name = f'{ds}-{sid}'; d = HERE / name; d.mkdir(exist_ok=True)
    base_w = model_window(G, [])
    info = dict(source=str(path.relative_to(BASE.parent)), source_sha256=sha(path), first_window=first, arms={})
    for arm in ARMS:
        plan = plan_for(arm, hist, G)
        rows, sim = trace_and_batches(G, plan, zlib.crc32(name.encode()))
        if arm == 'none': sim_none = sim
        with open(d / 'workload.csv', 'w', newline='') as f:
            wr = csv.writer(f); wr.writerow(['index', 'window', 'operation', 'key', 'value_hex']); wr.writerows(rows)
        with open(d / f'plan-{arm}.csv', 'w', newline='') as f:
            wr = csv.writer(f); wr.writerow(['window', 'bucket', 'target']); wr.writerows(plan)
        info['arms'][arm] = dict(copies=len(plan), plan_sha256=sha(d / f'plan-{arm}.csv'),
                                 predicted_window_model=1 - model_window(G, plan) / base_w, predicted_batch_model=1 - sim / sim_none)
    info['workload_sha256'] = sha(d / 'workload.csv')
    proto['segments'][name] = info
rng = random.Random(SEED)
for block in range(REPS):
    cells = [(s, a) for s in proto['segments'] for a in ARMS]; rng.shuffle(cells)
    proto['order'] += [dict(segment=s, arm=a, block=block, label=f'{s}-{a}-{block}') for s, a in cells]
(HERE / 'protocol.json').write_text(json.dumps(proto, indent=1))
print(len(proto['order']), 'runs')
for s, i in proto['segments'].items():
    print(s, {a: (round(100 * v['predicted_window_model'], 2), round(100 * v['predicted_batch_model'], 2)) for a, v in i['arms'].items()})
