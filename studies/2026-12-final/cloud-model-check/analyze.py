"""Analyse the model-vs-measured check against the criteria frozen in protocol.json. Writes RESULTS.txt + results.csv."""
import json, numpy as np, pandas as pd
from pathlib import Path
root = Path(__file__).resolve().parent; proto = json.loads((root / 'protocol.json').read_text())
rows = []
for l in (root / 'completed.jsonl').read_text().splitlines():
    r = json.loads(l); txt = (root / 'runs' / (r['label'] + '.txt')).read_text()
    win, ev = txt.split('__EVENTS__')
    t = sum(float(x.split(',')[1]) for x in win.split() if ',' in x)
    copies = [float(x.split(',')[4]) for x in ev.split() if x.count(',') == 4]
    rows.append(dict(segment=r['segment'], arm=r['arm'], block=r['block'], read_ms=t, copy_ms=sum(copies), n_copies=len(copies), copy_list=copies))
d = pd.DataFrame(rows)
none = d[d.arm == 'none'].set_index(['segment', 'block'])
d = d[d.arm != 'none'].copy()
d['measured'] = [1 - r.read_ms / none.loc[(r.segment, r.block), 'read_ms'] for r in d.itertuples()]
d['measured_cost'] = [1 - (r.read_ms + r.copy_ms) / none.loc[(r.segment, r.block), 'read_ms'] for r in d.itertuples()]
g = d.groupby(['segment', 'arm']).agg(measured=('measured', 'mean'), sd=('measured', 'std'), n=('measured', 'size'), measured_cost=('measured_cost', 'mean')).reset_index()
g['pred_batch'] = [proto['segments'][s]['arms'][a]['predicted_batch_model'] for s, a in zip(g.segment, g.arm)]
g['pred_window'] = [proto['segments'][s]['arms'][a]['predicted_window_model'] for s, a in zip(g.segment, g.arm)]
g.to_csv(root / 'results.csv', index=False)
r = np.corrcoef(g.pred_batch, g.measured)[0, 1]; rw = np.corrcoef(g.pred_window, g.measured)[0, 1]
big = g[g.pred_batch.abs() >= 0.01]; sign = (np.sign(big.pred_batch) == np.sign(big.measured)).mean()
slope_w = np.polyfit(g.pred_window, g.measured, 1)[0]; slope_b = np.polyfit(g.pred_batch, g.measured, 1)[0]
rng = np.random.default_rng(0); bs = []
for _ in range(5000):
    i = rng.integers(0, len(g), len(g)); bs.append(np.polyfit(g.pred_window.values[i], g.measured.values[i], 1)[0])
lo, hi = np.percentile(bs, [2.5, 97.5])
allc = np.concatenate(d.copy_list.values) if len(d) else np.array([])
L = [f'Model-vs-measured check, {len(rows)} runs. Saving = 1 - T(arm)/T(none) in the same block (read time, windows 1..40).',
     f'PRIMARY  Pearson r(batch-level prediction, measured) = {r:.3f} over {len(g)} cells -> ' + ('PASS (>= 0.80)' if r >= 0.8 else 'FAIL (< 0.80)'),
     f'         Pearson r(window-level thesis model, measured) = {rw:.3f}',
     f'SECOND.  sign agreement for |pred| >= 1 pt: {100 * sign:.0f}% of {len(big)} cells -> ' + ('PASS' if sign >= 0.8 else 'FAIL'),
     f'         slope measured ~ thesis model = {slope_w:.2f} (95% CI {lo:.2f}-{hi:.2f}) -> ' + ('magnitude calibrated' if 0.5 <= slope_w <= 1.5 else 'direction only'),
     f'         slope measured ~ batch-level model = {slope_b:.2f}',
     f'Replica install time over {len(allc)} copies: median {np.median(allc):.3f} ms, p90 {np.percentile(allc, 90):.3f} ms, p99 {np.percentile(allc, 99):.3f} ms' if len(allc) else 'no copies',
     '', (g.assign(**{c: (100 * g[c]).round(2) for c in ('measured', 'sd', 'measured_cost', 'pred_batch', 'pred_window')})).to_string(index=False)]
(root / 'RESULTS.txt').write_text('\n'.join(L), encoding='utf-8'); print('\n'.join(L))
