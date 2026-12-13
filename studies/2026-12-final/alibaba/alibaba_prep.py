"""Turn the per-minute (device, region) statistics into 5-minute bucket series.
Output: buckets_B{B}.npz with R, W arrays of shape [seed, window, bucket] (24 days x 288 windows).
Per-day partial results are cached in prep_days/ so the work can be split across runs."""
import sys, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; AGG = HERE.parent / 'alibaba_agg'; CACHE = HERE / 'prep_days'; CACHE.mkdir(exist_ok=True)
SEEDS, BS, DAYS = [0, 1, 2, 3], [256, 512], range(1, 25)
def mix(x, seed):  # splitmix64-style hash, deterministic across platforms
    z = (x + np.uint64(0x9E3779B97F4A7C15) * np.uint64(seed + 1)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))
todo = [int(a) for a in sys.argv[1:]] or list(DAYS)
with np.errstate(over='ignore'):
    for d in todo:
        out = CACHE / f'day{d:02d}.npz'
        if out.exists(): continue
        z = np.load(AGG / f'day_202001{d:02d}.npz')
        key = (z['device'].astype(np.uint64) << np.uint64(24)) | z['region'].astype(np.uint64)
        w = (z['minute'] // 5).astype(np.int64); r = z['r_cnt'].astype(np.float64); wr = z['w_cnt'].astype(np.float64)
        res = {}
        for s in SEEDS:
            h = mix(key, s)
            for B in BS:
                idx = w * B + (h % np.uint64(B)).astype(np.int64)
                res[f'R_{s}_{B}'] = np.bincount(idx, weights=r, minlength=288 * B).reshape(288, B).astype(np.float32)
                res[f'W_{s}_{B}'] = np.bincount(idx, weights=wr, minlength=288 * B).reshape(288, B).astype(np.float32)
        np.savez_compressed(out, **res); print('day', d, 'done', flush=True)
    if all((CACHE / f'day{d:02d}.npz').exists() for d in DAYS):
        for B in BS:
            R = np.stack([np.concatenate([np.load(CACHE / f'day{d:02d}.npz')[f'R_{s}_{B}'] for d in DAYS]) for s in SEEDS])
            W = np.stack([np.concatenate([np.load(CACHE / f'day{d:02d}.npz')[f'W_{s}_{B}'] for d in DAYS]) for s in SEEDS])
            np.savez_compressed(HERE / f'buckets_B{B}.npz', R=R, W=W); print('saved', B, R.shape, flush=True)
