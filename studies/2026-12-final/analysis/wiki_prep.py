"""Aggregate Wikipedia hourly pageviews (Zenodo 17070470) into hash buckets.
Key = domain_code + page_title; bucket = stable hash(key, seed) % B.
Output: wiki_buckets_B{B}.npz with counts[seed, hour, bucket] (hours = days*24, missing days = NaN)."""
import sys, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent
DAYS = range(1, 15); TODO = [int(x) for x in sys.argv[1:]] or list(DAYS); (HERE / 'wiki_days').mkdir(exist_ok=True); SEEDS = [0, 1, 2, 3]; BS = [256, 512]
out = {B: np.full((len(SEEDS), len(DAYS) * 24, B), np.nan, dtype=np.float64) for B in BS}
for di, d in enumerate(DAYS):
    part = HERE / 'wiki_days' / f'day{d:02d}.npz'
    if d not in TODO:
        if part.exists():
            z = np.load(part)
            for B in BS: out[B][:, di * 24:(di + 1) * 24] = z[f'B{B}']
        continue
    f = HERE / f'wiki-202401{d:02d}.csv.gz'
    try:
        acc = {B: np.zeros((len(SEEDS), 24, B)) for B in BS}
        for ch in pd.read_csv(f, chunksize=1_000_000, keep_default_na=False):
            keys = ch.domain_code.astype(str) + '|' + ch.page_title.astype(str)
            vals = ch.iloc[:, 2:26].to_numpy(dtype=np.float64)          # 24 hourly columns
            for si, s in enumerate(SEEDS):
                h = pd.util.hash_pandas_object(keys, index=False, hash_key=f'fyp-seed-{s:07d}'[:16]).to_numpy()
                for B in BS:
                    b = (h % B).astype(np.int64)
                    for hr in range(24):
                        acc[B][si, hr] += np.bincount(b, weights=vals[:, hr], minlength=B)
        for B in BS: out[B][:, di * 24:(di + 1) * 24] = acc[B]
        np.savez_compressed(part, **{f'B{B}': acc[B] for B in BS})
        print(f'day {d}: ok, total views {acc[256][0].sum():.3e}', flush=True)
    except Exception as e:
        print(f'day {d}: SKIPPED ({type(e).__name__}: {e})', flush=True)
for B in BS: np.savez_compressed(HERE / f'wiki_buckets_B{B}.npz', counts=out[B], days=np.array(list(DAYS)), seeds=np.array(SEEDS))
print('saved')
