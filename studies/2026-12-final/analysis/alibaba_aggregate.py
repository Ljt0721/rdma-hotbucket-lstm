"""Stream-aggregate the Alibaba block traces (io_traces.csv inside the tar.gz) without
decompressing to disk. Works on a partially downloaded file: stops at the current end and
keeps every COMPLETE day. Output, one file per Beijing calendar day:
  ../alibaba_agg/day_2020MMDD.npz with columns
  minute (0-1439), device, region (1 GiB slice of the volume), r_cnt, w_cnt, r_bytes, w_bytes
Usage: python alibaba_aggregate.py <path-to-tar.gz or .crdownload>
Resumable: days already saved are skipped (their rows are still read but not re-aggregated)."""
import sys, io, time, tarfile, numpy as np, pandas as pd
from pathlib import Path
SRC = sys.argv[1]
OUT = Path(__file__).resolve().parent.parent / 'alibaba_agg'; OUT.mkdir(exist_ok=True)
LOG = Path(__file__).resolve().parent.parent / 'logs' / 'alibaba_aggregate.log'
T0 = 1577808000_000000            # 2020-01-01 00:00 Beijing time, microseconds
REGION_SHIFT = 30                 # 1 GiB regions
def log(msg):
    s = f'{time.strftime("%H:%M:%S")} {msg}'; print(s, flush=True)
    with LOG.open('a', encoding='utf-8') as f: f.write(s + '\n')

done_days = {int(p.stem[-2:]) for p in OUT.glob('day_202001*.npz') if 'PARTIAL' not in p.stem}
current_day, parts = None, []
def flush_day(day, parts, complete):
    if not parts: return
    df = pd.concat(parts).groupby(['minute', 'device', 'region'], sort=True).sum().reset_index()
    tag = f'day_202001{day:02d}' + ('' if complete else '_PARTIAL')
    np.savez_compressed(OUT / f'{tag}.npz', **{c: df[c].to_numpy() for c in df.columns})
    log(f'saved {tag}: {len(df):,} (minute, device, region) rows, '
        f'{int(df.r_cnt.sum()):,} reads, {int(df.w_cnt.sum()):,} writes')

def process(chunk_bytes):
    global current_day, parts
    df = pd.read_csv(io.BytesIO(chunk_bytes), header=None, names=['device', 'op', 'offset', 'length', 'ts'],
                     dtype={'device': np.int16, 'op': 'category', 'offset': np.int64, 'length': np.int64, 'ts': np.int64})
    m = (df.ts.to_numpy() - T0) // 60_000_000
    day = (m // 1440 + 1).astype(np.int16)
    for d in np.unique(day):
        sel = day == d
        if current_day is not None and d != current_day:
            if current_day not in done_days: flush_day(current_day, parts, complete=True)
            parts = []
        current_day = int(d)
        if current_day in done_days: continue
        sub = df[sel]; isr = (sub.op == 'R').to_numpy()
        g = pd.DataFrame({'minute': (m[sel] % 1440).astype(np.int16), 'device': sub.device.to_numpy(),
                          'region': (sub.offset.to_numpy() >> REGION_SHIFT).astype(np.int32),
                          'r_cnt': isr.astype(np.int32), 'w_cnt': (~isr).astype(np.int32),
                          'r_bytes': np.where(isr, sub.length, 0), 'w_bytes': np.where(isr, 0, sub.length)})
        parts.append(g.groupby(['minute', 'device', 'region'], sort=False).sum().reset_index())

t0 = time.time(); rows = 0; log(f'start: {SRC}; already saved days: {sorted(done_days)}')
try:
    with tarfile.open(SRC, mode='r|gz') as tf:
        for mem in tf:
            if not mem.name.endswith('io_traces.csv'): continue
            raw = tf.extractfile(mem); rest = b''
            while True:
                b = raw.read(64 << 20)
                if not b: break
                b = rest + b; cut = b.rfind(b'\n') + 1; rest = b[cut:]
                process(b[:cut]); rows += b[:cut].count(b'\n')
                if rows and rows % 200_000_000 < 2_000_000:
                    log(f'{rows / 1e9:.2f} billion rows, day {current_day}, {rows / (time.time() - t0) / 1e6:.1f} M rows/s')
            break
except (EOFError, tarfile.ReadError, OSError) as e:
    log(f'reached the end of the downloaded data ({type(e).__name__}); keeping complete days only')
if current_day is not None and current_day not in done_days:
    flush_day(current_day, parts, complete=False)   # last day is incomplete unless the whole file was read
log(f'finished: {rows:,} rows in {time.time() - t0:.0f}s')
