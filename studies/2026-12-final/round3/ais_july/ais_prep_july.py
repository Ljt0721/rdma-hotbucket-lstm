"""Download NOAA MarineCadastre AIS daily files (U.S. coastal waters, 2023-07-01 .. 2023-07-21) and aggregate
them into per-(region, day) access-count matrices for the replication study.

Mapping (fixed in PROTOCOL_AIS_CN.md before any data was downloaded):
  * one bucket = one cell of a 16 x 16 grid laid over a fixed latitude/longitude box (8 boxes, listed below);
  * one window = one minute (the public files are already thinned to one report per vessel per minute);
  * gets[t, c] = number of position reports in cell c during minute t (all vessels);
  * puts[t, c] = number of those reports with speed over ground >= 1 knot (the vessel's state is changing).
Output: data/r{region}_d{day:02d}.npz with gets, puts (1440 x 256, float32), plus data/manifest.csv with the
SHA-256 of every downloaded file so that anyone can re-download and check that the input is the public data.

Source: NOAA Office for Coastal Management / U.S. Coast Guard Navigation Center, "Nationwide Automatic
Identification System 2023", https://coast.noaa.gov/htdata/CMSP/AISDataHandler/2023/index.html (public domain).
"""
import sys, os, time, zipfile, hashlib, urllib.request, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent; RAW = HERE / 'raw'; DATA = HERE / 'data'
URL = 'https://coast.noaa.gov/htdata/CMSP/AISDataHandler/2023/AIS_2023_07_{d:02d}.zip'
DAYS = list(range(1, 22))
G = 16; MOVING_KNOTS = 1.0
#            name                     lat_min lat_max  lon_min   lon_max
REGIONS = [('LosAngeles_LongBeach',    33.55, 33.80, -118.35, -118.05),
           ('NewYork_NewJersey',       40.45, 40.75,  -74.20,  -73.90),
           ('Houston_Galveston',       29.25, 29.80,  -95.10,  -94.55),
           ('PugetSound_Seattle',      47.20, 47.90, -122.70, -122.20),
           ('SanFrancisco_Bay',        37.45, 38.10, -122.55, -122.10),
           ('HamptonRoads_Norfolk',    36.85, 37.10,  -76.45,  -76.00),
           ('NewOrleans_Mississippi',  29.85, 30.05,  -90.25,  -89.90),
           ('Miami_PortEverglades',    25.70, 26.20,  -80.25,  -79.95)]

def say(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)

def download(d, tries=6):
    RAW.mkdir(exist_ok=True); f = RAW / f'AIS_2023_07_{d:02d}.zip'
    if f.exists() and f.with_suffix('.ok').exists(): return f
    url = URL.format(d=d)
    for k in range(tries):
        try:
            have = f.stat().st_size if f.exists() else 0
            req = urllib.request.Request(url, headers={'Range': f'bytes={have}-'} if have else {})
            with urllib.request.urlopen(req, timeout=120) as r:
                if have and r.status != 206: have = 0          # server ignored the range: start again
                total = have + int(r.headers.get('Content-Length', 0)); t0 = time.time(); got = have
                with open(f, 'ab' if have else 'wb') as out:
                    while True:
                        b = r.read(1 << 20)
                        if not b: break
                        out.write(b); got += len(b)
                        if time.time() - t0 > 10: print(f'\r    {f.name}: {got / 1e6:,.0f} / {total / 1e6:,.0f} MB', end='', flush=True); t0 = time.time()
            print()
            with zipfile.ZipFile(f) as z: z.namelist()             # raises if the archive is incomplete
            f.with_suffix('.ok').write_text('ok'); return f
        except Exception as e:
            say(f'  download {f.name} attempt {k + 1} failed: {type(e).__name__}: {e}'); time.sleep(10 * (k + 1))
    raise RuntimeError(f'could not download {url}')

def sha256(f):
    h = hashlib.sha256()
    with open(f, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 22), b''): h.update(b)
    return h.hexdigest()

def aggregate(zf, d):
    outs = [DATA / f'r{r}_d{d:02d}.npz' for r in range(len(REGIONS))]
    if all(o.exists() for o in outs): return None
    gets = np.zeros((len(REGIONS), 1440, G * G), np.float64); puts = np.zeros_like(gets); stats = [dict(rows=0, vessels=set()) for _ in REGIONS]
    with zipfile.ZipFile(zf) as z:
        name = [n for n in z.namelist() if n.lower().endswith('.csv')][0]
        with z.open(name) as fh:
            for ch in pd.read_csv(fh, usecols=['MMSI', 'BaseDateTime', 'LAT', 'LON', 'SOG'], chunksize=2_000_000, low_memory=False):
                ch = ch.dropna(subset=['LAT', 'LON', 'BaseDateTime'])
                ts = ch.BaseDateTime.astype(str)
                minute = ts.str.slice(11, 13).astype(int).to_numpy() * 60 + ts.str.slice(14, 16).astype(int).to_numpy()
                lat, lon = ch.LAT.to_numpy(float), ch.LON.to_numpy(float); mov = ch.SOG.fillna(0).to_numpy(float) >= MOVING_KNOTS
                for r, (_, a, b, c, e) in enumerate(REGIONS):
                    m = (lat >= a) & (lat < b) & (lon >= c) & (lon < e)
                    if not m.any(): continue
                    row = np.minimum(((lat[m] - a) / (b - a) * G).astype(int), G - 1); col = np.minimum(((lon[m] - c) / (e - c) * G).astype(int), G - 1)
                    cell = row * G + col; mi = minute[m]
                    np.add.at(gets[r], (mi, cell), 1); np.add.at(puts[r], (mi, cell), mov[m])
                    stats[r]['rows'] += int(m.sum()); stats[r]['vessels'].update(ch.MMSI.to_numpy()[m].tolist())
    for r, o in enumerate(outs):
        np.savez_compressed(o, gets=gets[r].astype(np.float32), puts=puts[r].astype(np.float32))
    return [dict(day=d, region=r, name=REGIONS[r][0], reports=s['rows'], vessels=len(s['vessels']),
                 reports_per_min=s['rows'] / 1440, moving_share=float(puts[r].sum() / max(gets[r].sum(), 1))) for r, s in enumerate(stats)]

def main(days=DAYS):
    DATA.mkdir(exist_ok=True); man = DATA / 'manifest.csv'; reg = DATA / 'region_day_stats.csv'
    m_rows = pd.read_csv(man).to_dict('records') if man.exists() else []; s_rows = pd.read_csv(reg).to_dict('records') if reg.exists() else []
    done_m = {r['file'] for r in m_rows}
    for d in days:
        say(f'day 2023-07-{d:02d}: download'); f = download(d)
        if f.name not in done_m: m_rows.append(dict(file=f.name, bytes=f.stat().st_size, sha256=sha256(f), url=URL.format(d=d))); pd.DataFrame(m_rows).to_csv(man, index=False)
        say(f'day 2023-07-{d:02d}: aggregate'); st = aggregate(f, d)
        if st: s_rows += st; pd.DataFrame(s_rows).to_csv(reg, index=False)
    say('AIS preparation finished:', len(list(DATA.glob('r*_d*.npz'))), 'region-day files')

if __name__ == '__main__':
    main()
