"""Read-only peek at the (possibly still downloading) alibaba_block_traces_2020.tar.gz.
Usage: python alibaba_peek.py <path-to-tar.gz> [rows]
Streams the first rows of io_traces.csv; does not modify the file."""
import sys, tarfile, io, time, collections
from pathlib import Path
path, rows = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 5_000_000
out = Path(__file__).resolve().parent.parent / 'logs' / 'alibaba_peek.txt'; out.parent.mkdir(exist_ok=True)
lines = []
def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); lines.append(s)
t0 = time.time()
with tarfile.open(path, mode='r|gz') as tf:
    for m in tf:
        say('member:', m.name, 'size(bytes, from header):', m.size)
        if not m.name.endswith('io_traces.csv'):
            continue
        raw = tf.extractfile(m)
        def iter_lines(r, chunk=16 << 20):
            rest = b''
            while True:
                b = r.read(chunk)
                if not b:
                    if rest: yield rest.decode('utf-8', 'replace')
                    return
                b = rest + b; parts = b.split(b'\n'); rest = parts.pop()
                for p in parts: yield p.decode('utf-8', 'replace')
        f = iter_lines(raw)
        devs = collections.Counter(); ops = collections.Counter(); first = []; ts_min = ts_max = None; prev_ts = None; back = 0
        for i, line in enumerate(f):
            if i < 8: first.append(line.rstrip())
            p = line.rstrip().split(',')
            if len(p) >= 5:
                devs[p[0]] += 1; ops[p[1]] += 1
                try:
                    ts = int(p[4]); ts_min = ts if ts_min is None else min(ts_min, ts); ts_max = ts if ts_max is None else max(ts_max, ts)
                    if prev_ts is not None and ts < prev_ts: back += 1
                    prev_ts = ts
                except ValueError: pass
            if i + 1 >= rows: break
        say('first lines:'); [say('  ', x) for x in first]
        say(f'rows read: {i + 1}; distinct devices: {len(devs)}; ops: {dict(ops)}')
        say(f'timestamp range: {ts_min} .. {ts_max} (span {(ts_max - ts_min)} in raw units); timestamps going backwards: {back}')
        say('top devices by rows:', devs.most_common(5))
        break
say(f'peek done in {time.time() - t0:.0f}s')
out.write_text('\n'.join(lines), encoding='utf-8')
