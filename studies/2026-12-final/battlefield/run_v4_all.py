"""One-command overnight run of the v4 battlefield gate (Windows-friendly).
  1. keeps the computer awake while running (Windows API), 2. checks frozen SHA256 of code and protocol,
  3. generates all scenarios (base/low/high, 60 each; existing files are kept), 4. checks data determinism against the reference hashes,
  5. runs the LSTM smoke test (train/validation scenarios only) and stops if it fails,
  6. runs the full pre-registered gate for base, then low, then high (finished lead times are skipped on restart).
Usage:  python run_v4_all.py            (re-run the same command after any interruption)"""
import sys, os, subprocess, hashlib, json, time, ctypes, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; LOG = HERE.parent / 'logs'; LOG.mkdir(exist_ok=True)
logf = LOG / f'run_v4_all_{time.strftime("%Y%m%d-%H%M%S")}.log'
def say(m):
    m = time.strftime('%H:%M:%S ') + m; print(m, flush=True)
    with open(logf, 'a', encoding='utf-8') as f: f.write(m + '\n')
if os.name == 'nt':
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED: no sleep while running
    say('sleep prevention active while this script runs (keep the charger plugged in; closing the lid may still sleep on some laptops)')
# 2 frozen hashes
frozen = {}
for line in (HERE / 'FROZEN_SHA256_V4.txt').read_text(encoding='utf-8').splitlines():
    if line.strip() and not line.startswith('#'): h, f = line.split(None, 1); frozen[f.strip()] = h
bad = [f for f, h in frozen.items() if hashlib.sha256((HERE / f).read_bytes()).hexdigest() != h]
if bad: say(f'ABORT: frozen files changed: {bad}'); sys.exit(1)
say(f'frozen files verified: {list(frozen)}')
# 3 generate
workers = max(1, min(8, (os.cpu_count() or 2) - 1))
say(f'generating scenarios with {workers} worker processes (about 10-15 s each) ...')
r = subprocess.run([sys.executable, str(HERE / 'battlefield_sim_v4.py'), '--variant', 'all', '--workers', str(workers)], cwd=HERE)
if r.returncode != 0: say('ABORT: scenario generation failed'); sys.exit(1)
for d in ('scenarios_v4', 'scenarios_v4_low', 'scenarios_v4_high'):
    n = len(list((HERE / d).glob('scenario_???.npz'))); say(f'{d}: {n} scenario files')
    if n != 60: say('ABORT: expected 60 files'); sys.exit(1)
# 4 determinism check (content hashes of arrays, not of the zip container)
ref = json.loads((HERE / 'v4_reference_content_sha256.json').read_text())
for k, h in ref.items():
    z = np.load(HERE / f'{k}.npz'); hh = hashlib.sha256(z['gets'].tobytes() + z['puts'].tobytes()).hexdigest()
    say(f'determinism {k}: {"identical to reference" if hh == h else "DIFFERS from reference (numpy version difference?) - results still valid, but note it"}')
# 5 smoke test
say('LSTM smoke test (scenarios 0, 1, 40; first 1500 windows; 1 epoch) ...')
r = subprocess.run([sys.executable, str(HERE / 'bf_gate4.py'), '--data', 'scenarios_v4', '--smoke'], cwd=HERE, capture_output=True, text=True)
print(r.stdout[-3000:], r.stderr[-3000:])
if r.returncode != 0 or 'SMOKE TEST PASSED' not in r.stdout: say('ABORT: smoke test failed, see output above'); sys.exit(1)
say('smoke test PASSED')
# 6 full runs
for d in ('scenarios_v4', 'scenarios_v4_low', 'scenarios_v4_high'):
    say(f'=== full gate on {d} ===')
    r = subprocess.run([sys.executable, str(HERE / 'bf_gate4.py'), '--data', d], cwd=HERE)
    if r.returncode != 0: say(f'ABORT: gate on {d} failed (re-run this script to resume)'); sys.exit(1)
    say(f'=== {d} done ===')
say('ALL DONE. Results: logs/bf_gate4_*.log and logs/bf_gate4_*_H*.csv')
