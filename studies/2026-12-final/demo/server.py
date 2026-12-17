"""Demo backend for the FYP visualisation (no third-party web framework; needs numpy only).

Runs the frozen battlefield generators live (v1 or v4) for one evaluation scenario, checks the run is
bit-identical to the saved scenario file when one exists, then replays the replication decisions that
the pre-registered evaluation exported (decisions_*_N16.npz) through the same greedy placement and
saturated-node scoring as the gates.  Nothing here changes a published number: the frontend only shows
what the evaluation runs decided.

    python server.py            ->  http://127.0.0.1:8765
"""
import json, sys, time, zlib, threading, queue, math
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                  # claude-cloud/
BF = ROOT / 'battlefield'; LOGS = ROOT / 'logs'; WEB = HERE / 'web'
G = 16; NB = G * G; N = 16; K = N // 2
METHODS = ['oracle', 'lstm', 'ridge_nb', 'ewma', 'last', 'recent_window']
WORKLOADS = {
    'v1': dict(label='Battlefield v1 · high intensity · 5 h', seed0=1000, windows=600, km=64, leads=[1, 5, 10, 20],
               src='battlefield_sim.py', saved='scenarios', dec='decisions_scenarios_H{H}_N16.npz', frame_step=2),
    'v4': dict(label='Battlefield v4 · historically calibrated · 72 h', seed0=4000, windows=8640, km=128, leads=[1, 5, 10, 20, 60, 120],
               src='battlefield_sim_v4.py', saved='scenarios_v4', dec='decisions_scenarios_v4_H{H}_N16.npz', frame_step=20),
}
EVAL = list(range(50, 60))
NODE_OF = np.array([zlib.crc32(str(c).encode()) % N for c in range(NB)])

_runs, _lock = {}, threading.Lock()
_jobs, _jlock = {}, threading.Lock()

def say(msg):
    try: print(time.strftime('%H:%M:%S'), msg, flush=True)
    except Exception: pass


# ---------------------------------------------------------------- simulation with snapshot hooks
def _load_generator(wl, progress, frames, step):
    """Exec the frozen generator source with a progress hook and a snapshot hook inserted (the source file is not changed)."""
    cfg = WORKLOADS[wl]; src = (BF / cfg['src']).read_text(encoding='utf-8').split("if __name__ == '__main__':")[0]
    loop = '    for t in range(T):\n'
    assert src.count(loop) == 1
    src = src.replace(loop, loop + '        if t % 40 == 0: PROGRESS(t, T)\n')
    if wl == 'v1':
        anchor = '        # 5. requests issued by the simulation engine in this window\n'
        assert src.count(anchor) == 1
        hook = ('        if t % STEP == 0: FRAMES.append((t, pos.astype(np.float32).copy(), side.astype(np.int8).copy(), strength.astype(np.float32).copy(),'
                ' moving_now.copy(), np.zeros(len(pos), np.int8), float(front)))\n')
        src = src.replace(anchor, hook + anchor)
    ns = {'PROGRESS': progress, 'FRAMES': frames, 'STEP': step, '__name__': 'demo_' + wl}
    exec(compile(src, f'{cfg["src"]} (demo hooks)', 'exec'), ns)
    return ns


def run_scenario(wl, scn, log):
    cfg = WORKLOADS[wl]; seed = cfg['seed0'] + scn; frames = []; step = cfg['frame_step']
    t0 = time.time()
    def progress(t, T):
        log(dict(kind='progress', t=int(t), T=int(T), elapsed=round(time.time() - t0, 1)))
    log(dict(kind='log', msg=f'Generator {cfg["src"]} · seed {seed} · 1,000 formations x 100 = 100,000 entities · {cfg["windows"]} windows of 30 s'))
    ns = _load_generator(wl, progress, frames, step)
    if wl == 'v1':
        g, u, ev, _ = ns['simulate'](seed)
        fr = [dict(t=t, x=p[:, 0] * 4, y=p[:, 1] * 4, side=s, strength=st, moving=m, role=r, front=[f * 4] * 32) for t, p, s, st, m, r, f in frames]
    else:
        snap = {t: None for t in range(0, cfg['windows'], step)}
        g, u, ev, _ = ns['simulate_v4'](seed, ns['P4'], snap=snap)
        fr = []
        for t in sorted(snap):
            S = snap[t]; a = S['alive']
            fr.append(dict(t=t, x=S['pos'][a, 0] * 4, y=S['pos'][a, 1] * 4, side=S['side'][a], strength=S['strength'][a],
                           moving=S['moving'][a], role=np.where(S['task'][a] == 4, 3, S['role'][a]), front=(S['front'] * 4).tolist(),
                           night=bool(S['night']), hour=float(S['hour'])))
    log(dict(kind='log', msg=f'Simulation finished in {time.time() - t0:.1f} s · {int(g.sum()):,} GETs and {int(u.sum()):,} PUTs generated'))
    saved = BF / cfg['saved'] / f'scenario_{scn:03d}.npz'
    if saved.exists():
        z = np.load(saved); same = np.array_equal(g, z['gets']) and np.array_equal(u, z['puts'])
        log(dict(kind='log', msg=('Check: bit-identical to the saved evaluation scenario' if same else 'WARNING: differs from the saved scenario file')))
    else:
        log(dict(kind='log', msg='Saved scenario file not present here; skipping the bit-identity check'))
    return dict(gets=g.astype(np.float64), puts=u.astype(np.float64), frames=fr, events=ev)


# ---------------------------------------------------------------- replay of exported decisions
def place(Gt, Pt, chosen):
    """Greedy placement and write-aware node loads, identical to bf_gate4.score (vectorised over windows)."""
    T = len(Gt); r = np.arange(T); onehot = np.zeros((NB, N)); onehot[np.arange(NB), NODE_OF] = 1
    NW = (Gt + Pt) @ onehot; c3 = NW.copy(); tgt = np.zeros_like(chosen)
    for j in range(chosen.shape[1]):
        b = chosen[:, j]; hn = NODE_OF[b]; mv = Gt[r, b] / 2; wb = Pt[r, b]
        m3 = c3.copy(); m3[r, hn] = np.inf; tg = m3.argmin(1); c3[r, hn] -= mv; c3[r, tg] += mv + wb; tgt[:, j] = tg
    return NW, c3, tgt


def evaluate(wl, scn, H, log=lambda m: None):
    key = (wl, scn)
    with _lock:
        R = _runs.get(key)
    if R is None:
        R = run_scenario(wl, scn, log)
        with _lock: _runs[key] = R
    if ('H', H) in R: return R[('H', H)]
    cfg = WORKLOADS[wl]; dz = np.load(LOGS / cfg['dec'].format(H=H)); i = list(dz['scenarios']).index(scn); start = int(dz['start'])
    Gt, Pt = R['gets'][start:], R['puts'][start:]
    out = dict(start=start, methods={})
    base = None
    for m in METHODS:
        ch = dz[m][i].astype(np.int64)[:len(Gt)]
        NW, c3, tgt = place(Gt[:len(ch)], Pt[:len(ch)], ch)
        none_t, meth_t = NW.max(1), c3.max(1)
        if base is None: base = none_t
        prev = np.vstack([np.full((1, K), -1), ch[:-1]])
        newcopies = np.array([len(set(a) - set(b)) for a, b in zip(ch.tolist(), prev.tolist())])
        out['methods'][m] = dict(chosen=ch, target=tgt, after=c3, before=NW, time=meth_t, none=none_t,
                                 score=float(1 - meth_t.sum() / none_t.sum()), copies=int(newcopies.sum()), newcopies=newcopies)
    log(dict(kind='log', msg=f'Replayed exported decisions for lead time H={H} ({H * 0.5:g} min): ' +
             ', '.join(f'{m} {100 * out["methods"][m]["score"]:.2f}%' for m in METHODS)))
    R[('H', H)] = out
    return out


def summary(wl, scn, H):
    E = evaluate(wl, scn, H); R = _runs[(wl, scn)]; T = len(E['methods']['last']['time']); idx = np.unique(np.linspace(0, T - 1, 400).astype(int))
    meth = {}
    for m, d in E['methods'].items():
        cum_saved = np.cumsum(d['none'] - d['time']) / np.cumsum(d['none'])
        meth[m] = dict(score=d['score'], copies=d['copies'], curve=np.round(100 * cum_saved[idx], 3).tolist(),
                       busiest=np.round(d['time'][idx], 1).tolist())
    ev = R['events']
    if wl == 'v4':
        ev = [dict(window=e['window'], type=e['type'], side=e.get('side')) for e in ev if e['type'] in ('main_effort_attack', 'main_effort_planned', 'counterattack', 'raid', 'probe', 'rout')]
    else:
        ev = [dict(window=e['window'], type='operation', side=e['side']) for e in ev]
    return dict(wl=wl, scn=scn, H=H, start=E['start'], T=T, windows=WORKLOADS[wl]['windows'], idx=(idx + E['start']).tolist(), methods=meth,
                none=np.round(E['methods']['last']['none'][idx], 1).tolist(), events=ev, nodeOf=NODE_OF.tolist(),
                gets_total=int(R['gets'].sum()), puts_total=int(R['puts'].sum()))


def window_detail(wl, scn, H, t):
    E = evaluate(wl, scn, H); R = _runs[(wl, scn)]; i = t - E['start']
    i = max(0, min(i, len(E['methods']['last']['time']) - 1)); t = i + E['start']
    res = dict(t=t, gets=R['gets'][t].astype(int).tolist(), puts=R['puts'][t].astype(int).tolist(), methods={})
    for m, d in E['methods'].items():
        res['methods'][m] = dict(chosen=d['chosen'][i].tolist(), target=d['target'][i].tolist(), before=np.round(d['before'][i], 1).tolist(),
                                 after=np.round(d['after'][i], 1).tolist(), time=round(float(d['time'][i]), 1), none=round(float(d['none'][i]), 1),
                                 newcopies=int(d['newcopies'][i]), prev=d['chosen'][i - 1].tolist() if i > 0 else [])
    return res


def frames(wl, scn, H, method):
    E = evaluate(wl, scn, H); R = _runs[(wl, scn)]; d = E['methods'][method]; out = []
    for f in R['frames']:
        t = f['t']; i = t - E['start']; inside = 0 <= i < len(d['time'])
        out.append(dict(t=t, x=np.round(f['x'], 2).tolist(), y=np.round(f['y'], 2).tolist(), side=f['side'].astype(int).tolist(),
                        s=np.round(f['strength']).astype(int).tolist(), mv=f['moving'].astype(int).tolist(), role=np.asarray(f['role']).astype(int).tolist(),
                        front=np.round(f['front'], 2).tolist(), night=f.get('night', False), hour=f.get('hour'),
                        gets=R['gets'][t].astype(int).tolist(), puts=R['puts'][t].astype(int).tolist(),
                        chosen=d['chosen'][i].tolist() if inside else [], target=d['target'][i].tolist() if inside else [],
                        after=np.round(d['after'][i], 1).tolist() if inside else None, before=np.round(d['before'][i], 1).tolist() if inside else None))
    return dict(km=WORKLOADS[wl]['km'], frames=out)


# ---------------------------------------------------------------- jobs (polled by the browser; more robust than streaming on Windows)
def start_job(wl, scn, H):
    jid = f'{wl}-{scn}-{H}-{time.time():.3f}'; j = dict(msgs=[], done=False, error=None); _jobs[jid] = j
    def put(m):
        j['msgs'].append(m)
        if m.get('kind') == 'log': say(f'  {m["msg"]}')
    def work():
        say(f'run {wl} scenario #{scn}, lead time {H * 0.5:g} min')
        if (wl, scn) in _runs: put(dict(kind='log', msg=f'Scenario {wl} #{scn} already simulated in this session; reusing it'))
        try:
            evaluate(wl, scn, H, put); j['done'] = True; say('  done')
        except Exception as e:
            import traceback; traceback.print_exc(); j['error'] = f'{type(e).__name__}: {e}'; j['done'] = True
    threading.Thread(target=work, daemon=True).start()
    return dict(job=jid)


# ---------------------------------------------------------------- HTTP
def meta():
    return dict(workloads={k: dict(label=v['label'], leads=[h for h in v['leads'] if (LOGS / v['dec'].format(H=h)).exists()], windows=v['windows'], km=v['km'])
                           for k, v in WORKLOADS.items()}, scenarios=EVAL, nodes=N, buckets=NB, k=K, methods=METHODS)


class H(BaseHTTPRequestHandler):
    def log_message(self, fmt, *a):
        if '/api/status' not in self.path and '/api/window' not in self.path: say(f'{self.command} {self.path.split("?")[0]}')

    def send(self, code, body, ctype='application/json'):
        if isinstance(body, (dict, list)): body = json.dumps(body, separators=(',', ':')).encode()
        self.send_response(code); self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store'); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == '/api/meta': return self.send(200, meta())
            if u.path == '/api/run_stream': return self.stream(q['wl'], int(q['scn']), int(q['H']))
            if u.path == '/api/start': return self.send(200, start_job(q['wl'], int(q['scn']), int(q['H'])))
            if u.path == '/api/status':
                j = _jobs.get(q['job']); n = int(q.get('since', 0))
                if j is None: return self.send(404, {'error': 'unknown job'})
                return self.send(200, dict(msgs=j['msgs'][n:], n=len(j['msgs']), done=j['done'], error=j['error']))
            if u.path == '/api/summary': return self.send(200, summary(q['wl'], int(q['scn']), int(q['H'])))
            if u.path == '/api/window': return self.send(200, window_detail(q['wl'], int(q['scn']), int(q['H']), int(q['t'])))
            if u.path == '/api/frames': return self.send(200, frames(q['wl'], int(q['scn']), int(q['H']), q.get('method', 'lstm')))
            f = (WEB / (u.path.lstrip('/') or 'index.html')).resolve()
            if WEB in f.parents or f == WEB / 'index.html':
                if f.is_file():
                    ct = {'.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8',
                          '.json': 'application/json', '.png': 'image/png', '.svg': 'image/svg+xml'}.get(f.suffix, 'application/octet-stream')
                    return self.send(200, f.read_bytes(), ct)
            self.send(404, {'error': 'not found'})
        except Exception as e:
            import traceback; traceback.print_exc(); self.send(500, {'error': f'{type(e).__name__}: {e}'})

    def stream(self, wl, scn, H):
        """Server-sent events: live progress of the generator and the replay, then 'done'."""
        self.send_response(200); self.send_header('Content-Type', 'text/event-stream'); self.send_header('Cache-Control', 'no-store'); self.end_headers()
        qq = queue.Queue()
        def work():
            try:
                evaluate(wl, scn, H, qq.put); qq.put(dict(kind='done'))
            except Exception as e:
                qq.put(dict(kind='error', msg=f'{type(e).__name__}: {e}'))
        cached = (wl, scn) in _runs
        if cached: qq.put(dict(kind='log', msg=f'Scenario {wl} #{scn} already simulated in this session; reusing it'))
        threading.Thread(target=work, daemon=True).start()
        while True:
            m = qq.get()
            try:
                self.wfile.write(f'data: {json.dumps(m)}\n\n'.encode()); self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return
            if m['kind'] in ('done', 'error'): return


if __name__ == '__main__':
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    print(f'FYP demo: open http://127.0.0.1:{port}   (Ctrl+C to stop)')
    ThreadingHTTPServer(('127.0.0.1', port), H).serve_forever()
