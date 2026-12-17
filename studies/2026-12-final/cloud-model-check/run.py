"""Run the pre-registered order on the cloud nodes. Resumable: finished labels in completed.jsonl are skipped."""
import concurrent.futures as cf, hashlib, json, shlex, subprocess
from pathlib import Path
root = Path(__file__).resolve().parent; base = root.parent
cfg = base / 'cloud-20261205-042456/ssh.conf'
dst = '/root/' + root.name; build = '/root/' + root.name + '-build'
server_binary = '/root/cloud-four-policy-20261207-122245-build/build/hotbucket_rdma_kv'
server_hash = hashlib.sha256((base / 'cloud-four-policy-20261207-122245/kv.bin').read_bytes()).hexdigest()
client = build + '/build/hotbucket_rdma_kv'
client_hash = (root / 'build.log').read_text(errors='replace').splitlines()[-1].split()[0]; assert len(client_hash) == 64
proto = json.loads((root / 'protocol.json').read_text())
done = set()
if (root / 'completed.jsonl').exists():
    done = {json.loads(l)['label'] for l in (root / 'completed.jsonl').read_text().splitlines() if l.strip()}
roles = ['coord', 'a', 'b', 'c']; ips = ['192.168.1.236', '192.168.1.239', '192.168.1.241']; coord_ip = '192.168.1.242'
class Shell:
    def __init__(self, role):
        self.role = role
        self.proc = subprocess.Popen(['ssh', '-T', '-F', str(cfg), '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=15',
                                      '-o', 'ServerAliveCountMax=2', 'fyp-' + role, 'bash -s'], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=(root / (role + '-ssh.log')).open('ab'))
    def call(self, cmd):
        marker = '__FYP_STATUS__'
        self.proc.stdin.write((cmd + '\nprintf "' + marker + '%d\\n" "$?"\n').encode()); self.proc.stdin.flush(); lines = []
        for line in self.proc.stdout:
            val = line.decode(errors='replace').rstrip()
            if val.startswith(marker):
                if int(val[len(marker):]): raise RuntimeError(f'{self.role}: {cmd}: {lines[-20:]}')
                return '\n'.join(lines)
            lines.append(val)
        raise RuntimeError(f'{self.role} SSH ended: {lines[-20:]}')
    def close(self): self.proc.stdin.close(); self.proc.wait(timeout=20)
nodes, guards = {}, {}
def stop(role): return nodes[role].call('if test -n "${srv:-}"; then kill "$srv" 2>/dev/null || true; wait "$srv" 2>/dev/null || true; unset srv; fi')
def start(i, label):
    role = roles[i + 1]; port = 17800 + i
    args = [server_binary, 'server', '--port', str(port), '--node-id', str(i), '--nodes', '3', '--buckets', str(proto['setup']['buckets']), '--bind-ip', ips[i]]
    log = f'{dst}/{label}/server-node-{i}.log'
    return nodes[role].call(f'mkdir -p {dst}/{label} && {{ {shlex.join(args)} > {log} 2>&1 & srv=$!; }} && for t in {{1..150}}; do grep -q kv_server_ready {log} && break; kill -0 "$srv" || break; sleep .1; done; grep -q kv_server_ready {log}')
def command(row):
    seg = row['segment']
    return [client, 'replay', '--nodes', '3', '--buckets', str(proto['setup']['buckets']), '--output-dir', f'{dst}/{row["label"]}',
            '--trace', f'{build}/{seg}/workload.csv', '--policy', 'plan', '--plan-file', f'{build}/{seg}/plan-{row["arm"]}.csv',
            '--plan-ttl', '1', '--read-batch-size', str(proto['setup']['read_batch']), '--coalesce-reads', '0',
            '--endpoint', f'{ips[0]}:17800', '--endpoint', f'{ips[1]}:17901', '--endpoint', f'{ips[2]}:17902']
# per-run summary computed on the coordinator: read time per window (sum of distinct read batches), replica installs
AWK = ("awk -F, 'NR>1 && $3==\"GET\" && $2>=1 && !seen[$12]++ {t[$2]+=$10} END{for (w in t) print w\",\"t[w]}' {d}/operations.csv | sort -t, -k1,1n; "
       "echo __EVENTS__; tail -n +2 {d}/events.csv")
try:
    for role in roles:
        s = Shell(role); nodes[role] = s
        info = s.call('hostname && rdma link && sha256sum ' + (client if role == 'coord' else server_binary))
        if (client_hash if role == 'coord' else server_hash) not in info or 'ACTIVE' not in info: raise ValueError(info)
        (root / (role + '-ready.log')).write_text(info); s.call(f'umask 077 && mkdir -p {dst}')
    for i, role in enumerate(roles[1:]):
        rule = f'INPUT -p tcp --dport {17800 + i} ! -s {coord_ip}/32 -m comment --comment {root.name} -j DROP'
        nodes[role].call('iptables -w -I ' + rule); guards[role] = rule
    coord = nodes['coord']
    wanted = {f'{build}/{s}/workload.csv': v['workload_sha256'] for s, v in proto['segments'].items()}
    wanted.update({f'{build}/{s}/plan-{a}.csv': x['plan_sha256'] for s, v in proto['segments'].items() for a, x in v['arms'].items()})
    actual = coord.call('sha256sum ' + ' '.join(map(shlex.quote, wanted)))
    assert {l.split()[1]: l.split()[0] for l in actual.splitlines()} == wanted, 'input hash mismatch'
    (root / 'verified-inputs.json').write_text(json.dumps(wanted, indent=1))
    (root / 'runs').mkdir(exist_ok=True); (root / 'commands').mkdir(exist_ok=True)
    with cf.ThreadPoolExecutor(3) as pool:
        for n, row in enumerate(proto['order']):
            label = row['label']
            if label in done: continue
            futures = [pool.submit(start, i, label) for i in range(3)]
            try:
                for f in futures: f.result()
                cmd = command(row); (root / 'commands' / (label + '.json')).write_text(json.dumps(cmd, indent=1))
                coord.call(f'timeout 120s {shlex.join(cmd)} > {dst}/{label}/stdout.log 2> {dst}/{label}/stderr.log')
                msg = coord.call(f'grep -E "^(batch_elapsed_ms|copies|failures|verified_gets|parallel_read_batches|replica_gets)=" {dst}/{label}/stdout.log')
                vals = dict(x.split('=', 1) for x in msg.splitlines())
                if vals.get('failures') != '0': raise ValueError(msg)
                assert int(vals['copies']) == proto['segments'][row['segment']]['arms'][row['arm']]['copies'], 'copy count differs from plan'
                summary = coord.call(AWK.replace('{d}', f'{dst}/{label}'))
                (root / 'runs' / (label + '.txt')).write_text(summary)
                with (root / 'completed.jsonl').open('a') as f: f.write(json.dumps(dict(**row, outputs=vals)) + '\n')
                print(f'[{n + 1}/{len(proto["order"])}] {label} batch_ms={vals["batch_elapsed_ms"]} copies={vals["copies"]}', flush=True)
            finally:
                for f in futures:
                    try: f.result()
                    except Exception: pass
                for role in roles[1:]: stop(role)
finally:
    for role, rule in guards.items():
        try: stop(role); nodes[role].call('iptables -w -D ' + rule); (root / (role + '-cleanup.log')).write_text('service stopped and temporary rule removed')
        except Exception as e: print('cleanup problem on', role, e)
    for s in nodes.values():
        try: s.close()
        except Exception: pass
