"""Upload inputs to the coordinator and build the patched client next to the existing (unchanged) server build."""
import hashlib, subprocess, tarfile
from pathlib import Path
root = Path(__file__).resolve().parent
cfg = root.parent / 'cloud-20261205-042456/ssh.conf'
src = '/root/cloud-four-policy-20261207-122245-build'
dst = '/root/' + root.name + '-build'
def ssh(command, **kw): return subprocess.run(['ssh', '-T', '-F', str(cfg), 'fyp-coord', command], check=True, **kw)
archive = root / 'inputs.tgz'
if archive.exists(): archive.unlink()
with tarfile.open(archive, 'x:gz') as t:
    for p in [root / 'rdma_kv_main.cpp', root / 'protocol.json', *root.glob('*/workload.csv'), *root.glob('*/plan-*.csv')]:
        t.add(p, arcname=p.relative_to(root).as_posix())
sha = hashlib.sha256(archive.read_bytes()).hexdigest()
with archive.open('rb') as f:
    ssh(f'umask 077 && rm -rf {dst} && mkdir {dst} && cd {dst} && cat > inputs.tgz && echo "{sha}  inputs.tgz" | sha256sum -c - && tar xzf inputs.tgz', stdin=f)
cmd = (f'cd {dst} && cp -r {src}/{{include,src,rdma,tests,scripts,CMakeLists.txt}} . && cp rdma_kv_main.cpp rdma/rdma_kv_main.cpp && '
       f'cmake3 -S . -B build -DCMAKE_BUILD_TYPE=Release -DHOTBUCKET_ENABLE_RDMA=ON && cmake3 --build build --target hotbucket_rdma_kv -j2 && sha256sum build/hotbucket_rdma_kv')
with (root / 'build.log').open('wb') as f: ssh(cmd, stdout=f, stderr=subprocess.STDOUT)
print('build ok:', (root / 'build.log').read_text(errors='replace').splitlines()[-1])
