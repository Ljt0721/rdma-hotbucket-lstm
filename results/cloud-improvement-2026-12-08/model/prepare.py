"""Development study on generated mixed-regime workloads. Run once per output directory."""
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

root = Path(__file__).resolve().parent
repo = root.parent / 'rdma-hotbucket-lstm'
prior = root.parent / 'cloud-four-policy-20261207-122245'
sys.path.insert(0, str(repo))
from ml.granularity_replay import count_workload, forecast_exports
from ml.replica_survival import make_network, features
from ml.screen_forecasters import csv_rows, write_json, digest
from ml.shared_rule_forecasts import select_candidates

torch.set_num_threads(1)
torch.manual_seed(20261208)
windows = 64
periods = list(range(6, windows - 2))
models = ['no-action', 'reactive-matched', 'recent-window', 'survival-lstm', 'rw-floor',
          'regime-gate', 'selected-model', 'merged-no-action', 'merged-rw']
order = []
rng = random.Random(8120800)
for block in range(-1, 5):
    draw = models.copy()
    rng.shuffle(draw)
    for model in draw:
        order.append(dict(block=block, case='mixed', model=model, label=f'b{block+1}-mixed-{model}'))
write_json(root/'protocol.json', dict(order=order, cases=['mixed'], models=models,
    train_seeds=list(range(8100,8132)), validation_seeds=list(range(8200,8208)),
    offline_test_seeds=list(range(8300,8312)), cloud_seed=8400, threshold=8,
    selection='minimum validation mean absolute error on usable GETs per window; each seed a distinct trace',
    cloud='One new synthetic mixed trace, one warmup and five shuffled paired blocks. Merged policies only enable read coalescing; logical load accounting retained.'))

def trace(seed, payload=False):
    rng = random.Random(seed)
    keys = list(range(1000,1256))
    rows = []
    def add(w, op, k=0):
        value = (f'{k}-{w}'.encode().ljust(4096,b'.').hex()
                 if payload and op in ('CREATE','UPDATE') else '')
        rows.append(dict(index=len(rows),window=w,operation=op,key=k,value_hex=value))
    for k in keys: add(0,'CREATE',k)
    remaining = 0
    hot = 0
    slow_first = rng.randrange(2)
    for w in range(windows):
        add(w,'WINDOW')
        if w % 16 == 0: remaining = 0
        if remaining == 0:
            hot = rng.choice([k for k in keys if k%80 != hot%80])
            remaining = rng.randint(5,10) if (w//16+slow_first)%2 else 1
        remaining -= 1
        for i in range(64):
            if i == 32: add(w,'UPDATE',rng.choice(keys))
            add(w,'GET',hot if rng.random()<.8 else rng.choice(keys))
        if w%4==3: add(w,'UPDATE',hot)
        if w%8==7:
            k=rng.choice(keys)
            add(w,'DELETE',k); add(w,'GET',k); add(w,'CREATE',k)
    return rows

def observations(rows):
    counts=count_workload(rows,80,windows)
    prefix=np.zeros((windows,80))
    seen=set()
    for r in rows:
        w,b=r['window'],r['key']%80
        if r['operation']=='WINDOW': seen=set()
        elif r['operation']=='GET' and b not in seen: prefix[w,b]+=1
        elif r['operation']!='GET': seen.add(b)
    observations=[]
    for w in periods:
        history=counts[w-6:w]
        hot=history[:,:,0].argmax(axis=1)
        same=(hot[1:]==hot[:-1])
        for b in select_candidates(history):
            if counts[w-1,b,1]: continue
            y=0.
            for t in range(w,w+3):
                y+=prefix[t,b]
                if counts[t,b,1]: break
            series=history[:,b,:].T.copy()
            observations.append((w,b,series,same,y/3))
    return counts,observations

def arrays(obs):
    series=np.stack([v[2] for v in obs])
    x,scale=features(series)
    same=np.stack([v[3] for v in obs])
    return torch.from_numpy(x),torch.from_numpy(scale),torch.tensor([v[4] for v in obs],dtype=torch.float32),series,same

splits={}
for name,seeds in [('train',range(8100,8132)),('validation',range(8200,8208)),('test',range(8300,8312))]:
    obs=[]; ids=[]
    for seed in seeds:
        _,batch=observations(trace(seed))
        obs.extend(batch);ids.extend([seed]*len(batch))
    splits[name]=(arrays(obs),ids,obs)
    np.savez_compressed(root/(name+'-examples.npz'),seed=ids,window=[v[0] for v in obs],
        bucket=[v[1] for v in obs],history=np.stack([v[2] for v in obs]),same=np.stack([v[3] for v in obs]),truth=[v[4] for v in obs])

x,s,y,_,_=splits['train'][0]
nets={}
for kind in ['lstm','mlp']:
    for width in (16,32):
        torch.manual_seed(42)
        net=make_network(kind,6,width)
        opt=torch.optim.Adam(net.parameters(),lr=.003)
        for epoch in range(1,33):
            for idx in torch.randperm(len(y)).split(64):
                opt.zero_grad()
                loss=torch.nn.functional.smooth_l1_loss(net(x[idx])*s[idx],y[idx],beta=5)
                loss.backward()
                opt.step()
            if epoch in (8,32):
                import copy
                key=f'{kind}-{width}-{epoch}'
                nets[key]=copy.deepcopy(net).eval()
                torch.save(net.state_dict(),root/(key+'.pt'))
model_dir=repo/'results/gpu-runtime-2026-11-29/severe1024-models'
bundle=torch.load(model_dir/'lstm-seed42.pt',weights_only=True,map_location='cpu')
old=make_network('lstm',6).eval()
old.load_state_dict(bundle['state'])

def predictions(a, only=None):
    x,s,y,series,same=a
    rw=np.maximum(0,2*series[:,0,-1]-series[:,0,-2])
    gate=rw * same[:,-3:].any(axis=1)
    out={'recent-window':rw,'regime-gate':gate}
    with torch.inference_mode():
        if only is None or only=='old-lstm':
            z=old(x)
            out['old-lstm']=((torch.expm1(z) if bundle['loss']=='log-asymmetric' else z)*s/3).numpy()
        for key,net in nets.items():
            if only is not None and only not in (key,key+'-blend'): continue
            estimate=(net(x)*s).numpy()
            out[key]=estimate
            out[key+'-blend']=(estimate+gate)/2
    return out

def evaluate(split):
    a,ids,obs=splits[split]
    truth=a[2].numpy()
    preds=predictions(a)
    csv_rows(root/(split+'-predictions.csv'),[dict(seed=ids[i],window=v[0],bucket=v[1],truth=float(truth[i]),
        **{k:float(p[i]) for k,p in preds.items()}) for i,v in enumerate(obs)])
    return {k:float(np.abs(v-truth).mean()) for k,v in preds.items()}

val=evaluate('validation')
selected=min(val,key=val.get)
write_json(root/'selection.json',dict(selected=selected,validation_mae=val))
write_json(root/'offline-test.json',evaluate('test'))
case=root/'mixed'
inputs=case/'inputs'
inputs.mkdir(parents=True)
rows=trace(8400,True)
counts,obs=observations(rows)
csv_rows(inputs/'workload.csv',rows)
plan=json.loads((prior/'persistent/inputs/plan.json').read_text())
np.savez_compressed(inputs/'offered_counts.npz',counts=counts)
plan.update(windows=windows,seed=8400,decision_windows=periods,scope='Mixed regime development pilot',workload_sha256=digest(inputs/'workload.csv'),counts_sha256=digest(inputs/'offered_counts.npz'))
write_json(inputs/'plan.json',plan)
forecast_exports(case,model_dir,plan,counts)
for label in ('regime-gate','selected-model'):
    output=[]
    for w in periods:
        h=counts[w-6:w]
        buckets=select_candidates(h)
        if not buckets: continue
        start=time.perf_counter()
        hot=h[:,:,0].argmax(axis=1)
        sample=[(w,b,h[:,b,:].T.copy(),hot[1:]==hot[:-1],0.) for b in buckets]
        if label=='regime-gate':
            pred=[max(0,2*h[-1,b,0]-h[-2,b,0])*any(sample[0][3][-3:]) for b in buckets]
        else: pred=predictions(arrays(sample),selected)[selected]
        ms=(time.perf_counter()-start)*1000
        output.extend(dict(window=w,bucket=b,predicted_gets=float(p),confidence=1.,prediction_ms=ms) for b,p in zip(buckets,pred))
    folder=case/'forecasts'/label
    folder.mkdir()
    csv_rows(folder/'forecasts.csv',output)
print(selected, val[selected], json.loads((root/'offline-test.json').read_text())[selected])
