"""Headroom probe on TRAINING scenarios only: oracle vs last vs ewma at several leads (no learned models)."""
import sys,numpy as np
sys.argv=['x','--data',sys.argv[1] if len(sys.argv)>1 else 'scenarios_v4','--no-lstm']
src=open('bf_gate4.py').read().split("T0 = time.time()")[0]; ns={'__file__':'bf_gate4.py'}; exec(src,ns)
ids=[int(x) for x in (sys.argv[2:] if False else [])] or [0,1]
for N in (16,32):
  for H in (5,10,20,60,120):
    acc={}
    for s in ids:
        Gt,Pt=ns['load_both'](s); P=ns['predictions'](Gt,H,0.3,np.zeros(73),None,['oracle','last','ewma'])
        for n,p in P.items(): acc.setdefault(n,[]).append(ns['score'](Gt,Pt,p,N,200)[1])
    m={n:np.mean(v) for n,v in acc.items()}
    print(f'N={N} H={H:3d} ({H/2:g} min) rw: oracle {m["oracle"]:.4f} last {m["last"]:.4f} ewma {m["ewma"]:.4f}  gap(oracle-last) {100*(m["oracle"]-m["last"]):.2f} pp')
