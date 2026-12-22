"""Write paired receipts only on close-write events. No GPU operations."""
from pathlib import Path
import os,sys,ctypes,select,csv,hashlib,json,time
import numpy as np
from audit import load,check,r
names=['N0_BCD_10k','P0_FG1_BCD_10k','N2_FG0_BCD_10k','FG1_BCD_10k']
logs=[r/n/'trace.jsonl' for n in names]
def prefix(a,n):
    return hashlib.sha256(''.join(t['data_sha']+str(t['source'])+str(t['target']) for t in a[:n]).encode()).hexdigest()
def summary(n):
    check(n,True)
    baseline=load(r.parent/'N0cos29_10k/trace.jsonl',n)
    data=[]
    for name,path in zip(names,logs):
        a=load(path,n)
        row=dict(model=name,n=n,recorded_steps=a[-1]['actual'],sha256=prefix(a,n),match_history=sum(t['data_sha']==u['data_sha'] and t['source']==u['source'] for t,u in zip(a,baseline)))
        row.update({k:float(np.mean([t[k] for t in a])) for k in ('L_B','L_C','L_D','loss')})
        row.update({k+'_last':a[-1][k] for k in ('L_B','L_C','L_D','loss')})
        row.update({k:max(t[k] for t in a) for k in ('global_preclip','peak_reserved_GiB','peak_allocated_GiB')})
        row.update(elapsed_s=a[-1]['seconds'],s_per_update_last20=(a[-1]['seconds']-a[-21]['seconds'])/20)
        data.append(row)
    with (r/f'first{n}.csv').open('x',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(data[0]))
        w.writeheader();w.writerows(data)
    print(time.ctime(),'PASS',n,flush=True)
libc=ctypes.CDLL(None)
fd=libc.inotify_init1(0)
assert fd>=0
for path in logs:assert libc.inotify_add_watch(fd,os.fsencode(path),8)>=0
for target in (100,200):
    while min(len(load(p,target)) for p in logs)<target:
        if not select.select([fd],[],[],600)[0]:raise TimeoutError('no updates for 10 min')
        os.read(fd,65536)
    summary(target)
