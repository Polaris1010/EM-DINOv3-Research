import os,json,hashlib,time,threading,math
from pathlib import Path
w=Path(__file__).parent
r=Path(os.environ['r'])
dirs=[r/'C0_FG1_10k']+[w/(j+'_FG1_10k') for j in ['R01','R10','R11','C9']]+[w/'N0_10k']
fields='data_sha target source lr'.split()
def read(d):
 rows=[]
 with (d/'trace.jsonl').open() as f:
  for line in f:
   if line.endswith('\n'):rows.append(json.loads(line))
 return rows
hist=read(dirs[0])
while True:
 rows=[hist]+[read(d) for d in dirs[1:]]
 n=min(map(len,rows))
 hashes=[hashlib.sha256(json.dumps([tuple(t[k] for k in fields)for t in seq[:n]]).encode()).hexdigest() for seq in rows]
 assert hashes[0]==hashes[1] and len(set(hashes[2:]))==1
 stats={}
 for d,seq in zip(dirs,rows):
  assert all(i==t['actual']==t['update'] and all(math.isfinite(t[k]) for k in ('loss','L_B','L_C','L_D','global_preclip')) for i,t in enumerate(seq,1))
  t=seq[-1]
  stats[d.name]=dict(steps=len(seq),last_s_per_step=(t['seconds']-seq[-min(len(seq),101)]['seconds'])/max(1,min(len(seq)-1,100)),peak=t['peak_reserved_GiB'],loss=t['loss'],time=t['seconds'])
 receipt=dict(common=n,hash=hashes,stats=stats,utc=time.time())
 tmp=w/'progress.tmp';tmp.write_text(json.dumps(receipt));tmp.replace(w/'progress.json')
 print(time.ctime(),n,[len(a) for a in rows],flush=True)
 if n==10000:break
 threading.Event().wait(180)

