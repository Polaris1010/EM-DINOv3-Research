from scores8 import *
while not (Y/'logs/r8warm99.log').read_text().rstrip().endswith('COMPLETE') or not all(scorefile('A'+str(i),k).exists() for i in range(4) for k in (V[0],V[3],V[-1])):timewait(80)
rows=[]
for h in ('N','P','15','16'):
 m='orig'+h
 f=H/'N0_10k/iteration_10000.pth' if h=='N' else ck(h)
 cs=sha(f)
 for k in V:
  src0=H/'val'/('N0_10k_'+k) if h=='N' else folder(h,k)
  r=read(src0/'READY')
  assert r['checkpoint']==cs and r['case']==k
  dst=rel(m,k);dst.mkdir(exist_ok=True)
  for j in range(3):
   p=src0/f'{j}.npy';t=dst/p.name
   if not t.exists():t.symlink_to(p)
   assert t.resolve()==p.resolve() and t.is_file()
  if not (dst/'ready').exists():dump(dst/'ready',dict(sec=r['cost']['seconds'],peak=r['cost']['peak_gpu'],meta=r))
  if not scorefile(m,k).exists():
   while mem()<140:timewait(90)
   if reserve('hist'+m+k):calc(m,k)
  for x in read(scorefile(m,k)):
   rows.append(dict(model=m,case=k,checkpoint=cs,original_code=r['code'],volume=x['volume'],rescored=x['PQ'],input=str(src0),valid='R8 directly re-read; Pyra01 guard may differ from historic' if k=='me2-pyra_val01' else 'R8 directly re-read'))
  table(Y/'validation/history_comparability.csv',rows)
