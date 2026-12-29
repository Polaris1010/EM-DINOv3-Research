from improved import *
def optimize(task):
 m,c,v=task
 a,b,o=improved(task)
 s,g,t,p,S,n=load(m,c,v);key=m+'_'+c
 ar=np.load(key+'.ids.npz');z=ar['z' if v=='V0' else 'z1']
 af,sf=json.loads((D/(key+'.iface')).read_text())
 assert all(2*h!=n[i] for q in p.values() for i,h in q.items())
 for category,dirs in [('O1',{'XY','both'}),('O2',{'Z'}),('O3',{'XY','Z','both','noncontact'})]:
  targets=defaultdict(set)
  for w in af:
   if w['shared'] and w['direction'] in dirs and w['j'] in p:targets[w['j']].update((w['i'],w['l']))
  sets={}
  for j,ids in targets.items():
   q=p[j];eligible={i for i in ids if q[i]*2>n[i]}
   if not eligible:continue
   choices=[]
   for cut in [set(),eligible]+[eligible-{i} for i in sorted(eligible)]:
    size=int(z[j])-sum(q[i] for i in cut)
    if not size:continue
    new=sum(q[i]/n[i] for i in cut)
    best=max((h/(size+n[i]-h) for i,h in q.items() if i not in cut),default=0)
    choices.append((new+(best if best>=.5 else 0),len(cut),cut))
   sets[j]=choices
  pq=s['PQ']
  for _ in range(20):
   opts={j:max(w,key=lambda h:2*h[0]-pq*h[1]) for j,w in sets.items()}
   gain=sum(u[0]-sets[j][0][0] for j,u in opts.items())
   new= (s['PQ']*(s['GT']+s['pred'])+2*gain)/(s['GT']+s['pred']+sum(w[1] for w in opts.values()))
   if abs(pq-new)<1e-12:break
   pq=new
  p3={};z3={};k=len(z)
  for j,q in p.items():
   cut=opts[j][2] if j in opts else set()
   p3[j]={i:h for i,h in q.items() if i not in cut}
   z3[j]=int(z[j])-sum(q[i] for i in cut)
   for i in cut:
    k+=1;p3[k]={i:q[i]};z3[k]=q[i]
  check=2*match(g,p3,n,z3)[1]/(len(n)+s['bgFP']+len(p3))
  assert abs(check-pq)<1e-10 and pq>=s['PQ']-1e-9
  o[category+'_opt']=check;o[category+'_opt_pp']=100*(check-s['PQ'])
 return a,b,o
if __name__=='__main__':
 import extra
 extra.make=optimize
 extra.emit()

