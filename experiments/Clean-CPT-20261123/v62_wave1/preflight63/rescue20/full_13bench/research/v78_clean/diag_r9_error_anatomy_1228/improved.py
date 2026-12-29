from extra import *
def improved(task):
 m,c,v=task;u=m+'_'+c
 a,b,o=make(task)
 s,g,t,p,S,n=load(m,c,v)
 z=np.load(u+'.ids.npz')['z' if v=='V0' else 'z1']
 af,sf=json.loads((D/(u+'.iface')).read_text())
 rows=[w for w in af if w['shared'] and w['major'] and z[w['j']]>0]
 b['majorFN']=len({i for w in rows for i in (w['i'],w['l']) if i not in t})
 for key,directions in [('O1',{'XY','both'}),('O2',{'Z'}),('O3',{'XY','both','noncontact','Z'})]:
  parts=defaultdict(set)
  for w in rows:
   if w['direction'] in directions:parts[w['j']].update((w['i'],w['l']))
  p3={};z3={};new=len(z)
  for j,q in p.items():
   if j not in parts:p3[j]=q;z3[j]=int(z[j]);continue
   part=parts[j];anchor=top({i:q[i] for i in part})
   left=part-{anchor}
   p3[j]={i:h for i,h in q.items() if i not in left}
   z3[j]=int(z[j])-sum(q[i] for i in left)
   for i in left:
    new+=1;p3[new]={i:q[i]};z3[new]=q[i]
  pq=2*match(g,p3,n,z3)[1]/(len(n)+s['bgFP']+len(p3))
  o[key+'_major']=pq;o[key+'_major_pp']=100*(pq-s['PQ'])
 return a,b,o
if __name__=='__main__':
 import extra
 extra.make=improved
 extra.emit()

