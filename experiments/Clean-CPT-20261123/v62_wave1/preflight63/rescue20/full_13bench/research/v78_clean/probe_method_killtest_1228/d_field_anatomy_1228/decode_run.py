from work import *
import work
def run(c):
 print(c,'read',time.ctime())
 g,ok=gt(c)
 if ok is None:ok=np.ones_like(g,bool)
 b,C,d=probs('H-16',c)
 out=np.empty_like(g,dtype='i2');build(g,ok,out)
 dg=(out&4095).astype('f')/4095
 del out
 dp=np.array(d,order='C')
 fg=b>.5;bc=(b>.85)&(C<.50)
 assert dp.shape==g.shape and np.isfinite(dp).all()
 hy=np.where(g>0,dg,dp)
 s,_,_,_,_,n=load('H-16',c,'V0')
 for k in ['g','ok','fg','bc','hy','dg','dp','s','n','c']:setattr(work,k,locals()[k])
 assert s['K']==math.ceil(15e6/np.prod(np.array(cases[c]['header_spacing_nm_zyx'].split('×'),float)))
 print(c,'begin',time.ctime(),g.shape)
 jobs=[]
 for mode in modes:
  if (W/(c+'.'+mode+'.csv')).exists():continue
  q=mp.Process(target=calc,args=(mode,));q.start();jobs.append(q)
 for q in jobs:q.join()
 print(c,'end',[q.exitcode for q in jobs],time.ctime())
def lane(ix):
 for i in ix:
  p=mp.Process(target=run,args=(V[i],));p.start();p.join()
if __name__=='__main__':
 mp.set_start_method('fork',force=True)
 print(V)
 tasks=[mp.Process(target=lane,args=(ix,)) for ix in [[4],[5,10],[1,2],[0,6],[3,7],[8,9]]]
 for t in tasks:t.start()
 for t in tasks:t.join()

