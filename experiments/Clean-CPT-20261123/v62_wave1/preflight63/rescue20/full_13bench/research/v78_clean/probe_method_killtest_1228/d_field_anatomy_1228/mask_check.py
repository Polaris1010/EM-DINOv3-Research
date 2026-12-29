import work,inspect
from work import *
def run(c):
 g,ok=gt(c)
 b,C,d=probs('H-16',c);fg=b>.5;bc=(b>.85)&(C<.5)
 out=np.empty_like(g,dtype='i2');build(g,ok,out)
 dp=np.array(d,order='C');dg=(out&4095).astype('f')/4095
 dg[~ok]=dp[~ok];hy=dp
 s,_,_,_,_,n=load('H-16',c,'V0')
 for k in ['g','ok','fg','bc','hy','dg','dp','s','n','c']:setattr(work,k,locals()[k])
 src=inspect.getsource(calc).replace("save(c+'.'+mode","save('roi_'+c+'.'+mode")
 exec(src,vars(work))
 tasks=[]
 for mode in (['T10_all','T01_all'] if c==V[3] else ['T01_all']):
  p=mp.Process(target=work.calc,args=(mode,));p.start();tasks.append(p)
 for p in tasks:p.join()
if __name__=='__main__':
 for c in [V[3],V[7]]:run(c)

