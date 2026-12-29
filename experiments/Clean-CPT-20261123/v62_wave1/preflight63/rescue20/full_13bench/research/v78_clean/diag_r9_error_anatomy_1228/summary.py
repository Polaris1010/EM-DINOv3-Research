import opt,extra
from opt import *
def finish(task):
 a,b,o=optimize(task)
 s,g,t,p,S,n=load(*task)
 gain=[(n[i]-sum(y.values()))/n[i] for i,y in g.items() if i not in t and (not y or not S[i]) and 2*sum(y.values())<=n[i]]
 nn=s['GT']+s['pred']
 o['O6_union']=(s['PQ']*nn+2*sum(gain))/(nn+len(gain))
 o['O6_union_pp']=100*(o['O6_union']-s['PQ'])
 o['O6_union_new']=len(gain)
 assert o['O6_union']+1e-10>=o['O6']
 for i in ['O1','O2','O3']:
  for tail in ('','_pp'):
   o[i+'_all'+tail]=o[i+tail];o[i+tail]=o[i+'_opt'+tail]
 for bad in ['XY_only','Z_only','mixed','remote','split_axis']:b.pop(bad,None)
 return a,b,o
if __name__=='__main__':
 extra.make=finish
 extra.emit()

