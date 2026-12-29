from tables import *
import hashlib
from collections import defaultdict
import itertools
def verify():
 for f in [a,b,o]:
  for m,v,x in idx:
   for k in ('TP','FN','FP','PQ'):
    val=sum(f[m,v,c][k]*(1/32 if 'pyra' in c else 1/8) for c in V)
    assert abs(f[m,v,x][k]-val)<1e-9
 for m,v,x in idx:
  for c in V:
   d=m,v,c
   t=b[d];assert sum(t[k] for k in ('merge','split','low','miss'))==t['FN']
   assert abs(sum(t[k+'_deficit_pp'] for k in ('fp','fn','shape'))-100*(1-t['PQ']))<1e-7
   h=o[d];assert all(0<=h[k]<=1+1e-9 for k in keys)
   assert h['O3']>=max(h['O1'],h['O2'])-1e-8
   assert abs(h['O5']-load(m,c,v)[0]['pq_no_bg'])<1e-9
 print('Verified 88')
def details():
 print('DEFICIT, XY/Z/major, 4pure/4FN, 3all,6union')
 for k in idx[:4]:
  print(k[0],fmt(b[k],'fp_deficit_pp fn_deficit_pp shape_deficit_pp shareConfirmed sharedFN_ratio'),fmt(b[k[:2]+('pooled',)],'major_XY major_Z major_both major_noncontact fnmulti multiXY multiZ multiTie breakGap missNoSeed overlapNoSeed',0),fmt(o[k],'O4_pure_pp O4_FN_pp O3_all_pp O6_union_pp'))
if __name__=='__main__':verify();details()

