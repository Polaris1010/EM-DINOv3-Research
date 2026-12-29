from work import *
def invalid(c):
 b,x,d=probs('H-16',c)
 if not cases[c]['mask']:return dict(case=c,unknown=0,support=0,candidate=0)
 bad=np.ascontiguousarray(np.asarray(nib.load(dev/Path(cases[c]['mask']).name).dataobj).T)==0
 assert bad.shape==b.shape
 i=np.flatnonzero(bad);sel=b.ravel()[i]
 j=i[sel>.85]
 return dict(case=c,unknown=len(i),support=int((sel>.5).sum()),candidate=int(((x.ravel()[j]<.5)&(d.ravel()[j]>.25)).sum()))
if __name__=='__main__':
 with ProcessPoolExecutor(4) as pool:
  rows=list(pool.map(invalid,V));save('unknown_roi.csv',rows);print(rows)

