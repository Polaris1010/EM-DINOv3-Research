from official import *
import sys,multiprocessing as mp
W=Path(os.environ['w']); old=Path(os.environ['old'])
assert W==Path.cwd() and W.name=='d_field_anatomy_1228'
def save(name,rows):
 with (W/(name+'.part')).open('x',newline='') as h:
  u=csv.DictWriter(h,fieldnames=list(rows[0]));u.writeheader();u.writerows(rows)
 os.link(W/(name+'.part'),W/name)
code=(old/'cd_cpu.py').read_text()
exec(code[code.index('from scipy.sparse'):code.index('def one(')])
ref={(i['case'],i['mode'],i['view']):i for i in read(old/'oracle_cases.csv') if i['case'] in V and i['mode'] in ('O00','O01')}
assert len(ref)==44
modes=['T10_fg','T10_all','T01_fg','T01_all','T11']
def calc(mode):
 seedD,terrain={'T10_fg':(hy,dp),'T10_all':(dg,dp),'T01_fg':(dp,hy),'T01_all':(dp,dg),'T11':(dg,dg)}[mode]
 seeds,count=nd.label(bc&(seedD>.25),np.ones((3,3,3)),output=np.int32)
 drop(seeds,20);seeds[~fg]=0
 h=edges(g,seeds);counts=Counter(j for i,j in h)
 shared=len({i for i,j in h if counts[j]>1})/len(n)
 sh=hashlib.sha256(seeds).hexdigest()
 pred=cc3d.connected_components(bounded_bcd(terrain,seeds,fg),connectivity=6,out_dtype=np.uint32)
 del seeds
 big=np.bincount(pred.ravel());pred[~ok]=0
 z=np.bincount(pred.ravel());h=edges(g,pred)
 del pred
 rows=[]
 for v in ['V0','V15']:
  p={j:int(jj) for j,jj in enumerate(z) if j and jj and (v=='V0' or big[j]>=s['K'])}
  ov={(i,j):l for (i,j),l in h.items() if j in p}
  hit=matching(n,p,ov,50)
  pq=2*sum(a for j,a in hit.values())/(len(n)+len(p))
  row=dict(case=c,mode=mode,view=v,PQ=pq,shared=shared,bgFP=len(p)-len({j for i,j in ov}),merge=sum(t>1 for t in Counter(j for i,j in ov).values()),split=sum(t>1 for t in Counter(i for i,j in ov).values()),TP=len(hit),FP=len(p)-len(hit),FN=len(n)-len(hit),hash=sh)
  if mode=='T11':
   for k in 'PQ shared merge split TP FP FN'.split():
    y=float(ref[c,'O01',v][k])
    assert abs(row[k]-y)<1e-8,(c,v,k,row[k],y)
    if k=='PQ':row[k]=y
  rows.append(row)
 save(c+'.'+mode+'.csv',rows);print(c,mode,time.ctime(),flush=True)

