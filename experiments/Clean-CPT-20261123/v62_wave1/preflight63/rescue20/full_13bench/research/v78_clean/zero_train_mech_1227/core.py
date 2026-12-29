import sys,os,csv,json,hashlib,time,math,itertools,pickle,subprocess,fcntl
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
U=Path(os.environ['a'])
F,H,Z,R,D,O=[Path(os.environ[k]) for k in 'fhzrdo']
sys.path.insert(0,str(F/'v76/ME2_official_dev_23_11'))
import revised_sources as rs
V=rs.fold['val']
assert V==sorted(['me2-'+n+'_val01' for n in 'beta jurkat macro mossy podo sperm stem'.split()]+['me2-pyra_val0'+str(i) for i in range(1,5)])
M={'15':(H,'R11'),'10':(H,'R10'),'16':(Z,'R11b'),'P':(Z,'P0')}
T=R/'prepared/Dataset962_BCFull/nnUNetPlans_3d_fullres'
B=Path('rescue20/bcd10k').resolve()
def name(m):return M[m][1]+'_FG1_10k'
def ck(m):return M[m][0]/name(m)/'iteration_10000.pth'
def folder(m,k):
 assert k in V
 return M[m][0]/'val'/(name(m)+'_'+k)
def spacing(k):return np.array(rs.cases[k]['header_spacing_nm_zyx'].split('×'),float)
def gt(k,train=False):
 assert k in (rs.fold['train'] if train else V)
 a=[np.asarray(rs.nib.load(p).dataobj).T for p in rs.paths(k)[1:]]
 return np.ascontiguousarray(a[0]),(np.ascontiguousarray(a[1]>0) if len(a)>1 else np.ones(a[0].shape,bool))
def read(p):return json.loads(p.read_text())
def dump(p,v):
 q=p.with_name(p.name+'.'+str(os.getpid())+'.tmp')
 q.write_text(json.dumps(v,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x),allow_nan=False));q.replace(p)
def table(p,rows):
 if not rows:return
 q=p.with_suffix('.tmp')
 with q.open('w') as fp:
  w=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
 q.replace(p)
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True).encode()).hexdigest()
def sha(p):return rs.sha(p)
def cached(m,k):return [np.load(folder(m,k)/f'{i}.npy',mmap_mode='r') for i in range(3)]
def props(k):return pickle.load((T/(k+'.pkl')).open('rb'))
def img(k):
 assert k in V
 return np.load(T/(k+'.npy'),mmap_mode='r')[0]
def mean(a):return float(np.mean(a)) if len(a) else None
def rate(x,y):return x/y if y else None
def host():return {'mira-4090-7':'97','mira-4090-9':'99'}[os.uname().nodename]
