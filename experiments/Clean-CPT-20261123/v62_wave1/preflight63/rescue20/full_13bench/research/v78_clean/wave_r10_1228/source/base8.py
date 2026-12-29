from core import *
assert 'EM_STAGE2_RMS_CAP' not in os.environ;E=Path(os.environ['e'])
Y=Path(os.environ['w'])
def claim(i):
 import gpu
 gpu.claim(i)
 assert not list((Y/'status').glob('stop_'+host()+str(i)))
 gpu.init()
 return gpu
def review(stage,state,claim,evidence,alt,limit,decision):
 rev=read(U/'audit/modules.json')
 r=dict(stage=stage,time=time.time(),status=state,hypothesis=claim,evidence=evidence,strong_counter=alt,limits=limit,next=decision,modules=rev,reviewer='single manual protocol + automated checks')
 dump(Y/'audit'/(stage+'_'+state+'.json'),r)
def names(k):
 assert k in V
 return k
jobs=['HN-15', 'HN-16', 'IB-15', 'IB-16', 'PIB-15', 'PIB-16', 'ZIB-15', 'ZIB-16']
def cap(m):return 0
def path(m):return Y/'training'/m
def meta(m):return dict(job=m,cap=cap(m),half=True,mask=False,peak=not m.startswith('HN'),zib=m.startswith('Z'),hn=True,seed=20261000+int(m[-2:]),encoder='P0' if m.startswith('P') else 'Clean-C0_100k')
def require(m):
 if cap(m):os.environ['EM_STAGE2_RMS_CAP']=str(float(cap(m)))
 else:os.environ.pop('EM_STAGE2_RMS_CAP',None)
def verify(m,x):
 assert x==meta(m) and float(os.getenv('EM_STAGE2_RMS_CAP',0))==cap(m)
def rel(m,k):return Y/'cache'/(m+'_'+names(k))
def scorefile(m,k):return Y/'score'/(m+'_'+names(k)+'.json')
def reserve(n):
 try:(Y/'locks'/n).mkdir()
 except FileExistsError:return False
 dump(Y/'locks'/n/'owner',dict(host=host(),pid=os.getpid(),time=time.time()))
 return True
