from core import *
cfg=read(U/'protocol.json')
rho={m:read(U/'status'/('rho'+m+'.json'))['rho'] for m in M}
def jobs(m):
 a=50.58/rho[m]
 return ['unit','a008','a005','an008','a01','a025','a05','a0'] if m in ['10','15'] else ['unit','mid','up']
def mult(m,j):
 a=50.58/rho[m]
 return dict(unit=1,a008=.08,a005=.05,an008=-.08,a01=.1,a025=.25,a05=.5,a0=0,mid=math.sqrt(a),up=a).get(j,1)
phases=['A','Bx','By','Bxy','ABAB','ABBA']
def order(m):
 return jobs(m)+([] if m=='10' else phases)
def key(m,k,j):return m+'_'+j+'_'+k
def base(m,j):return 'A' if j in phases else 'unit'
def root(m,k,j):return U/'cache'/key(m,k,j)
def result(m,k,j):return U/'score'/(key(m,k,j)+'.json')
def fingerprint(m,k,j):
 return digest([cfg['weights'][m],k,cfg['inputs'][k],j,mult(m,j),cfg['sources'],cfg['protocol'],sha(U/'infer.py'),sha(U/'gpu.py'),'absolute resampled Z nearest left tie patch origin XY / original F BF16'])
def valorder():return sorted(V,key=lambda x:('beta' not in x and 'mossy' not in x,x))
def finite(p):
 if not np.isfinite(p).all():raise FloatingPointError('nonfinite')
def mem():return int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])/1024**2
def timewait(s):
 import threading
 threading.Event().wait(s)
def guard(k):
 l=U/'locks'/k
 l.mkdir();dump(l/'owner',dict(host=host(),pid=os.getpid(),start=time.time()))
def stamp(p):return hashlib.sha256(memoryview(np.ascontiguousarray(p)).cast('B')).hexdigest()
