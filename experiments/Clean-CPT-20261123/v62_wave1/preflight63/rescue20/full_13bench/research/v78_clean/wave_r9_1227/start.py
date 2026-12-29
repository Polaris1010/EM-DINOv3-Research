from base8 import *
from plan import timewait
m=sys.argv[1]
assert m in jobs and host()==('99' if jobs.index(m)<4 else '97')
assert reserve('wait_'+m)
idx=jobs.index(m)%4
target=next(r['uuid'] for r in csv.DictReader((Y/'GPU_MAP.csv').open()) if r['role']==m)
while not (Y/'status/release').exists():timewait(20)
assert sha(Y/'drive9.py')==read(Y/'status/release')['source']
while True:
 v,a=subprocess.check_output(['nvidia-smi','-i',str(idx),'--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(', ')
 assert v==target
 if int(a)>20000 and not subprocess.check_output(['nvidia-smi','-i',v,'--query-compute-apps=pid','--format=csv,noheader']).strip():break
 print('occupied',flush=True);timewait(60)
dump(Y/'status'/(m+'.launch'),dict(pid=os.getpid(),host=host(),gpu=idx,uuid=v,free=a,time=time.time()))
os.environ.pop('EM_STAGE2_RMS_CAP',None)
os.execv(sys.executable,[sys.executable,'-Bu',str(Y/'drive9.py'),m])
