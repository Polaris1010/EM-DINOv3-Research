from pre import *
import fcntl,atexit,threading,traceback
uid='CPU';guard=None
def free(i):
 c=next(x for x in cards() if x['i']==str(i))
 assert not c['pid'] and c['total']-c['free']<400 and c['util']<5,c
 return c['uuid']
def acquire(i):
 global uid,guard
 assert not (node=='99' or (node=='94' and int(i)<2))
 uid=free(i)
 if node=='94':assert i in ['2','3']
 for key in 'ab':
  h=read(X/'resources'/f'{node}_{key}.json')
  assert h['gpu'][int(i)]['uuid']==uid
 l=B.parent/'v77_official_me2_cem'/(uid+'.lck')
 if l.is_file():
  guard=l.open('r');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
 lock=X/'locks'/uid;lock.mkdir()
 save(lock/'owner',dict(pid=os.getpid(),node=node,time=time.time()))
 def release():
  lock.rename(X/'locks'/(uid+'.released.'+str(time.time_ns())))
 atexit.register(release)
 time.sleep(2);assert free(i)==uid
 os.environ['CUDA_VISIBLE_DEVICES']=uid
def trace(task,lock,done):
 path=X/'resources'/('trace_'+task+'.jsonl')
 while not done.is_set():
  r=budget()
  stats=Path('/proc/self/status').read_text().splitlines()
  r.update({a.split(':')[0]:a.split(':')[1].strip() for a in stats if a.startswith(('VmHWM:','RssAnon:','RssFile:','VmRSS:'))})
  r.update(uid=uid,pid=os.getpid(),major=resource.getrusage(0).ru_majflt,pss=call("grep '^Pss:' /proc/"+str(os.getpid())+"/smaps_rollup"),gpu=call("nvidia-smi -i "+uid+" --query-gpu=memory.used --format=csv,noheader,nounits") if uid!='CPU' else '')
  save(lock/'heartbeat',r)
  with path.open('a') as f:f.write(json.dumps(r)+'\n')
  done.wait(40)
def execute(task,cost,fn):
 lock=X/'locks'/task
 if lock.exists():return
 while budget()['safe']<cost or budget()['free']<2500:print('pressure',budget()['safe']);time.sleep(40)
 try:lock.mkdir()
 except FileExistsError:return
 meta=dict(task=task,host=host,uuid=uid,pid=os.getpid(),start=time.time(),run=X.name,cmd=sys.argv,inputs=sha(X/'protocol.yaml'),code=sha(sys.argv[0]))
 save(lock/'owner',meta)
 stop=threading.Event();threading.Thread(target=trace,args=(task,lock,stop),daemon=True).start()
 try:
  fn()
  save(lock/'DONE',dict(meta,end=time.time(),rss=resource.getrusage(0).ru_maxrss/2**20))
 except BaseException:
  save(lock/'FAILED',dict(meta,error=traceback.format_exc()));raise
 finally:stop.set()
