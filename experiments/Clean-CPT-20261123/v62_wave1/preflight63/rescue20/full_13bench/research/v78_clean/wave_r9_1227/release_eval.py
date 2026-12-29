from ext9 import *
host9=host()
idx=int(sys.argv[1])
assert 0<=idx<=3 and reserve('dispatch_'+host9+str(idx))
valonly=host9=='97' and idx==3
own='H-15' if valonly else jobs[idx+(4 if host9=='97' else 0)]
def active(name):
 return subprocess.run(['tmux','has-session','-t','='+name],capture_output=True).returncode==0
while active('r9VAL' if valonly else 'r9'+own) or not good(own):timewait(30)
def idle():
 v=subprocess.check_output(['nvidia-smi','-i',str(idx),'--query-compute-apps=pid','--format=csv,noheader']).strip()
 return not v and mem()>125 and shutil.disk_usage(Y).free>2**40
def missing():
 return any(good(m) and not (rel(m,k)/'ready').exists() and not (Y/'locks'/f'v_{m}_10000_{k}').exists() for m in jobs for k in V)
while True:
 if all((work(m,k)/'READY').exists() for m in arms for k in keys) and all((rel(m,k)/'ready').exists() for m in jobs for k in V):break
 if not idle():timewait(50);continue
 if not valonly and idx<=1 and missing():file='vfast.py'
 elif any(good(m) and not (work(m,k)/'READY').exists() and not (Y/'locks'/('ext_'+m+k)).exists() and (idx==0 or k!='salivary_gland') for m in arms for k in keys):file='xfast.py'
 elif not valonly and missing():file='vfast.py'
 else:timewait(60);continue
 child=subprocess.Popen([sys.executable,'-Bu',str(Y/file),str(idx)])
 print(time.ctime(),file,child.pid,flush=True)
 if child.wait()!=0:raise RuntimeError('worker failed')
 timewait(10)
