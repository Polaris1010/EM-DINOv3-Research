from ext9 import *
big='salivary_gland'
assert host() in ('97','99') and reserve('late9_'+host())
def freejobs(k):
 return [m for m in arms if good(m) and not (work(m,k)/'READY').exists() and not (Y/'locks'/('ext_'+m+k)).exists()]
while freejobs(big):
 if any(freejobs(k) for k in keys if k!=big) or mem()<330 or shutil.disk_usage(Y).free<2**40:
  timewait(80);continue
 for j in (1,2,3):
  if subprocess.check_output(['nvidia-smi','-i',str(j),'--query-compute-apps=pid','--format=csv,noheader']).strip():continue
  print(time.ctime(),host(),j,freejobs(big),mem(),flush=True)
  sys.argv=[__file__,str(j)]
  s=(Y/'xfast.py').read_text()
  assert "if k=='salivary_gland' and (i!=0 or mem()<210):continue" in s
  s=s.replace("if k=='salivary_gland' and (i!=0 or mem()<210):continue","if k!='salivary_gland' or mem()<320:continue")
  exec(compile(s,__file__,'exec'),{'__name__':'__main__','__file__':__file__})
  sys.exit()
 timewait(50)
