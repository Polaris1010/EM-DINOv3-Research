from base8 import *
import traceback
assert not os.getenv('CUDA_VISIBLE_DEVICES')
orig=(Y/'source/original/score9.py').read_text().split('work=history')[0]
exec(orig)
if __name__=='__main__':
 if sys.argv[1]=='test':
  print('CPU scoring import OK',len(V),jobs,scorefile(jobs[0],V[0]))
  sys.exit()
 assert reserve('processor_'+host())
 active=jobs[:4] if host()=='97' else jobs[4:]
 while True:
  pending=False
  for k,m in itertools.product(V,active):
   if scorefile(m,k).exists():continue
   if (Y/'status'/(m+'.failed2')).exists() and not (rel(m,k)/'ready').exists():continue
   if (Y/'status'/('fail_'+m+k)).exists():continue
   pending=True
   if not (rel(m,k)/'ready').exists() or mem()<135:continue
   if not reserve('score_'+m+k):continue
   try:
    calc(m,k)
    assert len(read(scorefile(m,k)))==2
   except Exception:
    dump(Y/'status'/('fail_'+m+k),dict(reason=traceback.format_exc()))
    traceback.print_exc()
   break
  else:
   if not pending:break
   timewait(50)

