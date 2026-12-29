from pathlib import Path
import os, difflib
w=Path(os.environ['w'])
s=w/'source'
def patch(name, changes):
 f=s/(name+'.py')
 original=f.read_text()
 t=original
 for old,new in changes:
  assert t.count(old)==1,old
  t=t.replace(old,new)
 dest=s/(name+'_sq.py')
 compile(t,str(dest),'exec')
 with dest.open('x') as stream:stream.write(t)
 diff.extend(difflib.unified_diff(original.splitlines(True),t.splitlines(True),f.name,dest.name))
diff=[]
patch('aggregate10',[
('assert abs(aa-bb)<1e-8 and abs(i-h-((n-h)+(i-n)))<1e-8',"""assert abs(aa-bb)<1e-8
      if np.isfinite(n):assert abs(i-h-((n-h)+(i-n)))<1e-8
      else:assert metric=='SQ' and sd=='15', (meta0,n)"""),
("avg['seed']='mean'", """avg['seed']='mean'
 avg.loc[a.groupby(['level','view','key','metric','contrast','unit']).value.count().to_numpy()!=2,'value']=np.nan""")])
patch('post10',[('from aggregate10 import *','from aggregate10_sq import *'),("session='r10c_'+m","session=x.get('session','')")])
patch('controller10',[
('from post10 import *','from post10_sq import *'),
("reserve('writer10')","reserve('writer10_sq')"),
("data=status()", """try:data=status()
  except OSError as e:
   if e.errno!=116:raise
   time.sleep(6)
   data=status()"""),
("assert vv.error.abs().max()", """assert vv.loc[vv.metric=='PQ',['error','chain']].notna().all().all()
 assert vv.error.abs().max()""")])
with (s/'writer_sq.patch').open('x') as fp:fp.writelines(diff)
with (w/'audit/writer10_error.json').open('xb') as fp:fp.write((w/'PARTIAL').read_bytes())

