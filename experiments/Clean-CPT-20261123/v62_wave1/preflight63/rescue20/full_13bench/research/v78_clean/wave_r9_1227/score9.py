from details import *
history=['C4-15','M4-15','H-15']
s=(E/'scores8.py').read_text().split("if __name__")[0]
s=s.replace("drop(seeds,20);seeds","drop(seeds,20);flt=overlaps(seeds);seeds").replace(' del seeds',' detail=probs(gt,ok,b,c,d,raw,flt,hh);earlier={}\n del seeds')
s=s.replace('  g=graph.gt',"""  graph9(m,k,v,graph,hits,detail,earlier,sp)
  if v=='V0':earlier=hits
  g=graph.gt""")
s=s.replace("  cost=read(p/'ready')","  if m in history:p=E/'cache'/(m+'_'+k)\n  cost=read(p/'ready')")
s=s.replace(' dump(scorefile(m,k),rows)',""" if m in history:
  for old,new in zip(read(E/'score'/scorefile(m,k).name),rows):
   for f in ('marker','TP','FP','FN','PQ','small','GT'):assert old[f]==new[f],(f,old[f],new[f])
 dump(scorefile(m,k),rows)""")
exec(s)
work=history if sys.argv[1]=='hist' else jobs
while True:
 pending=False
 for k,m in itertools.product(V,work):
  if scorefile(m,k).exists():continue
  pending=True
  if m not in history and not (rel(m,k)/'ready').exists():continue
  if mem()<135 or not reserve('score_'+m+k):continue
  try:calc(m,k)
  except Exception:
   dump(Y/'status'/('fail_'+m+k),dict(reason=traceback.format_exc()));raise
  break
 else:
  if not pending:break
  timewait(50)
