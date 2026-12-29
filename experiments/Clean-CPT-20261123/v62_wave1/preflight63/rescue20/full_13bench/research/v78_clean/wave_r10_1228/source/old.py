from core import *
Y=Path(os.environ['w']);Q=Path(os.environ['b']);E=Path(os.environ['e'])
rd=lambda p:list(csv.DictReader(p.open()))
h=rd(Q/'validation/per_case.csv')
evid={x['model']:x for x in rd(Q/'audit/checkpoints.csv') if x['step']=='10000'}
mm=rd(Q/'attribution/morphology.csv')
assert set(x['case'] for x in mm)==set(V)
sm=[x for x in mm if int(x['small'])]
print('gt',len(mm),len(sm),len(set(x['source'] for x in sm)),sum(int(x['complete']) for x in sm))
rows=[]
for g,pq in zip(['H','PH','HM','PHM'],[[5937,6122,6398,6574],[5443,5337,6191,6159],[5878,6123,6552,6661],[5600,5199,6270,6093]]):
 for j in range(2):
  m=g+'-'+str(15+j);home=(E if m=='H-15' else Q)/'training'/m
  rr=[i for i in h if i['model']==m];assert len(rr)==22
  z=[v for k in V for v in read(Q/'score'/(m+'_'+k+'.json'))]
  assert len({(v['case'],v['volume']) for v in z})==22
  for l,view in enumerate(('V0','V15')):
   tt=[x for x in z if x['volume']==view]
   assert {x['case'] for x in tt}==set(V)
   assert sum(x['GT'] for x in tt)==len(mm)
   for x in tt:
    r0,=[t for t in rr if t['case']==x['case'] and t['volume']==view]
    assert abs(float(r0['PQ'])-x['PQ'])<1e-10 and r0['marker']==x['marker']
   q=mean([mean([x['PQ'] for x in tt if x['source']==s]) for s in set(x['source'] for x in tt)])
   print(m,view,q,abs(q-pq[j+2*l]*1e-4)<.00005)
   rows.append(dict(model=m,view=view,macro8=q,macro11=mean([x['PQ'] for x in tt]),anchor=pq[j+2*l]*.0001))
  table(Y/'audit/reference.csv',rows)
  cfg=read(home/'config10000.json')
  wt=sha(home/'iteration_10000.pth')
  assert cfg['seed']==20261015+j and cfg['half'] and not cfg['cap']
  if m in evid: assert wt==evid[m]['weight']
  pair=read(home/'paired10000.json')
  assert pair['ME2']==7500 and pair['CEM']==2500
  dump(Y/'audit'/('anchor_'+m+'.json'),dict(cfg=cfg,checkpoint=wt,paired=pair,checked=m in evid))
dump(Y/'audit/anchors_ok',rows)

