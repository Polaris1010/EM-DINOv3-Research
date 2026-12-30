from review import *
trialkeys=[X/'rows'/('IB-16_'+k+'.json') for k in trial]
while not all(p.exists() for p in trialkeys):
 if list((X/'audit').glob('*.err')):raise RuntimeError('pilot failed')
 time.sleep(10)
sizes=[]
for p in trialkeys:
 j=read(p)
 assert j['code']==sha(X/'flow.py') and j['peak']<90
 for tag in 'DM':
  t=j[tag];a=t['stages']
  assert not a['delta'] and len(t['scores'])==3
  assert a['raw_seedN']>=a['drop20'] and a['postCC']>=a['F500_drop']
  for q in t['scores']:
   assert 0<=q['PQ']<=1 and len(q['IDs'])==q['TP']
   assert abs(q['PQ']-(q['SQ'] or 0)*q['RQ'])<1e-10
   assert q['TP']+q['FN']==len(j['ids'])
   assert len(set(q['IDs'])&set(j['smallIDs']))==q['smallTP']
 sizes.append([j['case'],j['seconds'],j['peak'],j['io']])
review('S3-pilot','IB-16 Jurkat 单进程后 Beta、Mossy、Stem 复核。','rows/IB-16* 内部四卷，单测与 15 项锚点，候选和匹配数守恒。'+str(sizes),'仅 Jurkat 上 D500 与 D64 同分，精修后 PQ 微降，不外推。','先各机最多两进程，试验通过后按每机 3 个 CPU 进程上限滚动，保留 30% 内存。')
dump(X/'audit/release',dict(results=sizes,approved=6))
print('PASS',sizes)
