from review import *
import statistics
os.chdir(X)
assert not Path('ALL_DONE').exists() and not list(Path('audit').glob('*.err'))
def load(k):return rows(X/(k+'.csv'))
rr=load('registry'); pc=load('per_case')
assert len(rr)==len(pc)==660
assert {(r['model'],r['case'],r['path']) for r in rr}=={(r['model'],r['case'],r['variant']) for r in pc}==set(itertools.product(models,V,paths))
assert len(load('stage_counts'))==len(load('audit/anchor_equivalence'))==220
assert len(load('transition_counts'))==770 and len(load('anchor_GT_IDs'))==4224
assert sum(1 for _ in open('gt_transitions.csv'))==1+3347*70
for n in [8,11]:
 summary=load('macro'+str(n))
 assert len(summary)==195
 for r in summary:
  m,v=r['model'],r['path']
  if v not in paths:continue
  ms=[m] if m in models else [m+'-15',m+'-16']
  for f in ['PQ','mSA','Dice','Recall','small','bgFP','TP','FP','FN']:
   def recalc(model):
    by=defaultdict(list)
    for z in pc:
     if z['model']==model and z['variant']==v and z[f]!='':
      by[z['source'] if n==8 else z['case']].append(float(z[f]))
    if f in ['bgFP','TP','FP','FN']:return sum(sum(g) for g in by.values())
    if n==8 and f=='small':assert len(by)==6
    return statistics.mean(statistics.mean(g) for g in by.values())
   assert abs(statistics.mean(recalc(t) for t in ms)-float(r[f]))<1e-10
assert len(load('paired_effects'))==(35+12+180)*3*21
for p,j in [(P,'PREV'),(S,'SEAL')]:
 assert sha(p/'SHA256SUMS')==read(p/'ALL_DONE')['sha']
 for line in (p/'SHA256SUMS').read_text().splitlines():
  a,b=line.split('  ',1)
  assert sha(p/b)==a,b
rep=Path('REPORT.md').read_text()
assert '官方' in rep and '\ufffd' not in rep
review('S3','按模型、种子、case 与 GT 身份配对，独立核准锚点与两种宏平均。','registry.csv 660/660；audit/anchor_equivalence.csv 220；gt_transitions.csv 234290；全体 3347、小实例 894、Stem 小 678。','分数相同未必同分区，B2 旧图不可恢复。TP 净差不足以标识误删。','以原 GT ID 严格匹配并保留 Lost 和 Gained。')
review('S4','主比较为 500 阈值、强制精修及同清理下 BC 与 BCD。',Path('interpretation.md').read_text(),'两臂支持域不同；灰度膨胀偏好大 ID，精修无独立官方 binary，不能单独归因于 EDT 或 D。','完整内部移植表，SEAL 不变。无训练或新阈值。')
assert set(json.loads(s)['stage'] for s in F.read_text().splitlines())=={'S0','S1','S2','S3-pilot','S3','S4'}
files=[f for f in Path('.').rglob('*') if f.is_file() and f.parts[0] not in ('tmp','logs','locks','ALL_DONE','SHA256SUMS','PARTIAL')]
f=Path('SHA256SUMS')
f.write_text(''.join(sha(t)+'  '+str(t)+'\n' for t in sorted(files)))
subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],check=True)
dump(Path('ALL_DONE'),dict(keys=660,sha=sha(f),time=time.time(),refs=220,models=10,hosts=sorted(set(r['host'] for r in rr))))
print(read(Path('ALL_DONE')))
