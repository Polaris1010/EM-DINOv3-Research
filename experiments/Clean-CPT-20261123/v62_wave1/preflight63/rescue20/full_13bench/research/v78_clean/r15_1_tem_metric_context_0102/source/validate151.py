from core import *
from collections import defaultdict,Counter
from statistics import mean,stdev
from pathlib import Path
P=Path('f5')
rows=[]
def check(key,observed,expected,unit='keys'):
 ok=observed==expected
 rows.append(dict(item=key,observed=observed,expected=expected,unit=unit,result='PASS' if ok else 'FAIL'))
 assert ok,(key,observed,expected)
def reviewed(s,a):
 return any(r['stage']==s and r['action']==a for r in map(json.loads,open('audit/stage_reviews.jsonl')))
def end(stage,hyp,alt,inp,dec,lim,after):
 if not reviewed(stage,'end'):log(stage,'end',hyp,alt,inp,dec,lim,after)
plan=read('audit/plan.yaml')
assert os.environ['CUDA_VISIBLE_DEVICES']==''
A=tab(P/'effects.csv')
def at(m,v='R7',pol='native',s='mean'):
 return next(t for t in A if t['GTpolicy']==pol and t['seed']==s and t['metric']==m and t['view']==v+'-2D-V0')
x=at('I_context');v=at('I_context','R0');i=at('I_context',pol='split4')
end('F5',f"R7 interaction {x['pp']} pp, R0 {v['pp']}, island-split {i['pp']}. Common planes, 8 source clusters and 3 paired seeds.",'Volume preprocessing may retain context. Decoder interaction, empty planes and natural multiple islands can alter interpretation.',['f5/summary.csv','f5/effects.csv','f5/coverage.csv','f5/gt_islands.csv','f5/cluster_sensitivity.csv','f5/pair_hashes.csv'],'PASS','Engineering and matched-plane checks only. No PH arm. No TEM counterfactual.','validate keys and manuscript claims')
if not reviewed('S7','start'):log('S7','start','Verify release by key identity, common denominators, checkpoint and center invariants, independent metric paths',' a matching aggregate can conceal substituted cases, scores or receipts',['audit/plan.yaml','f5/SHA256SUMS','f4/text_checks.csv','f3/gap_decomposition.csv'])
files=tab('audit/published.csv')
check('signed published R15 files',sum(sha(R/r['name'])==r['sha'] for r in files),len(files))
base=[r for r in tab('registry.csv') if r['track']!='F5']
check('frozen R15 manifest',len({(q['model'],q['case'],q['view']) for q in base}),3480)
check('verified R15',sum(x['verified']=='True' for x in base),3479)
check('only missing R15 receipt',[(r['model'],r['case']) for r in base if r['verified']!='True'],[('uSAM2-APG','me2-pyra_test01')])
for path,n in {'f1/trace':15,'f1/tensor_checks':2560,'f1/stage_hashes':256,'f2/image_checks':100,'f2/decode_audit':2800,'f3/unit_tests':12,'f3/per_image':2800,'f3/slice_comparison':222,'f3/m5_diagnostic':200,'f3/paper_cells':42,'f4/r15_recomputed':6944,'f4/manuscript_check':654,'f4/extended_check':834,'f4/text_checks':52,'f4/release_sensitivity':628,'f4/native_recovered':51,'f6/tem_exposure':800,'f5/per_plane':3960,'f5/planes':55,'f5/pair_hashes':495,'f5/gt_islands':55,'f5/per_source':576,'f5/per_seed':72}.items():
 check(path,len(tab(path+'.csv')),n)
for file in ('r15_recomputed','manuscript_check','extended_check','text_checks'):
 check(file+' nonmatches',sum(q['verdict']!='MATCH' for q in tab('f4/'+file+'.csv')),0)
check('TEM integer/dimension checks',max(float(t['M2max']) for t in tab('f3/pq_dimension.csv'))<=1e-10,True)
check('R15 release TP difference',sum(abs(int(t['tp_delta'])) for t in tab('f4/release_sensitivity.csv')),0)
check('M1 vs M0',max(float(t['max_error']) for t in tab('f3/per_image.csv'))<=1e-10,True)
for l in (P/'SHA256SUMS').read_text().splitlines():
 h,n=l.split('  ');check('frozen '+n,sha(P/n),h,'sha256')
p=tab(P/'pair_hashes.csv')
for r in p:assert r['CNN_REAL']==r['CNN_REPEAT']==r['center_sha'] and r['VFM_REAL']==r['VFM_REPEAT'] and r['checkpoint']==plan['weight_sha'][r['model']]
check('F5 pairs',len(set((r['model'],r['case'],r['native']) for r in p)),495)
s=tab(P/'per_plane.csv');reg=base[:]; hashes={(r['model'],r['case'],r['z']):r for r in p}
for q in s:
 value=hashes[q['model'],q['case'],q['z']]
 reg.append(dict(model=q['model'],case=q['case'],view=q['view'],track='F5',mode=q['context'],state='DOUBLE_EMPTY_NA' if not q['PQ'] else 'SCORED',verified=True,GTpolicy=q['GTpolicy'],grid_z=q['z'],native_z=q['native'],output=value[q['context']],checkpoint=value['checkpoint']))
check('F5 main scoring views',len({(r['model'],r['case'],r['z'],r['context'],r['view']) for r in s if r['GTpolicy']=='native'}),1980)
write('registry.csv',reg)
resource=[]
for f in sorted(Path('resources').glob('*.json')):
 r=read(f)
 for c in r['gpu']:
  resource.append(dict(snapshot=f.name,time=r['time'],cpu=r['cpu'],A=r['A'],safe=r['safe'],free_disk=r['free'],**c))
for f in Path('locks').glob('GPU-*/owner'):
 q=read(f)
 for t in tab(P/'cost.csv'):
  if int(q['gpu']['i'])+15==int(t['seed']):
   resource.append(dict(snapshot='F5 cost',time=q['time'],PID=q['pid'],**q['gpu'],**t))
write('resources.csv',resource)
check('F5 GPU model accounting',sum(x['snapshot']=='F5 cost' for x in resource),9)
check('no R15.1 .94 or .96 resource use',len({q['node'] for q in resource}-{'91','92','95','97','98','99'}),0)
check('3d native M4 missing by design',len(tab('f3/per_volume.csv'))-len(tab('f3/slice_comparison.csv')),18)
write('audit/checks.csv',rows)
print(len(rows),len(reg),len(resource))
print('I_context',x)
print('GT',i)
print('R0',v)
print([(q['case'],q['z'],q['double_empty']) for q in tab(P/'coverage.csv') if q['common']=='False'])

