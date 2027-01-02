from core import *
from pathlib import Path
import re
status={'EXECUTION':'PARTIAL','METRIC_REPRODUCTION':'R15_MATCH, publication attribution INCONCLUSIVE','CEM_TEM_MATCH':'Z_MATCH_XY_DIFFERENT','CONTEXT_EVIDENCE':Path('f5/conclusion.txt').read_text().strip(),'FAIRNESS':'UNKNOWN acquisition overlap, protocols differ','REVIEW':'completed within available evidence, single audit','R15_APG_SNAPSHOT':'NOT_IN_SIGNED_SNAPSHOT, live state not inspected','keys':{'historical_views':3479,'f5_inputs':990,'f5_native_views':1980,'f5_split4_views':1980,'defined_native':1944,'common_planes':54},'gaps':['MitoNet publication code revision, author predictions and full same-version S1/S6 unavailable','M4 for MitoNet ZS/FT and AIS cannot be reconstructed for six volumes each','51 native 3D results available as receipts, incomplete per-checkpoint exposure evidence']}
for folder in ['source','audit','paper','logs','f1','f2','f3','f4','f5','f6']:assert Path(folder).is_dir()
assert not Path('ALL_DONE').exists()
save('STATUS.json',status)
Path('PARTIAL').write_text('\n'.join(status['gaps'])+'\n')
revs=list(map(json.loads,open('audit/stage_reviews.jsonl')))
if not any(r['stage']=='S7' and r['action']=='end' for r in revs):
 log('S7','end','Input keys, signed sources, counts and paired identities verified. Main tables retained. See STATUS for unavailable evidence.','Same-source context and missing original partitions limit interpretation',['audit/checks.csv','REPORT.md','f5/effects.csv','STATUS.json','registry.csv'],'INCONCLUSIVE','Original publication gap unresolved, APG remains outside scope','freeze, no new inference or external write')
revs=list(map(json.loads,open('audit/stage_reviews.jsonl')))
for k in ['S0','F1','F2','F3','F4','F5','F6','S7']:
 assert all(any(r['stage']==k and r['action']==a and r['modules'] and r['inputs'] for r in revs) for a in (['start','mid','end'] if k in ('F3','F5') else ['start','end']))
assert all(t['result']=='PASS' for t in tab('audit/checks.csv'))
files=[p for p in sorted(Path('.').rglob('*')) if p.is_file() and not p.is_symlink() and p.parts[0] not in ['tmp','locks'] and p.name not in ['PARTIAL','ALL_DONE'] and str(p)!='SHA256SUMS' and '__pycache__' not in p.parts and 'runs' not in p.parts]
assert all(p.resolve().is_relative_to(X) for p in files)
Path('SHA256SUMS').write_text(''.join(sha(p)+'  '+str(p)+'\n' for p in files))
print('entries',len(files),'bytes',sum(p.stat().st_size for p in files))

