from pathlib import Path
import os,csv,hashlib,json,subprocess,time
X=Path(__file__).resolve().parent
os.chdir(X)
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not Path('ALL_DONE').exists()
assert not list(Path('errors').iterdir())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(n):return list(csv.DictReader(open(n+'.csv')))
def write(n,s):
 p=Path(n+'.new');p.write_text(s);p.replace(n)
assert Path('seal_cpu.log').read_text().splitlines()[-1].startswith('END 110 ')
assert json.loads(Path('FEATURE_OK').read_text())['hash']==sha('feature_audit_ib.csv')
assert len(read('feature_audit_ib'))==84 and len(read('seal_summary'))==150
assert len(read('seal_by_volume'))==1100 and len(read('anchors'))==110
assert len(read('by_source'))==400 and len(read('gates'))==6
checks=read('anchors')
assert all(all(a[f]=='PASS' for f in ['V0','B1','B3','V15']) for a in checks)
assert '复核保真代价' in Path('REPORT.md').read_text()
prev=X.parent/'diag_r10_postproc_mitoem2_1229'
files=['prepare.py','features.py','evaluate.py','report.py','finish.py','verify.py','interpret.py','FEATURE_OK','REPORT.md','seal_cpu.log','seal_feat.log','seal_score.log']
files+=sorted(p.name for p in X.glob('*.csv'))
files+=sorted('records/'+a['model']+'_'+a['case']+'.pkl' for a in checks)
assert len(set(files))==len(files)
write('SHA256SUMS',''.join(sha(p)+'  '+p+'\n' for p in files))
subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],check=True)
out=dict(status='ALL_DONE',server='.99',CUDA_VISIBLE_DEVICES='',models=10,cases=11,seeds=2,source_count=8,views=1100,IB_audit_instances=len(read('ib_instances')),sha=sha('SHA256SUMS'),prev=sha(prev/'SHA256SUMS'),time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
print(out)
write('ALL_DONE',json.dumps(out)+'\n')
