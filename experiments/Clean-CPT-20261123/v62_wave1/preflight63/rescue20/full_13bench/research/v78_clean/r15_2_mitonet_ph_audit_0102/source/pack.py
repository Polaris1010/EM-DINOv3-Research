from core import *
import datetime
assert not os.environ.get('CUDA_VISIBLE_DEVICES')
assert not (Path('ALL_DONE').exists() or Path('PARTIAL').exists())
start=1798881642
d=read('summary.json')
assert d['status']=='COMPUTATION_COMPLETE' and d['PH_GATE']=='PASS'
assert len(tab('audit/ph_pixel_check.csv'))==660
assert len(tab('f5/per_plane.csv'))==1320 and len(tab('ph_2x2x2_factorial.csv'))==76
assert len(tab('mitonet_42cell_reconciliation.csv'))==42 and len(tab('audit/recount.csv'))==412
assert len(tab('audit/stages.csv'))==8
p=read('audit/pred_validated.json')
assert sha('audit/prediction_sha.txt')==p['sha'] and p['count']==836
pred={Path(j[66:]):j[:64] for j in Path('audit/prediction_sha.txt').read_text().splitlines()}
assert all(f.stat().st_mtime<=Path('audit/pred_validated.json').stat().st_mtime for f in pred)
assert len(pred)==836 and sum(f.stat().st_size for f in pred)==p['size']
assert len(list(Path('f5/instance_masks').glob('*.npz')))==660
assert len(list(Path('beta_overlays').glob('*.png')))==9
assert len(list(Path('f5').glob('PH-*/*.npy')))==330
assert all(p.is_dir() and '.released.' in p.name for p in Path('locks').glob('GPU-*'))
assert time.time()<start+4*3600
def files():
 for f in sorted(Path('.').rglob('*')):
  if not f.is_file() or f.parts[0] in {'logs','locks','tmp','pred'}:continue
  if f.name in ('ALL_DONE','PARTIAL','SHA256SUMS.txt') or f.suffix in ('.part','.tmp'):continue
  assert not f.is_symlink() and X in f.resolve().parents
  yield f
print('Hash lightweight and PH files',time.ctime())
a={f:sha(f) for f in files()}
for f in pred:a[f]=pred[f]
assert not any(k.suffix in ('.pt','.pth','.ckpt') for k in a)
f=Path('SHA256SUMS.txt');t=f.with_suffix('.part')
t.write_text(''.join(a[k]+'  '+str(k)+'\n' for k in sorted(a)));t.replace(f)
sp.run(['sha256sum','--check','--quiet',str(f)],check=True)
assert time.time()<start+14400
save('ALL_DONE',dict(status='COMPUTATION_COMPLETE',scope='R15.2 only. Frozen PaperSpec adapter. Publication identity unverified. T4 conditional no metadata.',utc=time.strftime('%F %T',time.gmtime()),elapsed_seconds=time.time()-start,sha256=sha(f),files=len(a)))
print('ALL_DONE',read('ALL_DONE'))
