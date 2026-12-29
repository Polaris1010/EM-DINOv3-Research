from core import *
import difflib,shutil
Q=Path(os.environ['b']);Y=Path(os.environ['w']);P=Y/'source';E=Path(os.environ['e'])
jobs=['HN-15','HN-16','IB-15','IB-16','PIB-15','PIB-16','ZIB-15','ZIB-16']
def src(f):
 return (Q/f).read_text()
patch=[]
def put(n,t,orig=''):
 compile(t,n,'exec')
 dst=P/n
 if not dst.exists() or dst.read_text()!=t:
  assert not (Y/'status/release').exists()
  dst.write_text(t)
 if orig:patch.extend(difflib.unified_diff(orig.splitlines(True),t.splitlines(True),fromfile='R9/'+n,tofile='R10/'+n))
def change(s,x,y):
 assert s.count(x)==1,x
 return s.replace(x,y)
for k in ['switches.py','details.py','fix8.py','source/original/interfaces.py','source/patched/interfaces.py']:
 put(k.removeprefix('source/'),src(k))
for k in ['base8.py','drive9.py','v9.py','score9.py','source/patched/H-16.py','source/patched/PH-15.py','source/patched/H-16.generator.py']:
 put('original/'+Path(k).name,src(k))
for fn in [R/'cem.py',R/'pyra.py',Path('real_fusion.py'),Path('alignment.py'),Path('../fusion_check.py'),U/'infer.py',U/'core.py',U/'gpu.py',U/'plan.py',U/'metrics2.py',E/'scores8.py',O/'score.py',B/'decode.py']:
 put('original/'+fn.name,fn.read_text())
s=src('base8.py').replace("os.environ['b']","os.environ['w']")
s=s[:s.index('jobs=[')]+'jobs='+repr(jobs)+'\n'+s[s.index('def cap'):]
s=s.replace("mask='M-' in m","mask=False,peak=not m.startswith('HN'),zib=m.startswith('Z'),hn=True")
put('base8.py',s,src('base8.py'))
c=(R/'cem.py').read_text().split("if __name__")[0].replace('    return x,torch.from_numpy(y)',"""    assert ids.max()<32768
    _ids.append(torch.from_numpy(ids.astype('i2')))
    return x,torch.from_numpy(y)""").replace('def batch(i,b):',"""_ids=[]
def batch(i,b):
    _ids.clear()""")
put('cem10.py',c,(R/'cem.py').read_text())
s=src('source/patched/H-16.generator.py').split("s=Path('rescue20")[0]
s=s.replace("from control9 import weighted","from loss10 import calc as margin,touch as touch10")
s=s.replace(" exec(src,scope)",''' src=src.replace("seg_all = np.zeros(self.seg_shape, dtype=np.int16)","seg_all = np.zeros((self.batch_size, 2, *self.seg_shape[2:]), dtype=np.int16)")
 src=src.replace("seg = seg[this_slice]", """seg = seg[this_slice]
        if str(i) in training_keys:
            rawid = np.load(id_dir/(str(i)+'.npy'), mmap_mode='r')
            seg = np.concatenate((seg,rawid[this_slice[1:]][None]),axis=0)
        else:
            assert str(i) in validation_keys
            seg = np.concatenate((seg,np.zeros_like(seg)),axis=0)""")
 assert 'rawid =' in src and '2, *self.seg_shape' in src
 scope.update(training_keys=set(fold['train']),validation_keys=set(fold['val']),id_dir=Y/'cache')
 dump(out/'loader.json',dict(actual=src))
 exec(src,scope)''')
put('loader10.py',s,src('source/patched/H-16.generator.py'))
d=src('drive9.py')
d=d[:d.index('launcher=')]
d=d[:d.index('def edit8')]+d[d.index('def mask_end8'):]
d=d.replace("'99' if slot<4 else '97'","'97' if slot<4 else '99'").replace("t.n%13==0","(t.n+1)%20==0")
d=d.replace("Path(os.environ['e'])/'training'/('H-15' if jid.endswith('15') else 'C4-16')", "Path(os.environ['b'])/'training'/('PH-15' if jid.endswith('15') else 'H-16')")
d=d.replace("gpu8=claim(slot%4);gpu8.U=Y","import guard10;gpu8=guard10.device(jid);gpu8.U=Y")

d=d.replace("print('PAIR8',rec,flush=True)", """idhash=hashlib.sha256(''.join(q['idsha'] for q in log).encode()).hexdigest()
 dump(out/f'ids{i}.json',idhash)
 for other in jobs:
  pth=Y/'training'/other/f'ids{i}.json'
  if other.endswith(jid[-2:]) and pth.exists():assert read(pth)==idhash
 print('PAIR10',rec,flush=True)""")
d+="""
from switches import sampling,distance
import cem10 as cem,hashlib
X=R
tag=jid+'_FG1_10k'
arm78='N1' if jid.startswith('P') else 'N2'
sys.argv=[str(X/'train77.py'),arm78,tag]
sys.path.insert(0,str(X))
sm='S1'
def vitsha(v):
 h=hashlib.sha256()
 for n,vv in v.named_parameters():
  assert not vv.requires_grad
  h.update(n.encode());h.update(vv.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
 return h.hexdigest()
"""
launcher=(Z/'run.py').read_text()
d+=launcher[launcher.index('def sampler'):launcher.index('def paired(')]
d+="""
paired=paired8
__file__=str(X/'train77.py')
for pp in (Y/'source/loader10.py',Y/'source/patched'/(jid+'.py')):
 exec(compile(pp.read_text(),str(pp),'exec'))
"""
put('train10.py',d,src('drive9.py'))

for m in jobs:
 a=src('source/patched/'+('H-16' if m.endswith('16') else 'PH-15')+'.py')
 assert a.replace('20261015','20261016')==src('source/patched/H-16.py')
 t=change(a,'reset()\ndef digest','reset()\ninitial_vit=vitsha(vit)\ndump(out/"encoder_initial.json",initial_vit)\ndef digest')
 t=change(t,'for w,raw,t in zip(weights,outs,targets):','for level,(w,raw,t) in enumerate(zip(weights,outs,targets)):')
 t=t[:t.index('                if hasattr(self')]+'''                if l.requires_grad and hasattr(self,'ids10'):
                    c2=self.domain10=='cem'
                    ids0=self.ids10.to(l.device,non_blocking=True) if level==0 else None
                    known=None
                    if spec['zib'] and c2:
                        if level==0:
                            vv=ok.bool()
                            self.known10=((touch10(ids0,vv,True)|(vv&(ids0==0)))&(y[:,2]==0))[:,l.shape[2]//2]
                        else:
                            known=torch.zeros_like(ok,dtype=torch.bool)
                            known[:,l.shape[2]//2]=F.interpolate(self.known10.float()[:,None],l.shape[-2:],mode='nearest-exact')[:,0].bool()
                    dist,diag=margin(p,y,ok,ids0,c2,level,spec['peak'],spec['zib'],known=known)
                    self.metrics10.append(diag)
'''+t[t.index('                components=components+w'):]
 t=change(t,'            import cem\n            batch=cem.batch(self.n//4,batch)',"""            batch=cem.batch(self.n//4,batch)
            ids=torch.zeros_like(batch['target'][0][:,0])
            ids[:,ids.shape[1]//2]=torch.stack(cem._ids)
            self.loss.domain10='cem'
        else:
            assert batch['target'][0].shape[1]==2
            ids=batch['target'][0][:,1].clamp_min(0).contiguous()
            self.loss.domain10='me2'
        batch['target']=[t[:,:1].contiguous() for t in batch['target']]
        self.loss.ids10=ids
        self.loss.metrics10=[]""")
 t=t[:t.index('        sample.update(dynamics')]+"""        sample.update(dynamics=self.last8,terms=torch.stack(self.loss.metrics10).cpu().tolist(),idsha=digest(ids))
        assert np.isfinite(sample['terms']).all()
"""+t[t.index('        mask_end8()'):]
 t=change(t,'        log.append(r)',"""        assert self.n==i
        if i<=100:

            old=json.loads(next(ref100))
            for ky in ('source','data_sha','target','aug','crop','lr','update'):
                assert json.dumps(old[ky],sort_keys=True)==json.dumps(r[ky],sort_keys=True),(ky,i)
        if i==100:
            assert self.init_sha==ref200['cnn'] and self.finit==ref200['initfusion']
            dump(out/'prefix100.json',dict(n=i,peak=r['peak_allocated_GiB'],s=r['seconds'],check=True))
        log.append(r)""")
 t=change(t,'trainer.run_training()',"""refdir=Path(os.environ['b'])/'training'/('H-16' if is16 else 'PH-15')
ref100=(refdir/'trace.jsonl').open()
ref200=read(refdir/'paired200.json')
trainer.run_training()
assert initial_vit==vitsha(vit)
dump(out/'encoder_final.json',initial_vit)""")
 t=change(t,'        aug8.clear();crop8.clear()',"""        batch['target']=[q[:,:1].contiguous() for q in batch['target']]
        aug8.clear();crop8.clear()""")
 put('patched/'+m+'.py',t,a)
(P/'loss_diff.patch').write_text(''.join(patch))
dump(P/'resolved_config.json',dict(jobs=jobs,seed=[20261015,20261016],base='H/PH',half=.5,stage3=1,cap=None,hn='T valid distinct ID both endpoints 6/4 & GT D==0; G known bg & (B>.30 or D>.15); relu(d-.1)^2, separate means',peak='IB PIB ZIB only, ME2 highest resolution core>=.50 by batch/ID mean relu(.55-d)^2 * .5',zib='CEM original denominator and coefficients, propagate trusted zeros from finest',columns='raw base touch hbg peak T excluded G cores skipped FG BG usedFG usedBG'.split(),optim='SGD .01 .99 Nesterov 3e-5 cosine 9999 BF16',patch=[80,160,192],batch=2,steps=10000,me2=7500,cem=2500))
print('compiled',jobs)

