import sys,os,json,time,inspect,hashlib,resource
from pathlib import Path
import numpy as np, torch
from torch import nn
WORK=Path(__file__).resolve().parent
D=WORK.parent
R=D.parent/'r2_survival_20261203'
U=R/'final_3d_unification'
sys.path[:0]=[str(U),str(R),str(D.parent/'routeA_3dflow_20261215')]
import final3d
from r2_common import wb,builder,read,WAVEB
from oracle import VolumeScore,metrics
from topology import Link
from context_core import encode
from heads_decode import decoded_grid
from run_context import smooth
import wave_b_eval as e
from volumes import open_me2
assert os.getenv('TMUX') and torch.cuda.device_count()==1
torch.cuda.set_per_process_memory_fraction(.55)
arm=sys.argv[1];assert arm in ('A0','A05')
root=WORK/'A05_exact_replay';root.mkdir()
seed=20261015;wb.STEPS=8000
spl=read(D/'splits_final.json')[0]
tr,val,tests,ex=wb.me.splits()
rows={r['id']:r for r in tr+[val]}
assert len(spl['train'])==12 and set(spl['train']).isdisjoint(spl['val']) and len(rows)==14
wb.me.splits=lambda:([rows[k] for k in spl['train']],val,tests,ex)
trainer,build,cfg=builder(root,'Clean-C1_100k',seed)
assert cfg['encoder_sha256'].startswith('22c3104f954b15f1')
src=inspect.getsource(wb.Draws.draw).replace('elif self.kind == "z":','elif self.kind == "boundary" and use_z:').replace('max(0, z-1), min(depth-1, z+1)','max(0,z-2),max(0,z-1),min(depth-1,z+1),min(depth-1,z+2)')
import textwrap
ns=dict(vars(wb),use_z=arm=='A05')
exec(textwrap.dedent(src),ns)
draws=wb.Draws('boundary','joint',trainer);draws.draw=ns['draw'].__get__(draws)
assert draws.protocol['me2_train_ids']==spl['train']
ns=dict(vars(e));exec(inspect.getsource(e.predict).replace('net.kind == "z" and neighbors','neighbors'),ns)
predict=ns['predict']
class Net(wb.System):
 def __init__(self,base):
    super().__init__(base,'boundary')
    if arm=='A05':
        self.extra['ctx']=nn.ModuleList([nn.Sequential(nn.Conv3d(256,256,(1,3,3),padding=(0,1,1),groups=256),nn.GroupNorm(16,256),nn.GELU(),nn.Conv3d(256,256,(3,1,1),padding=(1,0,0),groups=256),nn.GroupNorm(16,256),nn.GELU(),nn.Conv3d(256,256,1)) for _ in range(2)]).cuda()
 def forward(self,x,context,affinity=False):
    if not context or arm=='A0':return super().forward(x,{},affinity)
    dec=self.head.decoder
    idx=torch.tensor(list(context),device=x.device)
    def project(v):
        return torch.stack([p(f.float()) for p,f in zip(dec.project,self.features(v))]).mean(0)
    loc=project(x);nbr=project(torch.stack(list(context.values())).flatten(0,1)[:,None]).reshape(len(idx),4,256,16,16)
    t=torch.cat((nbr[:,:2],loc[idx,None],nbr[:,2:]),1).transpose(1,2)
    for layer in self.extra['ctx']:t=t+layer(t)
    z=dec.context(loc.index_copy(0,idx,t[:,:,2]));raw=dec.raw(x)
    for i,l in enumerate(dec.up):
        z=nn.functional.interpolate(z,scale_factor=2,mode='bilinear',align_corners=False)
        if i>=2:z=torch.cat((z,nn.functional.avg_pool2d(raw,2) if i==2 else raw),1)
        z=l(z)
    return torch.cat((self.head.fg(z),self.head.flow(z),self.extra['boundary'](z)),1),None
params=read(WAVEB/'runs/joint/Exp3A_HeadDB_BoundaryFlow/locked.json')['params'][:3]
lock=read(U/'pp3_lock.json')['base']
def write(name,data):(root/name).write_text(json.dumps(data,indent=2,default=str))
write('protocol_stage2.json',dict(arm=arm,commit='6311207',source_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),seed=seed,encoder=cfg['encoder_sha256'],optimizer=cfg['optimizer'],lr=cfg['heads']['cellpose']['lr'],train=draws.protocol,val=spl['val'],pp3=lock,flow=params,smoke=200,reset=True,updates=8000,postprocess='historical fixed NoRAG PP3, no search'))
@torch.no_grad()
def validate(net,k,tag):
    net.eval();v=open_me2(rows[k]);start=time.time();torch.cuda.reset_peak_memory_stats()
    link=Link(*lock);ids=np.lib.format.open_memmap(root/(tag+k+'.npy'),mode='w+',dtype='uint32',shape=v.shape)
    def plane(z):
        adj=[v.raw[np.clip(z+d,0,v.shape[0]-1)] for d in (-2,-1,1,2)] if arm=='A05' else None
        return predict(net,v.raw[z],adj)[0]
    a=b=plane(0);c=plane(1)
    for z in range(v.shape[0]):
        sm=smooth((a,b,c),'middle_heavy','cellpose')
        _,lab=next(decoded_grid('cellpose',sm[:3],[params]))
        ids[z]=lab
        link.add(z,lab,encode(net,v.raw[z]).float().cpu().numpy())
        a,b,c=b,c,plane(z+2) if z+2<v.shape[0] else c
    lut=link.finish();s=VolumeScore()
    for z in v.score_indices:
        gt,mask=v.gt(z);s.add(gt,lut[z][ids[z]],mask)
    q=metrics(s);write(tag+k+'.json',dict(**q,seconds=time.time()-start,gib=torch.cuda.max_memory_reserved()/2**30,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,cache_bytes=ids.nbytes))
    print(tag,k,q,flush=True);assert q['pred_instances']>0

from model import sha
ck=D/'A05/screen/best.pt'
assert sha(ck)==read(ck.parent/'trained.json')['weights_sha256']
base,helper=build('cellpose');net=Net(base)
net.restore(torch.load(ck,map_location='cpu',weights_only=True))
for k in spl['val']:
    validate(net,k,'replay')
    x=np.load(root/('replay'+k+'.npy'),mmap_mode='r')
    for name,file in [('historical',D/'A05'/('screen'+k+'.npy')),('W0',WORK/'W0'/('step0'+k+'.npy'))]:
        if not file.exists():continue
        y=np.load(file,mmap_mode='r')
        n=sum(np.count_nonzero(a!=b) for a,b in zip(x,y))
        mismatch=sum(np.count_nonzero((a!=0)!=(b!=0)) for a,b in zip(x,y))
        print('REPLAY_DIFF',k,name,n,mismatch,x.size,flush=True)
print('DONE',flush=True)
