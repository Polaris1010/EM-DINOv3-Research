"""Matched 10k BF16 cosine full-plan controls. Does not resume or change smoke weights."""
import sys,os
sys.path.insert(0,os.getcwd())
from real_fusion import *
sys.path.insert(0,str(W))
import copy,math
valid=[]
arm,run=sys.argv[1:]
assert arm in ('N0','N1','N2','N3')
R=Path(__file__).resolve().parent
assert (R/'LABELS_READY').is_file()
out=modeldir
pre=R/'prepared'/pre.name
assert arm78==arm and run==tag
assert (pre/'nnUNetPlans_3d_fullres').is_dir()
out.mkdir()
os.environ.update(nnUNet_preprocessed=str(pre.parent),nnUNet_raw=str(D/'bc_full2/nnUNet_raw'),
                  nnUNet_results=str(out/'results'),nnUNet_n_proc_DA='0',nnUNet_compile='false')
sys.path.append(str(B/'frontier_baselines_20261202/envs/nnunet/lib/python3.11/site-packages'))
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
torch.cuda.set_per_process_memory_fraction(.82)
torch.set_num_threads(2)
assert torch.cuda.device_count()==1
vit=None if arm=='N0' else load_enc(dict(N1='P0',N2='Clean-C0_100k',N3='Clean-C1_100k')[arm],out)
seed=20261016
def reset():
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
reset()
initial_vit=vitsha(vit)
dump(out/"encoder_initial.json",initial_vit)
def digest(v):
    return hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest()
from batchgeneratorsv2.transforms.spatial.spatial import SpatialTransform
# Packed targets must use the exact same geometric transform, with nearest sampling.
orig_seg=SpatialTransform._apply_to_segmentation
def nearest(self,segmentation,**params):
    aug8.append(capture8(params))
    self.mode_seg='nearest'
    return orig_seg(self,segmentation,**params)
SpatialTransform._apply_to_segmentation=nearest
def unpack(target):
    t=target[:,0].int().clamp_min(0)
    return (t>=16384).float(),torch.stack([((t&4096)>0).float(),((t&8192)>0).float(),(t&4095).float()/4095],1)
class IndependentBCD(nn.Module):
    def forward(self,outs,targets):
        assert len(outs)==len(targets)>1
        weights=[2**(-i) for i in range(len(outs)-1)]
        with torch.autocast('cuda',enabled=False):
            components=0
            for level,(w,raw,t) in enumerate(zip(weights,outs,targets)):
                l=raw.float()
                ok,y=unpack(t)
                assert y.shape==l.shape
                p=l.sigmoid()
                den=ok.sum().clamp_min(1)
                a=ok[:,None]
                dims=(0,2,3,4)
                bce=(a*F.binary_cross_entropy_with_logits(l[:,:2],y[:,:2],reduction='none')).sum(dims)/den
                dice=1-(2*(a*p[:,:2]*y[:,:2]).sum(dims)+1e-5)/((a*(p[:,:2]+y[:,:2])).sum(dims)+1e-5)
                dist=distance(p,y,ok,'L1')
                if l.requires_grad and hasattr(self,'ids10'):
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
                components=components+w*torch.cat((bce+dice,dist.reshape(1)))
            components=components/sum(weights)
        self.parts=components.detach().cpu().tolist()
        assert np.isfinite(self.parts).all()
        return components.sum()
class Matched(nnUNetTrainer):
    def _build_loss(self):return IndependentBCD()
    def configure_optimizers(self):
        self.init_sha=hashlib.sha256(''.join(digest(p) for p in self.network.parameters()).encode()).hexdigest()
        print('CNN_SHA',self.init_sha)
        if vit is not None:
            self.network=RealGeometry(self.network,vit).cuda()
            f=self.network.fusion
            if 'FG1' in run:
                with torch.no_grad():
                    f.gates.fill_(1)
                    for layer in f.out:layer.weight.zero_();layer.bias.zero_()
            self.shadow=copy.deepcopy(f)
            self.finit=hashlib.sha256(''.join(digest(p) for p in f.parameters()).encode()).hexdigest()
            self.n=0
            def hook(m,args,result):
                self.strength=[float((v-u).detach().square().mean().sqrt()/u.detach().square().mean().sqrt().clamp_min(1e-8)) for u,v in zip(args[1],result)]
                self.rms=[float(t.detach().square().mean().sqrt()) for t in args[0]]
            f.register_forward_hook(hook)
            self.init_proj=self.network.fusion.reduce[0].weight.detach().clone()
            self.versions=[p._version for p in vit.parameters()]
        reset()
        opt,sch=super().configure_optimizers()
        assert type(opt)==torch.optim.SGD
        self.n=0
        if vit is None:
            self.finit=None
            def inc(*a):self.n+=1
            opt.register_step_post_hook(inc)
            return opt,sch
        ref=torch.optim.SGD(self.shadow.parameters(),**opt.defaults)
        def update(opt,args,kwargs):
            self.n+=1
            ref.param_groups[0]['lr']=opt.param_groups[0]['lr']
            for p in self.shadow.parameters():p.grad=torch.zeros_like(p)
            ref.step()
        opt.register_step_post_hook(update)
        return opt,sch
    def set_deep_supervision_enabled(self,enabled):
        m=self.network if vit is None else self.network.cnn
        m.decoder.deep_supervision=enabled
    def train_step(self,batch):
        # Override the default epoch-level polynomial schedule at every update.
        lr=self.initial_lr*0.5*(1+math.cos(math.pi*self.n/9999))
        for group in self.optimizer.param_groups:group['lr']=lr
        assert torch.get_autocast_dtype('cuda')==torch.bfloat16
        if (self.n+1)%4==0:
            batch=cem.batch(self.n//4,batch)
            ids=torch.zeros_like(batch['target'][0][:,0])
            ids[:,ids.shape[1]//2]=torch.stack(cem._ids)
            self.loss.domain10='cem'
        else:
            assert batch['target'][0].shape[1]==2
            ids=batch['target'][0][:,1].clamp_min(0).contiguous()
            self.loss.domain10='me2'
        batch['target']=[t[:,:1].contiguous() for t in batch['target']]
        self.loss.ids10=ids
        self.loss.metrics10=[]
        h=digest(batch['data'])
        sample=dict(domain='cem' if (self.n+1)%4==0 else 'me2',target=[digest(t) for t in batch['target']],source=list(map(str,batch.get('keys',[]))),scale=None,precision='bf16',lr=self.optimizer.param_groups[0]['lr'],epoch=self.current_epoch)
        if sample['domain']=='me2':assert len(sample['source'])==2 and set(sample['source'])<=set(fold['train'])
        record8(self,batch,sample)
        res=super().train_step(batch)
        sample.update(dynamics=self.last8,terms=torch.stack(self.loss.metrics10).cpu().tolist(),idsha=digest(ids))
        assert np.isfinite(sample['terms']).all()
        mask_end8()
        sample['topo']=getattr(self.loss,'topo',None)
        assert np.isfinite(res['loss'])
        i=len(log)+1
        r={'update':i,'data_sha':h,'loss':float(res['loss']),'seconds':time.time()-start}
        if vit is not None:
            f=self.network.fusion
            assert not vit.training and all(p.grad is None for p in vit.parameters())
            r.update(gates=f.gates.detach().tolist(),proj_change=float((f.reduce[0].weight-self.init_proj).norm()),proj_grad=float(f.reduce[0].weight.grad.norm()))
                # Separate shrinkage from real SGD.
        r.update(sample,actual=self.n,global_preclip=self.gradnorm)
        if vit is not None:r.update(residual=self.strength,rms=self.rms,gate_grad=f.gates.grad.tolist(),reduce_grad=[float(m.weight.grad.norm()) for m in f.reduce],out_grad=[float(m.weight.grad.norm()) for m in f.out],wd_only=float((self.shadow.reduce[0].weight-self.init_proj).norm()),net_change=float((f.reduce[0].weight-self.shadow.reduce[0].weight).norm()))
        r.update(dict(zip(('L_B','L_C','L_D'),self.loss.parts)),peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30)
        assert np.isfinite(r['global_preclip']) and self.grad_scaler is None
        assert self.n==i
        if i<=100:

            old=json.loads(next(ref100))
            for ky in ('source','data_sha','target','aug','crop','lr','update'):
                assert json.dumps(old[ky],sort_keys=True)==json.dumps(r[ky],sort_keys=True),(ky,i)
        if i==100:
            assert self.init_sha==ref200['cnn'] and self.finit==ref200['initfusion']
            dump(out/'prefix100.json',dict(n=i,peak=r['peak_allocated_GiB'],s=r['seconds'],check=True))
        log.append(r)
        with (out/'trace.jsonl').open('a') as stream:stream.write(json.dumps(r)+'\n')
        assert self.n==i,'AMP skip: stop before claiming an equal budget'
        if i%10==0 or i==1:print('update',r,flush=True)
        if i in [200,2000,6000,10000]:receipt(i)
        return res
    def validation_step(self,batch):
        assert set(batch["keys"])<=set(fold["val"])
        batch['target']=[q[:,:1].contiguous() for q in batch['target']]
        aug8.clear();crop8.clear()
        valid.append([digest(batch['data']),[digest(t) for t in batch['target']],list(map(str,batch.get('keys',[])))])
        if vit is not None and not impacts:
            self.network.eval()
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                x=batch['data'].cuda()
                a=self.network(x)[0]
                b=self.network.cnn(x)[0]
                impacts.append(float((a.float()-b.float()).abs().mean()))
                def shuffle(m,args):return ([t.flip(2) for t in args[0]],*args[1:])
                handle=self.network.fusion.register_forward_pre_hook(shuffle)
                shuffled=self.network(x)[0]
                handle.remove()
                impacts.extend([float((a.float()-shuffled.float()).abs().mean()),float(a.mean()),float(b.mean()),float(shuffled.mean())])
        with (out/'validation.jsonl').open('a') as f:f.write(json.dumps(valid[-1])+'\n')
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            outputs=self.network(batch['data'].cuda())
            targets=[t.cuda() for t in batch['target']]
            loss=self.loss(outputs,targets)
            ok,y=unpack(targets[0])
            pred=outputs[0][:,:2].float()>0
            gt=y[:,:2]>.5
            def counts(z):return (z*ok[:,None]).sum((0,2,3,4)).cpu().numpy()
            return dict(loss=loss.detach().cpu().numpy(),tp_hard=counts(pred & gt),fp_hard=counts(pred&~gt),fn_hard=counts(~pred & gt))
    def on_epoch_end(self):
        super().on_epoch_end()
        if self.n in (200,2000,6000,10000):
            self.save_checkpoint(str(out/f'iteration_{self.n}.pth'))
            snapshot9(self)
            dump(out/f'config{self.n}.json',spec)
            (out/f'step{self.n}.READY').touch()
start=time.time()
log=[]
impacts=[]
plan=json.loads((pre/'nnUNetPlans.json').read_text())
ds=json.loads((pre/'dataset.json').read_text())
secure_loader()
trainer=Matched(plan,'3d_fullres',0,ds,unpack_dataset=False,device=torch.device('cuda'))
trainer.num_epochs=50 if run.endswith('_10k') else 10
trainer.num_iterations_per_epoch=200
trainer.num_val_iterations_per_epoch=5
assert torch.cuda.is_bf16_supported()
torch.set_autocast_dtype("cuda",torch.bfloat16)
trainer.grad_scaler=None
orig_clip=torch.nn.utils.clip_grad_norm_
def clip(*args,**kwargs):
    kwargs['error_if_nonfinite']=True
    norm=orig_clip(*args,**kwargs)
    trainer.gradnorm=float(norm)
    return norm
torch.nn.utils.clip_grad_norm_=clip
# Ignore-only voxels must contribute exactly zero to all three heads.
with torch.enable_grad():
    small=torch.zeros(1,3,1,1,2,device='cuda',requires_grad=True)
    tar=torch.tensor([[[[[0,28672]]]]],device='cuda',dtype=torch.int16)
    IndependentBCD()([small,small],[tar,tar]).backward()
    assert (small.grad[...,0]==0).all() and (small.grad[...,1]!=0).all()
print('Masked gradient test PASS',cfg['patch_size'],cfg['batch_size'],flush=True)
refdir=Path(os.environ['b'])/'training'/('H-16' if is16 else 'PH-15')
ref100=(refdir/'trace.jsonl').open()
ref200=read(refdir/'paired200.json')
trainer.run_training()
assert initial_vit==vitsha(vit)
dump(out/'encoder_final.json',initial_vit)
assert trainer.n==len(log)==trainer.num_epochs*200
if vit is not None:
    assert trainer.versions==[p._version for p in vit.parameters()]
    assert log[-1]['proj_change']>0 and np.isfinite(impacts[0]) and impacts[0]>0
(out/'steps.json').write_text(json.dumps(log))
(out/'pending.json').write_text(json.dumps(dict(arm=arm,valid=valid,finit=trainer.finit,actual=trainer.n,cnn=trainer.init_sha,sequence=hashlib.sha256(''.join(r['data_sha'] for r in log).encode()).hexdigest(),updates=len(log),last=log[-1],impact=impacts,seconds=time.time()-start,peak=torch.cuda.max_memory_reserved()/2**30,val=float(trainer.logger.my_fantastic_logging['val_losses'][-1])),indent=2))


(out/'pending.json').rename(out/'DONE.json')
