"""Resume verified epoch 30 with BF16, original optimizer and epoch schedule."""
from real_fusion import *
sys.path.insert(0,str(W))
import copy
valid=[]
arm,run=sys.argv[1:]
assert arm in ('N0','N1','N2','N3')
out=Path('rescue20')/run
published=out
assert not (published/'trace.jsonl').exists()
out=published/'results'/'retry_10k'
out.mkdir(parents=True)
os.environ.update(nnUNet_preprocessed=str(pre.parent),nnUNet_raw=str(D/'bc_full2/nnUNet_raw'),
                  nnUNet_results=str(out/'results'),nnUNet_n_proc_DA='0',nnUNet_compile='false')
sys.path.append(str(B/'frontier_baselines_20261202/envs/nnunet/lib/python3.11/site-packages'))
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
torch.cuda.set_per_process_memory_fraction(.82)
torch.set_num_threads(2)
assert torch.cuda.device_count()==1
vit=None if arm=='N0' else load_enc(dict(N1='P0',N2='Clean-C0_100k',N3='Clean-C1_100k')[arm],out)
seed=20261015
def reset():
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
reset()
def digest(v):
    return hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest()
class Matched(nnUNetTrainer):
    def configure_optimizers(self):
        self.init_sha=hashlib.sha256(''.join(digest(p) for p in self.network.parameters()).encode()).hexdigest()
        print('CNN_SHA',self.init_sha)
        if vit is not None:
            self.network=RealGeometry(self.network,vit).cuda()
            f=self.network.fusion
            if run.startswith('FG1'):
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
        h=digest(batch['data'])
        sample=dict(target=[digest(t) for t in batch['target']],source=list(map(str,batch.get('keys',[]))),scale=None,precision='bf16',lr=self.optimizer.param_groups[0]['lr'],epoch=self.current_epoch)
        if self.n==6000:
            assert abs(sample['lr']-old[6000]['lr'])<1e-10
            print('LR verified',sample['lr'],'retry batch identical',h==old[6000]['data_sha'],flush=True)
        res=super().train_step(batch)
        assert np.isfinite(res['loss'])
        i=len(log)+1
        r={'update':i,'data_sha':h,'loss':float(res['loss']),'seconds':time.time()-start}
        if vit is not None:
            f=self.network.fusion
            assert not vit.training and all(p.grad is None for p in vit.parameters())
            r.update(gates=f.gates.detach().tolist(),proj_change=float((f.reduce[0].weight-self.init_proj).norm()),proj_grad=float(f.reduce[0].weight.grad.norm()))
                # Separate shrinkage from real SGD.
        r.update(sample,actual=self.n)
        if vit is not None:r.update(residual=self.strength,rms=self.rms,gate_grad=f.gates.grad.tolist(),reduce_grad=[float(m.weight.grad.norm()) for m in f.reduce],out_grad=[float(m.weight.grad.norm()) for m in f.out],wd_only=float((self.shadow.reduce[0].weight-self.init_proj).norm()),net_change=float((f.reduce[0].weight-self.shadow.reduce[0].weight).norm()))
        log.append(r)
        with (out/'trace.jsonl').open('a') as stream:stream.write(json.dumps(r)+'\n')
        assert self.n==i,'AMP skip: stop before claiming an equal budget'
        if i%10==0 or i==6001:print('update',r,flush=True)
        return res
    def validation_step(self,batch):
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
        return super().validation_step(batch)
    def on_epoch_end(self):
        super().on_epoch_end()
        if self.n%1000==0:
            self.save_checkpoint(str(out/f'iteration_{self.n}.pth'))
start=time.time()
log=[]
impacts=[]
plan=json.loads((pre/'nnUNetPlans.json').read_text())
ds=json.loads((pre/'dataset.json').read_text())
trainer=Matched(plan,'3d_fullres',0,ds,unpack_dataset=False,device=torch.device('cuda'))
trainer.num_epochs=50 if run.endswith('_10k') else 10
trainer.num_iterations_per_epoch=200
trainer.num_val_iterations_per_epoch=5
assert trainer.num_epochs==50 and torch.cuda.is_bf16_supported()
src=Path('rescue20/FG1_CleanC0_100k_10k')
ck=next(src.glob('results/**/checkpoint_best.pth'))
sha=hashlib.sha256()
with ck.open('rb') as stream:
    for block in iter(lambda:stream.read(8388608),b''):sha.update(block)
assert sha.hexdigest()=='385a377d63b7a3032faeb3d8fa1e7a7a23f4f988c8a07b3c94882dc878cc64d9'
old=[json.loads(l) for l in (src/'trace.jsonl').open()]
assert len(old)==6001 and all(i['actual']==j+1 for j,i in enumerate(old[:6000]))
log.extend(old[:6000])
valid.extend(json.loads(l) for l in (src/'validation.jsonl').open())
trainer.initialize()
trainer.grad_scaler=None
torch.set_autocast_dtype('cuda',torch.bfloat16)
with torch.autocast('cuda'):assert torch.get_autocast_dtype('cuda')==torch.bfloat16
c=torch.load(ck,map_location='cpu',weights_only=False,mmap=True)
assert c['current_epoch']==30 and c['network_weights']['fusion.gates'].tolist()==log[-1]['gates']
trainer.load_checkpoint(str(ck))
trainer.n=6000
assert trainer.current_epoch==30 and trainer.num_epochs==50
opt=trainer.optimizer.state_dict()
assert opt['param_groups']==c['optimizer_state']['param_groups']
assert opt['state'].keys()==c['optimizer_state']['state'].keys() and opt['state']
for k,v in opt['state'].items():
    assert torch.equal(v['momentum_buffer'].cpu(),c['optimizer_state']['state'][k]['momentum_buffer'])
for k,t in trainer.network.state_dict().items():assert torch.equal(t.cpu(),c['network_weights'][k]),k
trainer.versions=[p._version for p in vit.parameters()]
trainer.shadow.load_state_dict(trainer.network.fusion.state_dict())
trainer.init_proj=trainer.network.fusion.reduce[0].weight.detach().clone()
trainer.optimizer.register_step_pre_hook(lambda opt,args,kwargs: (torch.nn.utils.clip_grad_norm_(trainer.network.parameters(),float('inf'),error_if_nonfinite=True),None)[1])
# Standalone RNG after restart. nnU-Net checkpoint does not contain the augmentation iterator.
random.seed(seed+6000);np.random.seed(seed+6000);torch.manual_seed(seed+6000)
print('VERIFIED epoch 30 BF16 optimizer buffers',len(opt['state']),'sha',sha.hexdigest(),'resume_rng',seed+6000,flush=True)
del opt,c
trainer.run_training()
assert trainer.n==len(log)==trainer.num_epochs*200
if vit is not None:
    assert trainer.versions==[p._version for p in vit.parameters()]
    assert log[-1]['proj_change']>0 and np.isfinite(impacts[0]) and impacts[0]>0
(out/'steps.json').write_text(json.dumps(log))
(out/'pending.json').write_text(json.dumps(dict(arm=arm,valid=valid,finit=trainer.finit,actual=trainer.n,cnn=trainer.init_sha,sequence=hashlib.sha256(''.join(r['data_sha'] for r in log).encode()).hexdigest(),updates=len(log),last=log[-1],impact=impacts,resume_seed=seed+6000,parent_sha=sha.hexdigest(),seconds=time.time()-start,peak=torch.cuda.max_memory_reserved()/2**30,val=float(trainer.logger.my_fantastic_logging['val_losses'][-1])),indent=2))


assert next(out.glob('results/**/checkpoint_final.pth')).stat().st_size>0
(out/'pending.json').rename(published/'DONE.json')
