"""Matched 200-update full-plan controls. Does not resume or change smoke weights."""
from fusion_check import *
arm,run=sys.argv[1:]
assert arm in ('N0','N1','N2','N3')
out=D/run
out.mkdir()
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
            self.network=Integrated(self.network,vit).cuda()
            self.init_proj=self.network.fusion.reduce[0].weight.detach().clone()
            self.versions=[p._version for p in vit.parameters()]
        reset()
        return super().configure_optimizers()
    def set_deep_supervision_enabled(self,enabled):
        m=self.network if vit is None else self.network.cnn
        m.decoder.deep_supervision=enabled
    def train_step(self,batch):
        h=digest(batch['data'])
        res=super().train_step(batch)
        assert np.isfinite(res['loss'])
        i=len(log)+1
        r={'update':i,'data_sha':h,'loss':float(res['loss']),'seconds':time.time()-start}
        if vit is not None:
            f=self.network.fusion
            assert not vit.training and all(p.grad is None for p in vit.parameters())
            r.update(gates=f.gates.detach().tolist(),proj_change=float((f.reduce[0].weight-self.init_proj).norm()),proj_grad=float(f.reduce[0].weight.grad.norm()))
        log.append(r)
        if i%10==0 or i==1:print('update',r,flush=True)
        return res
    def validation_step(self,batch):
        if vit is not None and not impacts:
            self.network.eval()
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
                x=batch['data'].cuda()
                a=self.network(x)[0]
                b=self.network.cnn(x)[0]
                impacts.append(float((a.float()-b.float()).abs().mean()))
        return super().validation_step(batch)
start=time.time()
log=[]
impacts=[]
plan=json.loads((pre/'nnUNetPlans.json').read_text())
ds=json.loads((pre/'dataset.json').read_text())
trainer=Matched(plan,'3d_fullres',0,ds,unpack_dataset=False,device=torch.device('cuda'))
trainer.num_epochs=1
trainer.num_iterations_per_epoch=200
trainer.num_val_iterations_per_epoch=5
trainer.run_training()
assert len(log)==200
if vit is not None:
    assert trainer.versions==[p._version for p in vit.parameters()]
    assert log[-1]['proj_change']>0 and np.isfinite(impacts[0]) and impacts[0]>0
(out/'steps.json').write_text(json.dumps(log))
(out/'DONE.json').write_text(json.dumps(dict(arm=arm,cnn=trainer.init_sha,sequence=hashlib.sha256(''.join(r['data_sha'] for r in log).encode()).hexdigest(),updates=len(log),last=log[-1],impact=impacts,seconds=time.time()-start,peak=torch.cuda.max_memory_reserved()/2**30,val=float(trainer.logger.my_fantastic_logging['val_losses'][-1])),indent=2))
