"""Real full-plan smoke. Run only after a successful 12+2 export."""
from pathlib import Path
import os,json,time,random
import numpy as np
D=Path(__file__).resolve().parent
def main():
    w=D/'bc_full2'
    for k in ['nnUNet_preprocessed','nnUNet_raw','nnUNet_results']:os.environ[k]=str(w/k)
    os.environ['nnUNet_n_proc_DA']='0'
    os.environ['nnUNet_compile']='false'
    import torch
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
    assert torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(.83)
    for seed in [20261015]:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
    pre=w/'nnUNet_preprocessed/Dataset962_BCFull'
    plan=json.loads((pre/'nnUNetPlans.json').read_text())
    ds=json.loads((pre/'dataset.json').read_text())
    split=json.loads((pre/'splits_final.json').read_text())[0]
    assert len(split['train'])==12 and set(split['val'])=={'jiang25_vol2','muller21_high_c1'}
    class Smoke(nnUNetTrainer):
        def train_step(self,batch):
            out=super().train_step(batch)
            assert np.isfinite(out['loss'])
            norms=torch.stack([p.grad.detach().float().norm() for p in self.network.parameters() if p.grad is not None])
            gn=float(norms.norm())
            assert 0<gn<float('inf')
            print('STEP',float(out['loss']),gn,torch.cuda.max_memory_reserved()/2**30,time.monotonic()-start,flush=True)
            return out
    # nnUNetTrainer obtains init arguments by inspecting the inherited constructor.
    trainer=Smoke(plan,'3d_fullres',0,ds,device=torch.device('cuda'))
    trainer.num_epochs=1
    trainer.num_iterations_per_epoch=200
    trainer.num_val_iterations_per_epoch=5
    start=time.monotonic()
    trainer.run_training()
    duration=time.monotonic()-start
    assert np.isfinite(trainer.logger.my_fantastic_logging['val_losses'][-1])
    with (D/'N0_SMOKE.json').open('x') as f:
        json.dump(dict(seconds=duration,updates=200,batch=trainer.batch_size,patch=list(map(int,trainer.configuration_manager.patch_size)),peak_gib=torch.cuda.max_memory_reserved()/2**30),f)
if __name__=='__main__':main()
