from vol import *
import numpy as np,gc
p=PF/'rescue20/bcd10k'
def setup():
 os.chdir(PF);sys.path[:0]=[str(PF),str(p)]
 import real_fusion as rf, torch,interfaces
 sys.path.append(str(rf.B/'frontier_baselines_20261202/envs/nnunet/lib/python3.11/site-packages'))
 torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.78)
 assert torch.cuda.device_count()==1 and '4090' in torch.cuda.get_device_name()
 assert sha(interfaces.__file__)==sha(Y/'source/original/interfaces.py')
 d=Y/'source/patched/interfaces.py'
 assert sha(d)=='b4a97b7fa4bf1b7737a54cec27fc9bf030b3a108cb4e015f3944adfb0407c31e'
 g=dict(vars(interfaces));exec(compile(d.read_text(),str(d),'exec'),g)
 assert rf.Integrated.__init__.__globals__['Fusion']==interfaces.Fusion
 cls=interfaces.Fusion;cls.forward=g['Fusion'].forward;cls.r8half=True;cls.r8cap=0;cls.r8record=False
 return rf,torch
def model(m,tmp,rf,torch):
 w=ck(m);cfg=read(w.parent/'config.json')['config']
 assert sha(w)==read(X/'audit/ph_gate.json')['weights'][m]
 assert cfg['encoder']==('P0' if m.startswith('PH-') else 'Clean-C0_100k')
 cn=rf.base();cn.decoder.deep_supervision=False
 net=rf.RealGeometry(cn,rf.load_enc(cfg['encoder'],tmp))
 net.load_state_dict(torch.load(w,map_location='cpu',mmap=True,weights_only=False)['network_weights'],strict=True)
 net.requires_grad_(False).eval()
 assert net.fusion.r8half and not net.fusion.r8cap and not net.vit.training
 return net
