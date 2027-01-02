from dispatch import *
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
 assert sha(w)==read(X/'audit/weights.json')[m]
 assert cfg['encoder']==('P0' if m.startswith('PIB') else 'Clean-C0_100k')
 cn=rf.base();cn.decoder.deep_supervision=False
 net=rf.RealGeometry(cn,rf.load_enc(cfg['encoder'],tmp))
 net.load_state_dict(torch.load(w,map_location='cpu',mmap=True,weights_only=False)['network_weights'],strict=True)
 net.requires_grad_(False).eval()
 assert net.fusion.r8half and not net.fusion.r8cap and not net.vit.training
 return net
def py(m):
 assert (X/'audit/input_pyra.json').exists()
 rf,torch=setup()
 dest=X/'pred'/('py_'+m);dest.mkdir()
 spill=Path('/opt')/('r15_me2_mb1_full_0101_'+m) if node!='95' and budget()['local']>480 else X/'scratch'/m
 spill.mkdir(mode=0o700)
 save(dest/'engine.json',dict(spill=spill,env=torch.__version__,driver=cards(),model=m,ck=read(X/'audit/weights.json')[m],input=read(X/'audit/input_pyra.json'),source=sha(__file__),disk=shutil.disk_usage(spill).free))
 net=model(m,dest,rf,torch)
 ns=dict(__file__=str(p/'pyra_stream.py'),np=np,dest=spill)
 text=(p/'pyra_stream.py').read_text().split('exec(compile(code')[0].replace("wd=R/'spill'/sys.argv[1]","wd=dest/'spill'").replace("assert sys.argv[2]=='me2-pyra_test01'","")
 exec(text,ns)
 code=ns['code']
 exec(code.split('name,key=sys.argv')[0],ns)
 core=code[code.index('def prepare():'):code.index('start=time.time()\nprobs=')]
 core=core[:core.index('    arm=str')]+"""    model=frozen
"""+core[core.index('    model.eval()'):]
 ns.update(internal=False,key=pyra,frozen=net)
 exec(core,ns)
 from border_gate import mask2
 torch.cuda.reset_peak_memory_stats();t=time.time()
 with torch.inference_mode():arr=ns['main'](pyra,dest)
 im=np.load(raw,mmap_mode='r')
 assert all(j.shape==im.shape==(500,4096,4096) for j in arr)
 for s,y in zip(im,arr[0]):y[mask2(s)]=0
 hashes=[]
 for i,v in enumerate(arr):
  assert all(np.isfinite(row).all() for row in v)
  h=dest/f'{i}.npy'
  np.save(h,v);hashes.append(sha(h))
 save(dest/'READY',dict(m=m,bcd=hashes,seconds=time.time()-t,gpu=torch.cuda.max_memory_reserved()/2**30))
if __name__=='__main__':
 acquire(sys.argv[1])
 for m in sys.argv[2:]:
  assert m in models
  execute('py_'+m,190,lambda:py(m))
  os.chdir(X);gc.collect()
