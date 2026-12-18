from cpt_b import *
import copy
from PIL import Image
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(.72)
cfg=OmegaConf.merge(get_default_config(),OmegaConf.load(CONFIG))
assert historical.sha256(P0)==P0_SHA
torch.manual_seed(1000)
with torch.device("meta"):net=SSLMetaArch(cfg)
net.to_empty(device="cuda")
net.student.backbone.load_state_dict(torch.load(P0,map_location='cpu',mmap=True,weights_only=True),strict=True)
net.student.dino_head.init_weights();net.student.ibot_head.init_weights()
net.model_ema.load_state_dict(net.student.state_dict(),strict=True)
net.student.eval();net.model_ema.eval()
ds=Views(cfg,0,1,0)
batch=Recorded(cfg)([ds[i] for i in range(16)])
for hw,indices in [(16,range(2)),(7,range(2,len(batch['views'][0][0])))]:
    scales[hw]=torch.tensor([[a*b/(16*hw*8.) for a,b in zip(v[j][2:],s)] if s else [1.,1.] for j in indices for v,s in batch['views']],device='cuda')
@torch.inference_mode()
def predict():
    outputs=[]
    with torch.autocast("cuda",dtype=torch.bfloat16):
        for model in [net.student,net.model_ema]:
            for k in ['collated_global_crops','collated_local_crops']:
                data=batch[k].cuda()
                z=model.backbone(data,is_training=True)
                outputs.extend([z['x_norm_patchtokens'],model.dino_head(z['x_norm_clstoken']),model.ibot_head(z['x_norm_patchtokens'][:,0])])
    return outputs
ref=predict()
os.environ['ARM63']='C00'
setup(net,cfg)
off=predict()
assert all(torch.equal(x,y) for x,y in zip(ref,off))
for m in (net.student,net.model_ema):m.backbone.rope_embed.enabled63=True
on=predict()
delta=[float((x.float()-y.float()).abs().max()) for x,y in zip(ref,on)]
assert all(math.isfinite(v) and v>0 for v in delta)
print(json.dumps(dict(off_max=0,on_max=delta,global_range=[float(scales[16].min()),float(scales[16].max())],local_range=[float(scales[7].min()),float(scales[7].max())])))
