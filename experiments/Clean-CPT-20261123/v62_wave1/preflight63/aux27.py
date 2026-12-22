from real_fusion import *
import inspect,textwrap,functools
offsets=[(-1,0,0),(0,-1,0),(0,0,-1),(-2,0,0),(0,-3,0),(0,0,-3),(0,-9,0),(0,0,-9),(0,-3,-3)]
def transform_ids():
    import nnunetv2.training.dataloading.data_loader_3d as dl
    from batchgeneratorsv2.transforms.spatial.spatial import SpatialTransform
    import zarr
    info=json.loads((D.parent/'routeA_3dflow_20261215/01_SPACING_MANIFEST.json').read_text())
    @functools.lru_cache(None)
    def gt(k):
        row=next(a for a in info if a['volume_id']==k)
        return zarr.open_group(str(B.parent/'MitoVerse_data'/row['zarr']),mode='r')['mito']
    def instance(k,props,shape,lo,hi):
        vol=gt(k)
        assert tuple(props['shape_before_cropping'])==vol.shape
        ix=[a+np.minimum(b-a-1,((np.arange(l,u)+.5)*(b-a)/n).astype(int)) for (a,b),l,u,n in zip(props['bbox_used_for_cropping'],lo,hi,shape)]
        raw=vol[tuple(slice(v[0],v[-1]+1) for v in ix)][np.ix_(*(v-v[0] for v in ix))]
        uniq=np.unique(raw)
        assert len(uniq)<32766
        return (np.searchsorted(uniq,raw)+int(uniq[0]!=0)).astype(np.int16)[None]
    dl.instance27=instance
    src=textwrap.dedent(inspect.getsource(dl.nnUNetDataLoader3D.generate_train_batch))
    src=src.replace('np.zeros(self.seg_shape,','np.zeros((self.batch_size,2,*self.seg_shape[2:]),').replace('seg = seg[this_slice]','seg = np.concatenate((seg[this_slice],instance27(i,properties,shape,valid_bbox_lbs,valid_bbox_ubs)))')
    assert 'instance27' in src
    exec(src,vars(dl));dl.nnUNetDataLoader3D.generate_train_batch=dl.generate_train_batch
    org=SpatialTransform._apply_to_segmentation
    def with_ids(self,segmentation,**kw):
        assert segmentation.shape[0]==2
        normal=org(self,segmentation[:1],**kw)
        saved=self.mode_seg
        try:
            self.mode_seg='nearest'
            ids=org(self,segmentation[1:],**kw)
        finally:self.mode_seg=saved
        return torch.cat([normal,ids])
    SpatialTransform._apply_to_segmentation=with_ids
def tokens(vit,x):
    b,_,z,h,w=x.shape
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        v=torch.cat([vit.get_intermediate_layers(a.repeat(1,3,1,1),n=[23])[0] for a in x.transpose(1,2).reshape(-1,1,h,w).split(16)])
        return v.reshape(b,z,h//16,w//16,-1).permute(0,4,1,2,3).float()
def shifted(t,d):return torch.roll(t,tuple(-a for a in d),(-3,-2,-1))
class Aff(nn.Module):
    def __init__(self,net):
        super().__init__()
        self.net=net
        old=net.cnn.decoder.seg_layers[-1]
        self.head=nn.Conv3d(old.in_channels+9,10,1).cuda()
        net.fusion.register_forward_pre_hook(self.capture)
        old.register_forward_pre_hook(self.capturefeat)
    def capture(self,m,args):
        t=args[0][-1];b,z,_,c=t.shape
        self.t=t.reshape(b,z,*args[2],c).permute(0,4,1,2,3)
    def capturefeat(self,m,args):self.feat=args[0]
    def forward(self,x):
        self.net(x)
        t=F.normalize(self.t.float(),dim=1)
        cos=[]
        # Sub-token in-plane shifts, trained and evaluated with the same patch centers.
        for dz,dy,dx in offsets:
            near=shifted(t,(dz,0,0))
            if dy or dx:
                fy,fx=-dy/16,-dx/16
                near=(1-fy)*near+fy*near.roll(1,3)
                near=(1-fx)*near+fx*near.roll(1,4)
            sim=(t*F.normalize(near,dim=1)).sum(1)
            if dz:sim[:,:-dz]=0
            if dy:sim[:,:,:1]=0
            if dx:sim[:,:,:,:1]=0
            cos.append(sim)
        guide=F.interpolate(torch.stack(cos,1),x.shape[2:],mode='trilinear',align_corners=False)
        return self.head(torch.cat([self.feat,guide.to(self.feat.dtype)],1))
def aux_step(self,batch,aff,teacher):
    data=batch['data'].cuda()
    targets=[v[:,:1].cuda().long() for v in batch['target']]
    gt=targets[0][:,0];valid=gt!=3
    ids=batch['target'][0][:,1].cuda().long().clamp_min(0)
    ids[~valid]=0
    fg=(gt==1)|(gt==2)
    self.optimizer.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        y=self.network(data)
        if aff:
            loss=F.binary_cross_entropy_with_logits(y[:,0][valid],fg[valid].float())
            for j,d in enumerate(offsets):
                q=shifted(ids,d)
                good=(ids>0)&(q>0)
                for axis,off in enumerate(d):
                    if off:good.narrow(axis+1,0,-off).fill_(False)
                target=(ids==q) if j<3 else (ids!=q)
                if good.any():loss=loss+F.binary_cross_entropy_with_logits(y[:,j+1][good],target[good].float())/9
        else:
            loss=self.loss(y,targets)
            t=tokens(teacher,data)
            z=self.project(self.saved).float()
            # stride-4 decoder grid at actual convolution centers
            z=z[:,:,::4,::4,::4] if z.shape[2:]==data.shape[2:] else z
            dz,dy,dx=z.shape[2:]
            assert (dz,dy,dx)==tuple(n//4 for n in data.shape[2:])
            t=F.interpolate(t[:,:,::4],z.shape[2:],mode='trilinear',align_corners=False)
            v=F.normalize(z,dim=1)
            ix=ids[:,::4,::4,::4]
            sem=(1-(v*F.normalize(t,dim=1)).sum(1))[ix>0]
            if sem.numel():loss=loss+.05*sem.mean()
            for a,b in zip(v,ix):
                keep=b>0
                if not keep.any():continue
                labels,inv=torch.unique(b[keep],return_inverse=True)
                p=a.movedim(0,-1)[keep]
                centers=F.normalize(p.new_zeros(len(labels),p.shape[1]).index_add_(0,inv,p),dim=1)
                pull=1-(p*centers[inv]).sum(1).mean()
                pairs=[]
                for axis in range(3):
                    near=b.roll(1,axis);mask=(b>0)&(near>0)&(b!=near)
                    mask.select(axis,0).fill_(False)
                    pairs.append(torch.stack([b[mask],near[mask]],1))
                edges=torch.unique(torch.cat(pairs),dim=0)
                push=p.new_zeros(())
                if len(edges):
                    i,j=torch.searchsorted(labels,edges).T
                    push=F.relu((centers[i]*centers[j]).sum(1)-.3).mean()
                loss=loss+.025*(pull+push)
    loss.backward()
    torch.nn.utils.clip_grad_norm_([p for g in self.optimizer.param_groups for p in g['params']],12)
    self.optimizer.step()
    return {'loss':loss.detach().float().cpu().numpy()}
