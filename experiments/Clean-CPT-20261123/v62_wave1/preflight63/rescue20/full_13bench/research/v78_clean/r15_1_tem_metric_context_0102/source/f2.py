from scoring151 import *
import tifffile
t=tab(R/'tem/manifest_100.csv')
a=tab(R/'tem/per_image.csv')
log('F1','end','32 hashed CEM samples, all 80 identical layers, center 40 only. VFM repeats channels','Native TEM scale and reductions differ',['f1/tensor_checks.csv','f1/train_path.csv','f1/input_checks.csv'],'PASS','Replay of loader and branch inputs, not serialized model activations','compare fixed TEM cache')
s=np.zeros((3,12,32),'f');s[0]=.96;s[2,1:5,1:6]=.3;s[2,6:10,10:15]=.3;s[2,5,6:10]=.21
assert markers(s,False).max()==2 and len(np.unique(markers(s,True)))-1==1
s[2,1,1]=.25;assert not markers(s,False)[1:5,1:6].any()
assert cc3d.connected_components(np.eye(2,dtype='i'),connectivity=4).max()==2
r=[];v=[]
for row in t:
 k=row['image_id'];assert sha(row['image'])==row['image_sha'] and sha(row['label'])==row['gt_sha']
 a0=tifffile.imread(row['image']);assert a0.ndim==2
 v.append(dict(id=k,shape=a0.shape,lo=a0.min(),hi=a0.max(),dtype=a0.dtype,polarity='as distributed',**{u:row[u] for u in ['image_sha','gt_sha','mask','spacing']}))
write('f2/image_checks.csv',v)
mm=[]
for m in sorted(set(i['model'] for i in a)):
 mine=m.split('-')[0] in ['H','IB','PIB','ZIB']
 mm.append(dict(model=m,adapter='replicated_center' if mine else 'native_2d',depth=80 if mine else 1,center=40 if mine else 0,augmentation=False,input='1ch + 3 replicated VFM channels, no resize' if mine else 'native, original polarity passed to wrapper',source=sha(R/'source/temrun.py'),V15='NOT_APPLICABLE'))
write('f2/adapter_matrix.csv',mm)
for m in [q['model'] for q in mm]:
 for row in t:
  k=row['image_id'];f=R/'pred'/('tem_'+m)/k;i=read(f.with_suffix('.json'));p=f.with_suffix('.npy')
  assert i['hash']==sha(p) and i['image']==row['image_sha'] and i['protocol']==sha(R/'tem/protocol_2d.yaml')
  x=np.load(p);assert str(x.shape[-2:])==row['shape']
  for view,pr in (solve2(x) if x.ndim==3 else [('native',x)]):
   g=p if view=='native' else R/'tem/scored'/m/(k+'_'+view+'.npy')
   assert np.array_equal(pr,np.load(g))
   r.append(dict(model=m,case=k,view=view,input_hash=i['hash'],pred_sha=sha(g),match=True,source=i['source']))
 print(m,len(r))
write('f2/decode_audit.csv',r)
assert len(r)==2800 and len(set(i['image_sha'] for i in t))==100
log('F2','end','100 images, 2800 cached views reproduced, independent 2D solver, 19/20 and diagonal tests passed','Physical context absent even if index agrees',['f2/adapter_matrix.csv','f2/decode_audit.csv'],'PASS','No test inference. Reset per code, no live temporal trace','freeze internal paired inputs')

