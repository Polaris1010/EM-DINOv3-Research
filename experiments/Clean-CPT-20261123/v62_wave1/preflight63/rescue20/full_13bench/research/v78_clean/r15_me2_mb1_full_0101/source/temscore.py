from dispatch import *
from scoring import *
import tifffile as tif
def process():
 assert os.environ['CUDA_VISIBLE_DEVICES']==''
 rs=tab(X/'tem/manifest_100.csv')
 out=X/'tem/scored';out.mkdir(exist_ok=True)
 while True:
  n=0
  for m in native+models:
   d=X/'pred'/('tem_'+m)
   dr=out/m;dr.mkdir(exist_ok=True)
   for r in rs:
    k=r['image_id'];f=dr/(k+'.json')
    if f.exists():n+=1;continue
    if not (d/(k+'.json')).exists():continue
    info=read(d/(k+'.json'))
    assert info['image']==r['image_sha'] and info['protocol']==sha(X/'tem/protocol_2d.yaml')
    a=d/(k+'.npy')
    assert sha(a)==info['hash']
    y=np.load(a)
    views=[]
    for view,pr in (solve2(y) if m in models else [('native',y)]):
     if m in models:
      dest=dr/(k+'_'+view+'.npy')
      if not dest.exists():np.save(dest,pr)
      h=sha(dest)
     else:h=info['hash']
     assert sha(r['label'])==r['gt_sha']
     gt=tif.imread(r['label']);assert gt.shape==pr.shape
     z,e=stat(*acc(gt[None],pr[None],None))
     assert z['GT']==int(r['ids'])
     views.append(dict(model=m,case=k,view=view,pred_sha=h,evidence=e,**z))
    save(f,views);n+=1
  print(n)
  if n==1600:break
  time.sleep(50)
if __name__=='__main__':execute('temscore',4,process)
