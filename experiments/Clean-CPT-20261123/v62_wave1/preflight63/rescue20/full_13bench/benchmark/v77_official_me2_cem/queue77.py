import os,sys,tempfile,subprocess,threading,fcntl,resource,socket,json,time,hashlib,csv,traceback
from pathlib import Path
import numpy as np
Y=Path(__file__).resolve().parent;B=Path.cwd().parents[3];mb=B/'mb1_official_benchmark_20261015'
sys.path[:0]=[str(Y.parent/'me2_24576012_r2'),str(mb/'code')]
import testset as ts
from common import Planes
from metrics24 import VolumeScore,msa,collect,dump,read
M={a['id']:a for a in read(mb/'MB1_benchmark_manifest.json')['entries'] if a['dataset']!='TEM-100'}
sp={a['volume_id']:a['spacing_zyx_nm'] for a in read(Path('../../routeA_3dflow_20261215/01_SPACING_MANIFEST.json')) if a['dataset']=='MB1'}
assert len(M)==6 and set(M)==set(sp)
keys=list(M)+[k for k in ts.case if k!=ts.pyra]
def load(k,field):
 if k not in M:return ts.load24(k,field)
 if field=='mask':return None
 a=M[k];path=Path(a['image_path' if field=='image' else 'label_path'])
 assert hashlib.file_digest(path.open('rb'),'sha256').hexdigest()==a['image_file_sha256' if field=='image' else 'gt_file_sha256']
 p=Planes(path,a['shape_zyx']);ar=np.stack([p[i]for i in range(p.shape[0])]);p.close();return ar
def eval77(pred,k,model,cost):
 gt=load(k,'instances');valid=load(k,'mask')
 assert pred.shape==gt.shape
 s=VolumeScore()
 for i in range(len(gt)):s.add(gt[i],pred[i],None if valid is None else valid[i]>0)
 row=collect(s,model,k);row.update(msa(s),**cost,dataset='MB1' if k in M else ts.case[k]['dataset'])
 if k not in M:assert len(s.gt)==int(ts.case[k]['valid_instances'])
 import types
 mod=types.ModuleType("official_metrics")
 exec(compile(ts.meta.read("evaluation/reference_metrics.py"),"v24576012/reference_metrics.py","exec"),mod.__dict__)
 official=mod.instance_segmentation_metrics(pred,gt,valid_mask=valid,chunk_depth=2,matching="pyconnectomics")
 for a,b in zip(["TP","FP","FN","PQ3D","SQ","RQ"],["instance_tp","instance_fp","instance_fn","panoptic_quality","segmentation_quality","recognition_quality"]):
  row[a]=official[b]
 ious=[z[2]for z in official["matches"]]
 scores=[]
 for n in range(50,100,5):
  hit=sum(a>=n/100 for a in ious)
  den=official["n_pred"]+official["n_true"]-hit
  scores.append(hit/den if den else 1.)
 assert abs(row["mSA"]-np.mean(scores))<1e-6
 row['reference_checked']=True
 return row
def report(mode):
 d=Y/mode
 with open(d/'table.lock','a') as fp:
  fcntl.flock(fp,fcntl.LOCK_EX)
  rows={k:read(d/(k+'.json')) for k in keys+[ts.pyra] if (d/(k+'.json')).exists()}
  with (d/'metrics.part').open('w') as out:
   fields='model volume mSA PQ3D SQ RQ Dice3D TP FP FN seconds peak_gpu rss'.split()
   c=csv.DictWriter(out,fields,extrasaction='ignore');c.writeheader();c.writerows(rows.values())
   for name,v in [('MB1-6',list(M)),('ME2-10',keys[6:]),('ME2-11',list(ts.case)),('ME2-8',list(ts.case))]:
    if set(v)<=rows.keys():
     groups={k:[k]for k in v}
     if name=='ME2-8':
      groups={}
      for k in v:groups.setdefault(rows[k]['dataset'],[]).append(k)
      assert len(groups)==8
     c.writerow(dict(model=mode,volume=name,**{f:np.mean([np.mean([rows[k][f] for k in g])for g in groups.values()]) for f in fields[2:]}))
  (d/'metrics.part').replace(d/'metrics.csv')
def work(mode,k):
 d=Y/mode;d.mkdir(exist_ok=True);out=d/(k+'.json')
 with open(d/(k+'.lock'),'a') as l:
  try:fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:return
  if out.exists():return
  print('START',mode,k,time.ctime())
  with tempfile.TemporaryDirectory(dir=d) as path:
   w=Path(path);dz=sp[k][0] if k in M else ts.spacing(k)[0]
   if mode in ('ais','zs','ft'):
    np.save(w/'input.npy',load(k,'image'))
    exe=B/('frontier_baselines_20261202/envs/microsam2/bin/python' if mode=='ais' else 'mv4_official_mitonet_20261014/venv/bin/python')
    subprocess.run([exe,'-Bu',Y/'baseline.py',mode,w,str(dz)],check=True)
   else:subprocess.run([sys.executable,'-Bu',Y/'self77.py',mode,k,w],check=True)
   row=eval77(np.load(w/'pred.npy',mmap_mode='r'),k,mode,read(w/'cost.json'))
   row['rss']=max(row['rss'],resource.getrusage(0).ru_maxrss/2**20)
   dump(out,row);report(mode);print('DONE',row)
def main(mode,idx='0'):
 n=4 if mode=='ais' else 1
 for k in keys[int(idx)::n]:
  try:work(mode,k)
  except Exception:traceback.print_exc();raise
 if int(idx):return
 while not all((Y/mode/(k+'.json')).is_file()for k in keys):threading.Event().wait(120)
 with open(Y/(socket.gethostname()+'.pyra'),'a') as fp:
  fcntl.flock(fp,fcntl.LOCK_EX)
  while int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])<385*1024**2:threading.Event().wait(180)
  work(mode,ts.pyra)
if __name__=='__main__':
 if sys.argv[1]=='dev':
  X=Y.parents[1]/'research'/Y.name
  for k in read(X/'DATA_MANIFEST.json')['fold']['val']:
   with tempfile.TemporaryDirectory(dir=X) as tmp:
    subprocess.run([sys.executable,'-Bu',Y/'self77.py',sys.argv[2],k,tmp],check=True)
 else:main(*sys.argv[1:])
