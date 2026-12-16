import json,csv,sys
from pathlib import Path
import numpy as np,zarr
from v35_contact import contact,window_location
D=Path(__file__).resolve().parent
P=D.parent
DATA=P.parents[3]/'MitoVerse_data'
spl=json.loads((P/'splits_final.json').read_text())[0]
old=P.parent/'routeA_3dflow_20261215'
rows={r['volume_id']:r for r in json.loads((old/'01_SPACING_MANIFEST.json').read_text()) if r.get('zarr')}
groups=[zarr.open_group(str(DATA/rows[k]['zarr']),mode='r') for k in spl['train']]
def update(r,g,v,b):
    assert not np.any(b&(~v|(g==0)))
    r['valid']+=int(v.sum());r['foreground']+=int(((g>0)&v).sum());r['positive']+=int(b.sum())
def blank(k,kind):
    return dict(volume=k,scope=kind,valid=0,foreground=0,positive=0,windows=0,positive_windows=0)
def save(r):
    r['negative']=r['valid']-r['positive']
    r['foreground_negative']=r['foreground']-r['positive']
    r['empty_windows']=r['windows']-r['positive_windows']
    r['positive_ratio']=r['positive']/max(1,r['valid'])
    r['foreground_positive_ratio']=r['positive']/max(1,r['foreground'])
    with (D/'BOUNDARY_TRAIN_STATS.csv').open('a',newline='') as f:
        w=csv.DictWriter(f,r)
        if not f.tell():w.writeheader()
        w.writerow(r)
    print(r,flush=True)
assert not (D/'BOUNDARY_TRAIN_STATS.csv').exists()
window_stats=[blank(k,'scheduled_2k') for k in spl['train']]
for i in range(4000):
    j,z,y,x=window_location(groups,i,20261015)
    g,v,b=contact(groups[j],z,y,y+256,x,x+256)
    r=window_stats[j];update(r,g,v,b);r['windows']+=1;r['positive_windows']+=bool(b.any())
for r in window_stats:save(r)
n=sum(r['negative'] for r in window_stats);p=sum(r['positive'] for r in window_stats)
assert p>0
tmp=D/'weight.tmp'
tmp.write_text(json.dumps(dict(negative=n,positive=p,pos_weight=float(np.clip(np.sqrt(n/(p+1e-8)),1,50)),scope='4000 scheduled ME2 windows, seed 20261015')))
tmp.rename(D/'WEIGHT_READY.json')
for k,a in zip(spl['train'],groups):
    r=blank(k,'whole_volume')
    z,h,w=a['mito'].shape
    for i in range(z):update(r,*contact(a,i,0,h,0,w))
    save(r)
print('DONE',flush=True)
