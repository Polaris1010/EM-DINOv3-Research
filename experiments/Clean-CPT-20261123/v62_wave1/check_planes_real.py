import csv,json,ast
import numpy as np,zarr
from pathlib import Path
from planes import Plane
D=Path(__file__).resolve().parent
paths={x['volume_id']:x.get('zarr') for x in json.loads((D.parent/'routeA_3dflow_20261215/01_SPACING_MANIFEST.json').read_text())}
with (D/'real_axes.csv').open('x',newline='') as f:
    w=csv.writer(f)
    w.writerow(['volume','XY_XZ','XY_YZ','XZ_YZ','points','check'])
    for r in csv.DictReader((D/'split_audit.csv').open()):
        k=r['volume']
        g=zarr.open_group(str(D.parents[3]/'MitoVerse_data'/paths[k]),mode='r')
        sp=tuple(ast.literal_eval(r['zyx_nm']))
        assert tuple(g.attrs['mitoverse']['voxel_nm'][::-1])==sp
        center=np.array(g['img'].shape)//2
        v=g['img'][tuple(slice(i-32,i+33) for i in center)]
        assert v.shape==(65,65,65)
        views=[]
        for i,name in enumerate(['XY','XZ','YZ']):
            p=Plane(name,sp,tuple(32 if j==i else 0 for j in range(3)),(65,65),(65,65),(i==1,i==2),tuple((center-32)*sp))
            views.append((p,p.sample(v,0)))
        counts=[]
        for i,j in [(0,1),(0,2),(1,2)]:
            a,im=views[i];b,jm=views[j]
            rc,m,_=a.overlap(b,1)
            q=rc[m].round().astype(int)
            assert m.sum()==65
            np.testing.assert_array_equal(im[m],jm[q[:,0],q[:,1]])
            counts.append(m.sum())
        w.writerow([k,*counts,int(v.size),'PASS'])
        print(k,counts,flush=True)
