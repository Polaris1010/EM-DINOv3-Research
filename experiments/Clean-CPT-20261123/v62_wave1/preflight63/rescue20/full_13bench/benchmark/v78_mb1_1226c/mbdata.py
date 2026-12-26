import os,sys,json,csv,hashlib
from pathlib import Path
import numpy as np
base=Path.cwd().parents[3]/'mb1_official_benchmark_20261015'
sys.path.insert(0,str(base/'code'))
from common import Planes
M={a['id']:a for a in json.load(open(base/'MB1_benchmark_manifest.json'))['entries'] if a['dataset']!='TEM-100'}
sp78={a['volume_id']:a['spacing_zyx_nm'] for a in json.load(open('../../routeA_3dflow_20261215/01_SPACING_MANIFEST.json')) if a['dataset']=='MB1'}
assert set(M)==set(sp78)==set('c_elegans fly_brain glycolytic_muscle hela_cell lucchi_pp salivary_gland'.split())
assert sum(x['shape_zyx'][0] for x in M.values())==2495
models78=['N0_10k','R01_FG1_10k','R11_FG1_10k','C9_FG1_10k','P0_FG1_10k']
def load78(k,image):
 row=M[k]
 path=Path(row['image_path' if image else 'label_path'])
 with path.open('rb') as fd:assert hashlib.file_digest(fd,'sha256').hexdigest()==row['image_file_sha256' if image else 'gt_file_sha256']
 h=Planes(path,row['shape_zyx'])
 ar=np.empty(row['shape_zyx'],dtype=h[0].dtype)
 for i in range(len(ar)):ar[i]=h[i]
 h.close()
 return ar
