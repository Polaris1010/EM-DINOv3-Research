from core import *
import sys,numpy as np
sys.path.append(str(B.parents[1]/'benchmark/me2_24576012_r2'))
import testset as ts
sys.path.append(str(MB/'code'))
from common import Planes
beta=['me2-beta_test0'+str(i) for i in [1,2,3]]
mb=['c_elegans','hela_cell','fly_brain','lucchi_pp','glycolytic_muscle','salivary_gland']
tm=tab(R/'tem/manifest_100.csv')
vol={i['id']:i for i in read(MB/'MB1_benchmark_manifest.json')['entries'] if i['dataset']!='TEM-100'}
sp={x['case']:json.loads(x['spacing']) for x in tab(R/'manifest.csv') if x['model']=='MitoNet-ZS' and x['track']=='MB-1-3D6'}
def load(k,what):
 if k in beta:return ts.load24(k,what)
 assert k in mb
 if what=='mask':return None
 r=vol[k];a=what=='image';p=r['image_path' if a else 'label_path']
 assert sha(p)==r['image_file_sha256' if a else 'gt_file_sha256']
 q=Planes(p,r['shape_zyx']);x=np.stack([q[i] for i in range(q.shape[0])]);q.close();return x

