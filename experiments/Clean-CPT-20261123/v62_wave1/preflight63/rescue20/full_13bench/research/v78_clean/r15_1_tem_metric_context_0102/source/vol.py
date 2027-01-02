from core import *
import numpy as np,pickle
PF=B.parents[3];I=PF/'rescue20/bcd10k'
sys.path.append(str(B.parent/'v76/ME2_official_dev_23_11'))
import revised_sources as rs
T=B.parent/'v77_official_me2_cem/official_retry1/prepared/Dataset962_BCFull/nnUNetPlans_3d_fullres'
keys=rs.fold['val'];assert keys==sorted(['me2-'+k+'_val01' for k in 'beta jurkat macro mossy podo sperm stem'.split()]+['me2-pyra_val0'+str(i) for i in range(1,5)])
def volume(k):
 assert k in keys
 return np.load(T/(k+'.npy'),mmap_mode='r')[0],pickle.load((T/(k+'.pkl')).open('rb'))
def paths(k):
 assert k in keys
 return rs.paths(k)
def rawvol(k):
 return np.asanyarray(rs.nib.load(paths(k)[0]).dataobj).T
def mask(k):
 p=paths(k)
 return np.asanyarray(rs.nib.load(p[2]).dataobj).T>0 if len(p)>2 else None

