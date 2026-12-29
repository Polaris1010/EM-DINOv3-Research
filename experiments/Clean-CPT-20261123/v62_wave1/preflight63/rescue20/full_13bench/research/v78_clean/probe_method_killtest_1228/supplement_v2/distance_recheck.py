from interfaces_cpu import *
import inspect,extra
base=W;W=W/'boundary_check';W.mkdir(exist_ok=True)
origfile=inspect.getsource(extra.prep)
def save(name,rows):
 with (W/name).open('x',newline='') as h:
  u=csv.DictWriter(h,fieldnames=list(rows[0]));u.writeheader();u.writerows(rows)
# Equivalent EDT to known invalid voxel on the full ROI; compute independently of original KDTree
src=origfile.replace('dist=cKDTree(np.argwhere(nd.binary_dilation(ok)&~ok)*sp)','dist=nd.distance_transform_edt(ok,sampling=sp)')
assert 'dist=cKDTree' not in src
exec(src)
with ProcessPoolExecutor(2) as pool:list(pool.map(prep,[V[7],V[3]]))

