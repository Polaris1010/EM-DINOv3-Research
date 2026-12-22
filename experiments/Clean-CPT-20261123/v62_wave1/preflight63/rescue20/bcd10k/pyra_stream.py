"""Preserve original tiling, order, FP32 blend and global affine. Spill finished logits once."""
import os,sys,time,hashlib,threading
from pathlib import Path
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R))
src=(R/'predict.py').read_bytes()
assert hashlib.sha256(src).hexdigest()=='01975bfb28a448be7a08fcfa2526e80e2da1f67a61109b1942cf1bdae57c1998'
assert sys.argv[2]=='me2-pyra_test01'
wd=R/'spill'/sys.argv[1]
wd.mkdir(parents=True,exist_ok=True)
def available():
    return int(next(x for x in open('/proc/meminfo') if x.startswith('MemAvailable')).split()[1])/1048576
def ensure(gib):
    while available()<gib:
        print('RAM guard',available(),gib,flush=True)
        threading.Event().wait(60)
def spill(arr):
    arr.flush()
    arr._mmap.madvise(4)
def newfile(label,sz):
    return np.memmap(wd/(label+'.bin'),mode='w+',dtype=np.float32,shape=sz)
code=src.decode().replace('    sums=np.zeros((3,*im.shape),np.float32)\n    count=np.zeros(im.shape,np.float32)','''    assert orig==im.shape and all(a==b==0 for a,b in pads)
    ensure(95)
    sums=newfile('blend',(3,*orig))
    ring=np.zeros((3,patch[0],*orig[1:]),np.float32)
    count=np.zeros(ring.shape[1:],np.float32)
    first=0
    def commit(end):
        nonlocal first
        dz=end-first
        assert 0<dz<=patch[0] and count[:dz].min()>0
        for j in range(3):
            sums[j,first:end]=ring[j,:dz]/count[:dz]
        if dz<patch[0]:
            ring[:,:-dz]=ring[:,dz:].copy()
            count[:-dz]=count[dz:].copy()
        ring[:,-dz:]=0
        count[-dz:]=0
        first=end
        spill(sums)
        ensure(72)''')
a=code.index('            sums[(slice(None),*sl)]')
b=code.index('    shape=tuple(props',a)
code=code[:a]+'''            if sl[0].start>first:commit(sl[0].start)
            cut=(slice(None),*sl[1:])
            ring[(slice(None),*cut)]+=val*weight
            count[cut]+=weight
        if i%100==0:print(i,time.time()-t,available(),flush=True)
    commit(orig[0])
    del ring,count
''' +code[b:]
for var in ('full','edge','dist'):
    code=code.replace(var+'=np.zeros(shape,np.float32)',var+"=newfile('"+var+"',shape)")
code=code.replace('        full[sl],edge[sl],dist[sl]=q','''        assert np.isfinite(q).all()
        full[sl],edge[sl],dist[sl]=q
        if z%64==0:
            for arr in (full,edge,dist,sums):spill(arr)
            ensure(68)''')
code=code.replace('    return full,edge,dist','''    for arr in (full,edge,dist):spill(arr)
    print('native probabilities saved',time.ctime(),flush=True)
    return full,edge,dist''')
code=code.replace('row=score(probs',"""ensure(385)
print('decode',time.ctime(),available(),flush=True)
row=score(probs""")
assert 'commit(orig[0])' in code and 'ensure(385)' in code and 'def commit' in code
exec(compile(code,str(R/'predict.py'),'exec'))
