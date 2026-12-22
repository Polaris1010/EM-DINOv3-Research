import sys,hashlib
from pathlib import Path
m,k=sys.argv[1:]
py=k=='me2-pyra_test01'
src=Path('pyra24.py' if py else 'external23.py')
assert hashlib.sha256(src.read_bytes()).hexdigest()==('279503020b4e7d5aa026ac1f6001ad15216d445f3a9080ca283e1c8a7d1c4a70' if py else '694d2945c7bc1a1d6a32630ab417f36f04f5079fe2ad7a88af8498bb1b5a0e0b')
code=src.read_text()
if m.endswith('_6k'):
    path=next(Path('rescue20/FG1_CleanC0_100k_10k').glob('results/**/checkpoint_best.pth'))
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    assert h.hexdigest()=='385a377d63b7a3032faeb3d8fa1e7a7a23f4f988c8a07b3c94882dc878cc64d9'
    code=code.replace("trajectory=name=='FG1_CleanC0_100k_10k_at2k'","trajectory=True").replace("'actual':2000","'actual':6000").replace("else 2000)","else 6000)").replace("run/'iteration_2000.pth'",f"Path({str(path)!r})")
    assert str(path) in code and 'else 6000)' in code
import json,os
W29=Path('rescue20/full10k_three_tracks')
lock=json.loads(Path('rescue20/mve_three_tracks/lock.json').read_text())
code=code.replace("root/'extra23'/'volumes'", "root/'full10k_three_tracks'/'volumes'")
code=code.replace('>.95','>'+str(lock['seed'])).replace('>.6','>'+str(lock['fg']))
if m.startswith('FG1_Affcos'):
    code=code.replace('model.load_state_dict(state,strict=True)','from aux27 import Aff;model=Aff(model);model.load_state_dict(state,strict=True)')
    code=code.replace('sums=np.zeros((3,','sums=np.zeros((10,').replace('dtype=torch.float16): y=model(x)','dtype=torch.bfloat16): y=model(x).float().sigmoid()').replace('len(x),3,*patch','len(x),10,*patch')
    code=code.replace('sums/=count','for z0 in range(0,len(count),8):sums[:,z0:z0+8]/=count[z0:z0+8]').replace('assert np.isfinite(sums).all()','assert all(np.isfinite(x).all() for c in sums for x in c)')
    code=code[:code.index('    full=np.zeros(shape')]+"""
    import subprocess,tempfile
    ratio=np.array(orig)/np.array(crop)
    with tempfile.TemporaryDirectory(dir=out) as td:
        f=Path(td)/'prob.npy';g=Path(td)/'mws.npy'
        np.save(f,sums);del sums
        subprocess.run([str(B.parent/'envs/microsam/bin/python'),'-B','mwsdecode27.py',str(f),str(g)],check=True)
        lab=np.load(g,mmap_mode='r')
        ids=np.zeros(shape,np.uint32)
        for z in range(0,crop[0],8):
            size=(min(8,crop[0]-z),*crop[1:])
            sl=tuple(slice(a,a+n) for a,n in zip(np.array(offsets)+[z,0,0],size))
            ids[sl]=ndi.affine_transform(lab,np.diag(ratio),(ratio-1)*.5+[ratio[0]*z,0,0],output_shape=size,order=0,mode='nearest',prefilter=False)
        return ids
""" +code[code.index('name_global=name'):]
    code=code[:code.index('    p,b=main(key,dest)')]+'    ids=main(key,dest)\n'+code[code.index('    counts_full=np.zeros'):]
code=code.replace('    s=VolumeScore();planes=[]',f"""    lut=counts_full<math.ceil({int(lock['nm3'])}/float(np.prod(spacing)))
    for plane in ids:plane[lut[plane]]=0
    (dest/'frozen.json').write_text({json.dumps(lock)!r})
    s=VolumeScore();planes=[]""")
assert "full10k_three_tracks" in code and "lut=counts_full" in code
if os.getenv('COMPILE_ONLY'):compile(code,str(src),'exec')
else:exec(compile(code,str(src),'exec'))

if not os.getenv('COMPILE_ONLY'):
    from notes29 import append_final
    append_final()
