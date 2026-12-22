from pathlib import Path
import sys,os
folder=Path(__file__).resolve().parent
code=(folder/'border_ext.py').read_text()
code=code.replace('assert original.exists()\nbaseline=read(original)',"""baseline=read(original) if original.exists() else None
assert baseline is not None or key=='salivary_gland'""")
code=code.replace("assert baseline['thresholds']==lock['thresholds']", """import time
if baseline is None:
    print('paired original inference',name,key)
    tick=time.time()
    shared_probs=main(key,dest)
    cost0=time.time()-tick
    baseline=score(shared_probs,lock['thresholds'],name,key,spacing,truth,valid)
    baseline.update(dataset=ds,seconds=time.time()-tick,inference_seconds=cost0,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    dump(out/'paired_original.json',baseline)
    original.parent.mkdir(exist_ok=True,parents=True)
    try:os.link(out/'paired_original.json',original)
    except FileExistsError:assert read(original)['PQ3D']==baseline['PQ3D']
assert baseline['thresholds']==lock['thresholds']
def slices():
    if hasattr(raw,'chunks'):
        for z in range(0,shape[0],16):
            yield from raw[z:z+16]
    else:
        for z in range(shape[0]):yield np.asarray(raw[z])
print('checking native border',name,key,shape)
""")
code=code.replace('for z in range(*box[0]):num+=int(mask2(np.asarray(raw[z]))[sl].sum())',"""for z,plane in enumerate(slices()):
    if z in range(*box[0]):num+=int(mask2(plane)[sl].sum())
print('edge pixels',num)""").replace('probs=main(key,dest)\n        method=',"probs=shared_probs if 'shared_probs' in globals() else main(key,dest)\n        method=").replace("for i in range(len(probs[0])):probs[0][i][mask2(np.asarray(raw[i]))]=0","for i,plane in enumerate(slices()):probs[0][i][mask2(plane)]=0")
code=code.replace("and (R/('pyra_'+name+'.log')).read_text().find('native probabilities saved')>=0","and any('native probabilities saved' in f.read_text() for f in [R/('pyra_'+name+'.log'),R/'pyra_fg1_94.log' if name=='FG1_BCD_10k' else R/'none'] if f.exists())")
exec(compile(code,'border_ext.py','exec'))
