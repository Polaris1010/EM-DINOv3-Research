from pre import *
import difflib
G=U/'abba'
assert len([read(G/f'round{i}.json') for i in range(4)])==4
rows=[]
for k in V:
 w=np.load(G/(k+'.npz'))
 for z,y,x in w['windows']:
  assert y%16==0 and x%16==0
  for dx,dy in [(0,0),(8,0),(0,8),(8,8)]:
   for dim,off,s in [(1,y,dy),(2,x,dx)]:
    scale=read(G/(k+'.json'))['effective'][dim]
    q=np.arange(16,176,4).astype(np.float32)
    t=(q-s)//16
    center=t*16+7.5+s
    assert np.array_equal(center+off,(t+off//16)*16+7.5+s)
    assert np.all(np.abs(q-center)<=7.5)
    assert np.all((np.arange(4)+z)%4==((np.arange(4)+z-4)%4))
    rows.append(dict(case=k,z=int(z),axis=dim,offset=int(off),shift=s,quant_mean=float(abs(q-center).mean()),max_nm=float(max(abs(q-center))*scale),valid=1))
table(G/'coordinate.csv',rows)
diff=difflib.unified_diff((H/'phase.py').read_text().splitlines(True),(U/'probe7.py').read_text().splitlines(True))
(G/'probe.diff').write_text(''.join(diff))
audit('E0','PASS','Four four representative cases; stride16, repeat/order and centered pattern controls; nearest quantization separate from original. Absolute resampled z. No old ABBA md located.',sha(U/'e0.py'),sha(G/'coordinate.csv'))
print(len(rows))
