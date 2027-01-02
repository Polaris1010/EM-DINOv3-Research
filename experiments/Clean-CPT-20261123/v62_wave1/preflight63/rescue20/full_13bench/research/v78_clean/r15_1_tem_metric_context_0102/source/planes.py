from vol import *
assert Path('f2/decode_audit.csv').exists() and len(tab('f2/decode_audit.csv'))==2800
log('F5','start','Only internal 11, test Delta IB minus Delta PIB with H and R0 controls','Domain differences, resampled Z and island identity may change sign',['f2/decode_audit.csv','f1/tensor_checks.csv','source/planes.py'])
rows=[]
for k in keys:
 a,q=volume(k);N=len(a)-79;assert N>=5
 l,r=q['bbox_used_for_cropping'][0]
 ok=mask(k);used=set()
 for j in range(5):
  c=40+int((j+.5)*N/5)
  for z in sorted(range(40,40+N),key=lambda z:(abs(z-c),z)):
   pos=(z+.5)*(r-l)/len(a)-.5+l
   u=int(np.ceil(pos-.5))
   if u not in used and (ok is None or ok[u].any()):break
  else:raise ValueError(k)
  used.add(u)
  rows.append(dict(case=k,source=k[4:].split('_')[0],bin=j,planned=c,z=z,physical_native=pos,native=u,net_shape=a.shape,GT_shape=q['shape_before_cropping'],bbox=q['bbox_used_for_cropping'],spacing=rs.cases[k]['header_spacing_nm_zyx'],center_sha=hashlib.sha256(a[z].tobytes()).hexdigest()))
write('f5/planes.csv',rows)
write('f5/cache_decisions.csv',[dict(model=m+'-'+str(i),case=k,decision='PAIRED_NEW',reason='R11 sliding Z starts combine multiple offsets, single center required',weight=read(R/'audit/weights.json')[m+'-'+str(i)]) for m in ['H','PIB','IB'] for i in [15,16,17] for k in keys])
save('f5/protocol.yaml',dict(order='H PIB IB, REAL REPEAT, full XY in pairs',patch=[80,160,192],center=40,precision='BF16 inference FP32 gaussian logit merge, native inverse XY then sigmoid, historical border gate',mapping='voxel center nearest native, lower index tie, no interpolation of predictions across z',decoder='R15 solve2 R0 R7 V0',estimand='R7 PQ2D REPEAT minus REAL after shared preprocessing. Contrast IB vs PIB and H, R0 sensitivity. Mean planes then cases then 8 sources then 3 seeds ddof 1. retain native ID primary. 4-connectivity split sensitivity.',synthetic='arange(80) centered at 40',cache='do not reuse blended probabilities',score=sha(R/'source/scoring.py'),engine=sha('source/fwd.py'),code=sha('source/pair.py')))
assert len(rows)==55
Path('f5/SHA256SUMS').write_text(''.join(sha('f5/'+k)+'  '+k+'\n' for k in ['protocol.yaml','planes.csv','cache_decisions.csv']))
print(len(rows),sha('f5/SHA256SUMS'))

