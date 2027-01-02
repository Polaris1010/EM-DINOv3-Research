from agg import *
sys.path.insert(0,str(T/"me2_24576012_r2"))
import testset as ts
R=X/'resources'
def resources():
 gpu=[];h=[];trace=[];states=[]
 for n in [99,97,98,91,92,94,95]:
  if n in [91,92]:
   h.append(dict(node=n,state='SKIPPED: trusted SSH host mapping not verified'));continue
  for q in 'ab':
   b=read(R/f'{n}_{q}.json');cards=b.pop('gpu')
   gpu.extend([dict(t=q,ts=b['time'],**x) for x in cards])
   h.append(dict(t=q,state='READ',**b))
 for p in sorted(R.glob('trace_*.jsonl')):
  t=p.stem[6:]
  for x in p.read_text().splitlines():
   if x.endswith('}'):trace.append(dict(task=t,**json.loads(x)))
 for p in sorted((X/'locks').iterdir()):
  if not (p/'owner').is_file() or p.name.startswith('GPU-'):continue
  status=next((v for v in ('DONE','FAILED') if (p/v).is_file()),'PENDING_VERIFICATION')
  a=read(p/status) if status!='PENDING_VERIFICATION' else read(p/'owner')
  d=[r for r in trace if r['task']==p.name]
  states.append(dict(a,state=status,trace_peak_allocated_mib=max([int(w['gpu']) for w in d if w['gpu'].isdigit()] or [0]),rss_trace_GiB=max([int(x['VmHWM'].split()[0])/2**20 for x in d] or [0]),observations=len(d),last_seen=max([r['time'] for r in d] or [0])))
 for name,r in [('gpu_map',gpu),('host_budget',h),('memory_trace',trace),('workers',states)]:write(R/(name+'.csv'),r)
 return states
def source_info():
 res={}
 for k in me:
  x=ts.case[k]
  res[k]=dict(release='24576012',grid=ts.shape(k),spacing=ts.spacing(k),image=ts.sha[x['image']],gt=ts.sha[x['instances']],mask=ts.sha[x['mask']] if x['mask'] else 'all',validGT=x['valid_instances'],registered=True)
 for k in mb:
  x=ref.mbdata.M[k]
  res[k]=dict(release='EMPIAR-10982',grid=x['shape_zyx'],spacing=ref.mbdata.sp78[k],image=x['image_file_sha256'],gt=x['gt_file_sha256'],mask='all',registered=True)
 for k,x in ids.items():res[k]=dict(release='EMPIAR-10982',grid=x['shape'],spacing='UNKNOWN',image=x['image_sha'],gt=x['gt_sha'],mask='all',validGT=x['ids'],registered=True)
 write(J/'input_hashes.csv',[dict(case=k,**x) for k,x in res.items()])
 return res
if __name__=='__main__':
 states=resources()
 h=source_info()
 weights=read(J/'weights.json')
 hw={x['path']:x['hash'] for x in tab(X/'fairness/versions.csv')}
 weights.update(dict(zip(native,[hw[k] for k in ['MitoNet_v1.pth','ft_best.pt','hvit_s_em_mito','hvit_s_em_mito']])))
 manifest=[];reg=[]
 for m in modules:
  for k in me+mb+list(ids):
   tt=k in ids
   d=X/'pred'/(('tem_' if tt else 'py_')+m)
   comp=d/(k+'.json' if tt else 'READY')
   if not tt and m in models and k!=pyra:comp=ref.path14(m,k)/'READY'
   s=path(m,k)
   data=rec(m,k);vx={x['view']:x for x in data}
   assert len(vx)==len(data)
   expected_views=look(m,2 if tt else 3)
   extra=set(vx)-set(expected_views);assert not extra
   reuse='R15_INFERENCE' if tt and m!=native[0] or k==pyra and (m in models or m==native[3]) else 'ORIGINAL_RECOUNT' if tt or m==native[3] else 'R14_RECONSTRUCTION' if m in models else 'HISTORICAL_RECEIPT_ONLY'
   ck=weights[m]
   engine='R11-frozen-half' if m in models else m
   for v in expected_views:
    ready=v in vx;info=vx.get(v,{})
    if ready and not tt and 'validGT' in h[k]:assert int(h[k]['validGT'])==info['GT'],(m,k)
    reg.append(dict(model=m,case=k,view=v,track=group(k),mode=reuse,state='READY' if ready else 'MISSING',reason='' if ready else ('score pending' if comp.exists() else 'prediction pending')))
    manifest.append(dict(reg[-1],**h[k],seed=seed(m),checkpoint=ck,checkpoint_scope='model name or current reference; per-key binary unavailable' if reuse=='HISTORICAL_RECEIPT_ONLY' else 'verified reference',engine=engine,preprocess='replicated_center' if tt and m in models else 'native 2D' if tt else 'R11 3D' if m in models else 'native 3D',protocol='tem/protocol_2d.yaml' if tt else 'protocol.yaml',env='fairness/versions.csv, resources/host_budget.csv',score=sha(X/'source/scoring.py') if reuse!='HISTORICAL_RECEIPT_ONLY' else 'historical native; no mask',origin=str(s.relative_to(X)),evidence_sha=sha(s) if ready else None,output_hash=info.get('pred_sha',info.get('pre_filter')),receipt=sha(comp) if comp.is_file() else None,grid_out=h[k]['grid']))
 write(X/'registry.csv',reg);write(X/'manifest.csv',manifest)
 assert len(reg)==3480 and len({(x['model'],x['case']) for x in reg})==1872
 counts=[]
 for l in ['ME2-10','Pyra','MB-1-3D6','TEM-100','TOTAL']:
  sub=[r for r in reg if r['track']==l or l=='TOTAL']
  pairs={(r['model'],r['case']) for r in sub}
  bad={(r['model'],r['case']) for r in sub if r['state']!='READY'}
  counts.append(dict(track=l,keys=len(pairs),complete=len(pairs-bad),views=len(sub),verified=sum(r['state']=='READY' for r in sub),**{q:len({(r['model'],r['case']) for r in sub if r['mode']==q}-bad) for q in sorted(set(r['mode'] for r in reg))}))
 write(J/'key_counts.csv',counts)
 print(counts[-1])
