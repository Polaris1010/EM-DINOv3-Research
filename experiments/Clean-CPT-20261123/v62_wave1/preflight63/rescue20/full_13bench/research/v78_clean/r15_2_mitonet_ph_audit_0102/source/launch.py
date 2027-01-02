from core import *
from ph import claim
assert node=='98'
claim(0)
ids=['me2-beta_test0'+str(i) for i in [1,2,3]]
assert all(read('audit/'+k+'.json')['zero']>.5 and read('audit/'+k+'.json')['edge_zero']>.95 for k in ids)
cases=[('BETA',k) for k in ids]+[('BETA_GRAY',ids[0])]+[(t,'tem') for t in ('T0','T1','T2','T3')]+[(i,'c_elegans') for i in ('C0','C1','C2')]+[('STAR',k) for k in ('hela_cell','fly_brain','lucchi_pp','glycolytic_muscle','salivary_gland')]
save('audit/inference_plan.json',dict(order=cases,conditional='lowest voxel count Beta 01 only, zero dominates >50%, >95% XY side border zero, zero to round(0.57571*255)=147, no changes to nonzero intensity, same model and scoring. No further controls.',weights=read('s0_mitonet_param_diff.json')['weight_sha'],cutoff='12:50 UTC',sha=sha('source/mito.py')))
for mode,k in cases:
 if time.time()>=datetime.datetime(2027,1,2,12,50,tzinfo=datetime.timezone.utc).timestamp():break
 tag=mode+'_'+k
 if k=='tem':done=all((X/'pred'/mode/(r['image_id']+'.json')).exists() for r in tab('audit/tem_infer.csv'))
 else:done=(X/'pred'/mode/(k+'.json')).exists()
 if done:continue
 assert budget()['safe']>55 and budget()['free']>100
 f=X/'logs'/(tag+'_'+str(int(time.time()))+'.log')
 print(time.ctime(),tag,f.name,flush=True)
 with f.open('w') as h:
  a=sp.run([MM/'venv/bin/python','-Bu','source/mito.py',mode,k],stdout=h,stderr=h)
 if a.returncode:
  print('ERROR',a.returncode,tag,flush=True);break
 print('OK',tag,flush=True)

