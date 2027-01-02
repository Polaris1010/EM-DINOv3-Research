from core import *
import traceback
out=[];weights={};assert not os.getenv('CUDA_VISIBLE_DEVICES')
try:
 for i in (15,16,17):
  base=None
  for arm in ['PH','H','IB','PIB']:
   m=arm+'-'+str(i);p=ck(m);folder=p.parent
   f=read(folder/'config.json');cfg=f['config'];a=read(folder/'pair10000.json');u=read(folder/'DONE.json')
   print(m,cfg,a['steps'],u['updates'])
   assert cfg['encoder']==('P0' if arm in ['PH','PIB'] else 'Clean-C0_100k') and cfg['seed']==20261000+i
   assert cfg['half'] and not any(cfg.get(j) for j in ('cap','mask','zib')) and bool(cfg.get('hn'))==bool(cfg.get('peak'))==(arm in ('IB','PIB'))
   assert a['steps']==u['updates']==10000 and a['ME2']==7500 and a['CEM']==2500
   assert f['opt']==[dict(lr=.01,momentum=.99,weight_decay=3e-5,nesterov=True)]
   key=tuple(a[j] for j in ('cnn','sha','ME2','CEM'))
   if base is None:base=key
   assert base==key
   h=sha(p)
   if arm!='PH':assert h==read(A/'audit/plan.yaml')['weight_sha'][m]
   weights[m]=h
   out.append(dict(model=m,checkpoint=h,config=cfg,opt=f['opt'],cfg_sha=sha(folder/'config.json'),receipt=sha(folder/'DONE.json'),**a))
   write('audit/ph_comparison.csv',out)
 assert len(out)==12
 save('audit/ph_gate.json',dict(weights=weights,passed=True))
except Exception:
 traceback.print_exc();raise

