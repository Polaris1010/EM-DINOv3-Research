from base8 import *
Q=Path(os.environ['b'])
modules=read(Y/'audit/modules.json')
def review(stage,state,claim,ref,counter,condition,decision,unknown=''):
 with (Y/'audit/stage_reviews.jsonl').open('a') as fp:
  fcntl.flock(fp,fcntl.LOCK_EX)
  print(json.dumps(dict(stage=stage,time=time.time(),state=state,modules=modules,method='single manual review + scripted evidence checks',claim=claim,evidence=ref,counter=counter,reconsider=condition,decision=decision,unknown=unknown),ensure_ascii=False),file=fp)
if __name__=='__main__':
 assert reserve('audit0')
 anchors=read(Y/'audit/anchors_ok')
 assert len(anchors)==16 and max(abs(t['macro8']-t['anchor']) for t in anchors)<.00005
 h=next(i for i in csv.DictReader((Q/'validation/history_comparability.csv').open()) if i['model']=='H-15')
 assert h['grade']=='A' and h['sha']==read(Y/'audit/anchor_H-15.json')['checkpoint']
 rows=[]
 for n in ['97','99']:
  rows+=read(Y/'audit'/('map'+n+'.json'))
  unit=read(Y/'audit'/('unit'+n+'.json'))
  assert unit['status']=='PASS' and unit['jobs']==jobs and unit['sha']==sha(Y/'source/patched/interfaces.py')
 assert len({r['uuid'] for r in rows})==8
 table(Y/'audit/gpu_map.csv',rows)
 dump(Y/'status/s1_ok',unit)
 dump(Y/'protocol.json',dict(version='R10-seedmargin-r1',matrix=[meta(m) for m in jobs],train=read(Y/'source/resolved_config.json'),fold=rs.fold,reference=anchors,
 sources='Pyra four validation blocks first, other seven equally; co-report 11-case',
 decoder='B>.85 C<.50 D>.25 B>.50 CC26 drop<20 watershed(-D) CC6 V0 primary V15 ceil(15e6/voxvol) before ROI, native R9 matching',main='IB vs H and HM V0 >=2pp and V15 >=1.5pp, small peak noninferior, S2 pending',dependencies=[read(Y/'audit'/('unit'+n+'.json')) for n in ['97','99']]))
 review('S0','OPEN','Strict comparison possible','audit/inputs.csv, audit/reference.csv','changed grid or Pyra ROI','check all files and model provenance','require data alignment before dispatch','historical git HEAD')
 review('S1','OPEN','same R9 except D','source/loss_diff.patch','ID interpolation can break edges','nonzero residual check, denominators and gradients','test on both hosts')
 review('S1','PASS','Peak equal gradient 0.25 vs 0.25 (1:100), no G gradient to B, ZIB keeps H zero coefficients','logs/checkmira-4090-{7,9}, audit/unit*.json','first fixture zero gate could not test .5; fixed synthetic nonzero','real prefix differs or nonfinite','gate by S0 and check prefix','live GPU behavior')
 review('S2','OPEN','paired sampling vs R9 within seed','training/{job}/trace.jsonl','hidden stage compensation, confounding by host','any divergence in CNN, labels, LR, data or IDs','isolate mismatched jobs, no extra training')

