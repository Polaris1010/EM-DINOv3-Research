from base8 import *
import datetime
def add(stage,st,hyp,obs,conf,control,scope,next8):
 dest=Y/'audit/stage_reviews.jsonl'
 if dest.exists() and any((x['stage'],x['status'])==(stage,st) for x in map(json.loads,dest.read_text().splitlines())):return
 with dest.open('a') as fp:
  fp.write(json.dumps(dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),stage=stage,status=st,modules=read(U/'audit/modules.json'),hypothesis=hyp,evidence=obs,counter_and_confounds=conf,simple_control=control,scope=scope,next_or_reversal=next8,provenance='manual one reviewer, R7 verified methods and LayerScale https://arxiv.org/abs/2103.17239; prior scaling work prevents novelty claim from a cap alone'))+'\n')
if __name__=='__main__':
 assert read(Y/'status/data_ok')['n']==38
 add('S0','PASS','Paired R11 inputs',sha(Y/'audit/inputs.csv'),'No server HEAD. Pyra val01 cache vs guard, published snapshot only','Bind actual R11 caches to hashes','internal only','exclude comparison on drift')
 add('S1','PASS','Per-item R8 formula limits Stage2',read(Y/'status/s1_ok'),'saturation cancels radial gradients; zip unavailable','original, half, cap3 vs cap4, actual FG1; no Stage3 op change','engineering only, manual formula port','check raw growth and SGD before stability claim')
 for s in ('S2-200','S2-2k','S2-6k','S2-10k','G','A','V','D'):
  add(s,'OPEN',{'G':'EDT threshold risks','A':'stride4 complement','V':'CPT gain and mask','D':'stable substrate vs mechanism'}.get(s,'R11 paired trajectory with bounded residual'),sha(Y/'protocol.json'),'coadaptation, seed, small GT and missing signals','H vs C4, C3, M4, P4; G0/G1/G2; A0-A3','internal 8 source PQ V0; V15 secondary','reject when semantic or fragment cost offsets gain')
