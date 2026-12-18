import json,statistics,math
from pathlib import Path
ref={}
for arm in ['C00_b','C10_b']:
    ranks=[]
    for rank in range(3):
        d=Path(arm)
        rr=list(map(json.loads,(d/f'steps_rank{rank}.jsonl').read_text().splitlines()))
        assert len(rr)==200 and rr[-1]==json.loads((d/f'result_rank{rank}.json').read_text())
        for i,r in enumerate(rr):
            assert r['rank']==rank and r['step']==i+1
            sig=tuple(r[k] for k in ('sample_digest','sample_chain','aug_sha','views_sha','lr','mv'))
            assert sig==ref.setdefault((rank,i),sig)
            assert 0<r['erank']<=256 and r['grad_norm']>0 and math.isfinite(r['grad_norm']+r['loss'])
        ranks.append(rr)
    for group in zip(*ranks):
        assert len({x['sample_chain'] for x in group})==1
        assert len({x['grad_norm'] for x in group})==1
    allrows=sum(ranks,[])
    def mean(k,rows=allrows):return statistics.mean(x[k] for x in rows)
    print(json.dumps(dict(arm=arm,steps=len(rr),chain=rr[-1]['sample_chain'],mv=sum(x['mv'] for x in allrows),
        seconds=max(rs[-1]['wall_seconds'] for rs in ranks),steady_s=mean('step_seconds',[x for x in allrows if x['step']>20]),
        peak=[max(x['gpu_peak_used_bytes'] for x in rs)/2**30 for rs in ranks],
        last_loss=mean('loss',[rs[-1] for rs in ranks]),mean_loss=mean('loss'),grad=mean('grad_norm'),
        erank=mean('erank'),min_rank=min(x['erank'] for x in allrows),components={k:statistics.mean(x['loss_components'][k] for x in allrows) for k in rr[0]['loss_components']}),allow_nan=False))
