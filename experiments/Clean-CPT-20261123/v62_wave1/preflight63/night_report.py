"""Read-only snapshot; run from preflight63 on shared storage."""
import json,csv,io
from pathlib import Path
def report():
    p=Path('w2_b')
    table=['# Overnight CPT and downstream snapshot','','|Run|Completed updates|Last rank 0 FP32 loss|Complete checkpoints|','|---|---:|---:|---|']
    for a in ['C00/formal','C10/formal','C01-aug/smoke','C01-aug/formal','C01/smoke','C11/smoke']:
        d=p/a
        steps=[]
        for rank in range(3):
            f=d/f'steps_rank{rank}.jsonl'
            x={}
            if f.exists():
                for line in f.open():
                    if line.endswith('\n'):x=json.loads(line)
            steps.append(x)
        n=min(x.get('step',0) for x in steps)
        ck=','.join(str(json.loads(q.read_text())['step']) for q in sorted(d.glob('checkpoints/*/COMPLETE.json')))
        table.append(f"|{a}|{n}|{steps[0].get('loss_fp32','pending')}|{ck}|")
    table+=['','## Matched 2k internal volumes','','|Run|Dice3D|PQ3D|','|---|---:|---:|']
    for a in sorted(Path('night98').glob('N?_*/*READY')):
        s=json.loads((a.parent/'scores.json').read_text())
        table.append(f"|{a.parent.name}|{s['Dice3D']:.6f}|{s['PQ3D']:.6f}|")
    out={}
    for name in ['night98/matched2k.csv','night95/T1/choices.csv','night95/tri/tri.csv']:
        f=Path(name)
        if f.exists():out[f.name]=f.read_text()
    table+=['','## Five regimes','','Kidney, Han24 and Kunduri are training sources. Jiang and Müller are internal validation. The shared readout is the P0 Head D. Matched historical heads are reported separately. New CPT checkpoints use the frozen P0 readout, so their Dice measures transfer. Cross-volume register probes classify applied synthetic transformations. T1a searches polarity, T1b contrast and T1c both. Calibration uses eight central windows per volume without GT. The tri-plane smoke compares equal and resolution-weighted intersection distillation on real train volumes, a mechanism approximation rather than a full Manekko reproduction.','','|Run|Volume|Split|Dice|','|---|---|---|---:|']
    for f in sorted(Path('night98').glob('*/DONE')):
        for name in ('volumes.csv','attributes.csv','probe.csv'):
            data=(f.parent/name).read_text()
            out[f.parent.name+'_'+name]=data
            if name=='volumes.csv':
                for r in csv.DictReader(io.StringIO(data)):
                    table.append(f"|{f.parent.name}|{r['volume']}|{r['role']}|{float(r['Dice']):.6f}|")
    out['28_OVERNIGHT.md']='\n'.join(table)+'\n'
    return out
if __name__=='__main__':print(json.dumps(report()))
