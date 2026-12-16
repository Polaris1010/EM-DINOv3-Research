"""Build the 2x2 summary after all eight internal validation receipts exist."""
import csv,json
from pathlib import Path

arms=('A0','A05','A0-NR','A05-NR')
volumes=('jiang25_vol2','muller21_high_c1')
metrics=('Dice3D','IoU3D','PQ3D','SQ3D','RQ3D','AP50_3D','AP75_3D','MAE3D','VI_split','VI_merge')

def load(directory,arm,volume):
    v=json.loads((directory/arm/f'screen{volume}.json').read_text())
    ap=v['AP50_3D'];rq=2*ap/(1+ap)
    v.update(RQ3D=rq,SQ3D=v['PQ3D']/rq if rq else 0,IoU3D=v['Dice3D']/(2-v['Dice3D']))
    return v

def run(root,out):
    rows=[]
    for v in volumes:
        data=[load(root,a,v) for a in arms]
        for metric in metrics:
            a,b,c,d=(x[metric] for x in data)
            rows.append(dict(volume=v,metric=metric,A0=a,A05=b,A0_NR=c,A05_NR=d,
                             context=((b-a)+(d-c))/2,remove_raw=((c-a)+(d-b))/2,
                             interaction=(d-c)-(b-a)))
    out.mkdir(parents=True,exist_ok=True)
    with (out/'factorial_by_volume.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
    doc=['# Context and Raw-Skip on internal development volumes','',
        'One decoder seed. Context and removal effects average the two matched differences. Interaction is the context gain without Raw-Skip minus the context gain with Raw-Skip.','',
        '| Volume | Metric | A0 | A0.5 | A0-NR | A05-NR | Context | Remove Raw-Skip | Interaction |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        doc.append('|'+r['volume']+'|'+r['metric']+'|'+''.join(f'{x:.5f}|' for x in list(r.values())[2:]))
    (out/'FACTORIAL_SUMMARY.md').write_text('\n'.join(doc)+'\n',encoding='utf8')

if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]),Path(sys.argv[2]))
