"""Single-seed matched transfer table. Rank on the two internal validation volumes only."""
from pathlib import Path
import csv,io,time,json,statistics as st,sys
D=Path('w3_day')
tags=[a+'_30000' for a in ['C00','C10','C01-aug','C01','C11']]+['C01-aug_10000']
def rows(p):return list(csv.DictReader(p.open()))
def read(p):return json.loads(p.read_text())
def write(name,text):
 p=D/name
 tmp=p.with_suffix('.writing')
 tmp.write_text(text)
 tmp.replace(p)
def table(name,data):
 if not data:return
 h=io.StringIO()
 w=csv.DictWriter(h,fieldnames=list(data[0]))
 w.writeheader();w.writerows(data)
 write(name,h.getvalue())
def report():
 attributes=[];metrics=[];scores=[];volumes=[]
 for tag in tags:
    p=D/'probes'/tag
    h=D/'matched'/tag
    e=h/'eval'
    if (p/'DONE').is_file():
        a=rows(p/'attributes.csv');b=rows(p/'probe.csv')
        assert len(a)==80 and len(b)==120
        attributes.extend([dict(tag=tag,**r) for r in a])
        for layer in ['5','11','17','23']:
            data=dict(tag=tag,layer=layer)
            for mode,col in [('native','fg_gap'),('half','cosine'),('true_spacing','cosine'),('wrong_spacing','cosine')]:
                vals=[float(r[col]) for r in b if r['layer']==layer and r['mode']==mode and r[col]]
                data[mode]=st.mean(vals) if vals else ''
                data[mode+'_n']=len(vals)
            for token in ['patch','register']:
                for attr in ['invert','contrast']:
                    vals=[float(r['accuracy']) for r in a if r['layer']==layer and r['token']==token and r['attribute']==attr]
                    assert len(vals)==5
                    data[token+'_'+attr]=st.mean(vals)
            metrics.append(data)
    if not (e/'DONE').exists():continue
    r=rows(e/'volumes.csv')
    ck=read(h/'runs'/tag/'cellpose/trained.json')
    assert ck['step']==40000 and ck['exposures']==160000 and ck['seed']==20261014
    assert ck['weights_sha256']==read(e/'identity.json')['head_sha']
    if (p/'DONE').exists():assert read(p/'identity.json')['encoder']==read(e/'identity.json')['encoder']
    assert [int(i['z']) for i in r]==[256,281,100,1097,128]
    vals=[]
    for x in r:
        t,b,c=[int(x[k]) for k in ('tp','fp','fn')]
        v=2*t/(2*t+b+c)
        assert abs(v-float(x['Dice']))<1e-9
        vals.append(v)
        volumes.append(dict(tag=tag,**x))
    scores.append(dict(tag=tag,validation=st.mean(vals[2:4]),five=st.mean(vals),training=st.mean([vals[j] for j in [0,1,4]]),kidney=vals[0],han24=vals[1],jiang=vals[2],muller=vals[3],kunduri=vals[4],init=ck['head_init_sha256'],draws=ck['prefix_draw_sha256']))
 assert len({(x['init'],x['draws']) for x in scores})<=1
 scores.sort(key=lambda x:(not x['tag'].endswith('30000'),-x['validation']))
 table('matched_dice.csv',scores);table('matched_by_volume.csv',volumes)
 table('representation.csv',metrics);table('attributes_by_volume.csv',attributes)
 s=['# Wave 3 matched Head D','','Internal validation rank uses equal weights for Jiang and Müller. The five-volume mean includes training volumes Kidney, Han24 and Kunduri. The 10k augmentation control is separate. No external generalization claim.','','|Run|Internal|All five|Kidney|Han24|Jiang|Müller|Kunduri|','|---|---:|---:|---:|---:|---:|---:|---:|']
 for r in scores:s.append('|'+r['tag']+'|'+''.join(f'{r[k]:.5f}|' for k in ['validation','five','kidney','han24','jiang','muller','kunduri']))
 s+=['','All readouts use Wave 1 CEM only, seed 20261014, 40000 x 4, fixed 0.5 foreground threshold and Gaussian stride 120. C10 and C11 use measured XY spacing at inference and native RoPE on CEM crops without spacing. This comparison includes that inference difference.','','## Layer 23, equal volume mean','','|Run|fg gap|half cosine|wrong spacing cosine|patch inversion|register inversion|patch contrast|register contrast|','|---|---:|---:|---:|---:|---:|---:|---:|']
 for r in metrics:
    if r['layer']=='23':s.append('|'+r['tag']+'|'+''.join(f'{r[k]:.5f}|' for k in ['native','half','wrong_spacing','patch_invert','register_invert','patch_contrast','register_contrast']))
 s+=['','12 center windows per volume. Each attribute probe fits ridge regression on other training volumes and predicts synthetic inversion or a 0.8 contrast change on the held-out volume. Scores are balanced binary accuracy. Wrong spacing uses twice the true XY spacing relative to native model operation. Half uses the same FOV at 128 px. fg gap is mean normalized foreground feature dotted with the difference between foreground and background means.','']
 write('MATCHED_HEAD_D.md','\n'.join(s))
 return len(scores)==6 and len(metrics)==24
if __name__=='__main__':
 while not report():
    if '--once' in sys.argv:sys.exit()
    time.sleep(60)
 (D/'ALL_DONE.READY').touch(exist_ok=False)
