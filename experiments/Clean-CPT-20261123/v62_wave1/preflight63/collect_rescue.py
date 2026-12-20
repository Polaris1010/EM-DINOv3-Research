from pathlib import Path
import json,csv,statistics as st,sys
r=Path('rescue20')
def read(p):return json.loads(p.read_text())
def put(name,rows):
    f=r/name
    if not f.exists():
        with f.open('x') as out:
            w=csv.DictWriter(out,fieldnames=list(rows[0]))
            w.writeheader();w.writerows(rows)
def t1():
    data=[]
    for arm in ['C00','C01-aug']:
        d=r/(arm+'_30000')
        assert (d/'DONE').exists()
        t=list(csv.DictReader((d/'scores.csv').open()))
        assert len(t)==5
        for k,ix in [('normal',[0,1,2,4]),('Muller',[3]),('internal',[2,3]),('five',range(5))]:
            data.append(dict(model=arm,scope=k,**{m:st.mean(float(t[i][m]) for i in ix) for m in ['baseline','dice','delta']}))
    put('T1c_summary.csv',data)
def cpt():
    ls=[]
    for mode,n in [('smoke',200),('formal',10000)]:
        p=r/'C10-v2'/mode
        if not (p/'result_rank2.json').exists():continue
        for i in range(3):
            fname=f'steps_rank{i}.jsonl'
            records=list(map(json.loads,(p/fname).open()))
            assert len(records)==n
            for a,b in zip(records,map(json.loads,(Path('w2_b/C00/formal')/fname).open())):
                assert all(a[k]==b[k] for k in ('step','sample_chain','aug_sha','views_sha','lr'))
                if a['step'] in [1,50,100,200,500] or a['step']%1000==0:
                    ls.append(dict(mode=mode,**{k:a[k] for k in ['step','rank','alpha_grad','tanh_alpha','ema_alpha','erank','loss_fp32','wall_seconds','gpu_peak_used_bytes']}))
    if ls:put('gate_'+mode+str(ls[-1]['step'])+'.csv',ls)
def joint():
    data=[]
    paths=[]
    for a in ['C00','C10']:
        tag=a+'_30000'
        d=r/'joint'/tag
        root=d/'runs'/tag/'cellpose'
        paths.append((read(root/'trained.json')['head_init_sha256'],(root/'formal_draws.csv').read_bytes()))
        th=read(root/'locked.json')['params']
        rows=list(csv.DictReader((d/'eval/volumes.csv').open()))
        assert len(rows)==5
        for x in rows:
            data.append(dict(model=a,scope='lock' if x['volume']=='jiang25_vol2' else 'train',threshold=th[0],volume=x['volume'],dice=x['Dice']))
    assert paths[0]==paths[1]
    put('Joint13_scores.csv',data)
def bc():
    data=[]
    for name in ['N0','N1','N2','N3','FG1_C00_30k','FG1_C01-aug_30k']:
        for k in ['jiang25_vol2','muller21_high_c1']:
            d=r/(name+'_'+k) if name.startswith('N') else r/name/k
            for tag,file in [('D0','scores.json'),('D4','D4.json')]:
                x=read(d/file)
                data.append(dict(model=name,volume=k,decoder=tag,Dice3D=x['Dice3D'],PQ3D=x['PQ3D']))
    put('FG1_comparison.csv',data)
for name in sys.argv[1:]:globals()[name]()
