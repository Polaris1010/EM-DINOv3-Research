from pathlib import Path
import csv,json,statistics as st,math
base=Path(__file__).resolve().parent
def rows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig',newline='')))
def load(p):return json.loads(p.read_text(encoding='utf8'))
def check(data):
    for key,n,count in [('mb1',2595,7),('me2',5102,10)]:
        group=[v for v in data if v['split']==key and v['group']!='ALL']
        assert len(group)==len({x['group'] for x in group})==count and sum(int(x['n']) for x in group)==n
        if key=='mb1':assert any(v['group']=='TEM-100' and v['n']=='100' for v in group)
        total,=[v for v in data if v['split']==key and v['group']=='ALL']
        for k in ['dice','PQ','AP50','AP75','MAE']:
            assert math.isclose(st.mean(float(x[k]) for x in group),float(total[k]),abs_tol=1e-7),(key,k)
def audit():
    old=rows(base.parents[2]/'frontier_baselines_20261202/frontier_summary.csv')
    table=[]
    def collect(name,data,mode):
        check(data)
        for x in data:
            if x['group']=='ALL' and x['split'] in ('mb1','me2'):
                table.append(dict(method=name,source=mode,**{k:x[k] for k in ['split','n','dice','iou','PQ','SQ','RQ','AP50','AP75','MAE']}))
    for name in ('mitonet2d','mitonet3d','microsam2-ais','microsam2-apg'):
        collect(name,[v for v in old if v['model']==name],'frontier_20261202')
    summary=rows(base/'FULL_BENCHMARK_SUMMARY.csv')
    assert len(summary)==7
    for row in summary:
        name=row['HeadD']
        folder=base/'bench'/name
        lock=load(folder/'lock_receipt.json')
        rec=lock['receipt']
        joint=name.endswith('joint')
        assert len(set(map(tuple,rec['cem_examples' if joint else 'examples'])))==175
        if joint:assert rec['me2_planes']==100 and rec['me2_validation']=='jiang25_vol2' and rec['domain_weights']==[.5,.5]
        tag=name.rsplit('_',1)[0]
        head=(base/'joint' if joint else base/'matched' if tag.startswith('C10-v2') else base.parent/'w3_day/matched')/tag/'runs'/tag/'cellpose'
        t=load(head/'trained.json')
        assert t['step']==40000 and t['seed']==20261014 and t['batch']==4 and t['frozen_encoder_verified'] and t['weights_sha256']==lock['head']
        assert lock['head']==(rec if joint else rec['lineage'])['weights_sha256']
        data=rows(folder/'results'/name/'summary.csv')
        collect(name,data,'rescue20')
        for v in data:
            if v['group']!='ALL':continue
            key=v['split']
            assert int(v['n'])==dict(mb1=2595,me2=5102,cem_validation=1424,hq=20)[key]
            for m in (['hole_ratio','square_holes'] if key=='hq' else ['dice','PQ']):
                assert math.isclose(float(v[m]),float(row[key+'_'+m]),abs_tol=1e-8)
    assert len(table)==22
    diag=[x for x in rows(base/'PQ3D_DIAG.csv') if x['volume']!='mean']
    assert len(diag)==10
    for x in diag:
        assert math.isclose(float(x['PQ3D']),float(x['SQ'])*float(x['RQ']),abs_tol=1e-7)
        assert math.isclose(float(x['RQ']),2*float(x['TP'])/(2*float(x['TP'])+float(x['FP'])+float(x['FN'])),abs_tol=1e-7)
    assert len({load(base/f'FG1_{arm}_30k/DONE.json')['sequence'] for arm in ('C00','C01-aug')})==1
    return table
if __name__=='__main__':
    result=audit()
    path=base/'HISTORICAL_COMPARISON.csv'
    if path.exists():assert rows(path)==result
    else:
        with path.open('x',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(result[0]),lineterminator='\n')
            w.writeheader();w.writerows(result)
    print('PASS: 22 macro rows, 7 benchmark jobs and locks, 10 D4 replays')
