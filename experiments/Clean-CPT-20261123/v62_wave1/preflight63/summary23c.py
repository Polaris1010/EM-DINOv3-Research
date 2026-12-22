from pathlib import Path
import csv,statistics as st,json,os,sys,time,hashlib,math
r=Path('rescue20');a=r/'extra23'
F=Path('../../../../frontier_baselines_20261202').resolve()
py='me2-pyra_test01'
ck='dice iou PQ SQ RQ AP50 AP75 F1_50 F1_75 MAE'.split()
k3='Dice3D IoU3D PQ3D SQ RQ AP50 AP75 F1_50 F1_75 MAE TP FP FN Merge Split FP_lt1000'.split()
vs=['jiang25_vol2','muller21_high_c1']
D=['N0','N1','N2','N3','FG1_C00_30k','FG1_C01-aug_30k','FG1_CleanC0_100k_2k','FG1_CleanC0_100k_10k_at2k','FG1_CleanC0_100k_10k','FG1_sqrtN_30k']
def read(f):return json.loads(f.read_text())
def rows(f):return list(csv.DictReader(f.open(encoding='utf-8-sig')))
def save(p,rr):
 if not rr:return
 t=a/(p.name+'.tmp')
 with t.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in rr for k in x)))
    w.writeheader();w.writerows(rr)
 t.replace(p)
def write(p,txt):
 t=a/(p.name+'.tmp');t.write_text(txt);t.replace(p)
def avg(rr,ks):
 return {k:st.mean(float(x[k]) for x in rr) if all(x.get(k) not in (None,'') for x in rr) else None for k in ks}
def fmt(v):return ('%.5f'%float(v)) if v not in ('',None) else 'NA'
def table(rr,ks):
 return '\n'.join(['|model|'+'|'.join(ks)+'|','|---|'+'---|'*len(ks)]+['|'+x['model']+'|'+'|'.join(fmt(x.get(k)) for k in ks)+'|' for x in rr])
info="""Non-blind retrospective evaluation. Single decoder seed per current configuration. Joint includes ME2 train supervision. μSAM2 training overlaps ME2 and Lucchi. External GT used for scoring only. CEM locks use 175 validation views, Joint adds 100 Jiang25 validation slices. MB1 7 includes TEM-100, MB1 6 excludes TEM-100. Han24 and Pyra scored on valid pixels only. Pyra XYZ 8×8×30 nm. Dice and IoU are semantic, AP is instance accuracy at the stated threshold. 2D scores average planes then volumes. ME2 8 averages volumes within each subset first. No incomplete scope enters the table. NA denotes unavailable metrics. Historical Wave and MitoNet Pyra SQ/RQ reconstructed per slice from PQ and F1@50 where possible. 3D small FP counts unmatched instances under 1000 voxels. Merge/Split counts multi-ID overlaps. Historical MB1 Z spacing provisional. FG1 2k standalone and 10k_at2k use distinct schedules."""
def report(path,title,rr,note=''):
 save(r/(path+'.csv'),rr)
 parts=['# '+title,info,note]
 for typ,scope in dict.fromkeys((x['mode'],x['scope']) for x in rr):
    q=[x for x in rr if x['mode']==typ and x['scope']==scope]
    parts.extend(['## '+typ+' '+scope,table(q,k3 if typ=='3D' else ['hole_ratio','square_holes'] if scope=='hq' else ck)])
 write(r/(path+'.md'),'\n\n'.join(parts)+'\n')
me={x['id']:x['me2'] for x in read(F.parents[1]/'MitoVerse_data/splits/mitoem2.0.json')['volumes'] if x['split']=='test'}
assert len(me)==10 and len(set(me.values()))==7
mb=set('c_elegans fly_brain glycolytic_muscle hela_cell lucchi_pp salivary_gland'.split())
def pools(model,typ,d):
 k=k3 if typ=='3D' else ck
 result=[]
 for scope,keys,n in [('MB1_7',mb|{'TEM-100'},2595),('MB1_6',mb,2495),('ME2_10',set(me),5102),('Pyra',{py},500),('ME2_11',set(me)|{py},5602)]:
    if not keys<=d.keys():continue
    q=[d[i] for i in sorted(keys)]
    assert sum(int(x['n']) for x in q)==n,(model,scope)
    result.append(dict(model=model,mode=typ,scope=scope,n=n,**avg(q,k)))
    if scope=='ME2_11':
        z=[avg([d[i] for i in me if me[i]==s],k) for s in sorted(set(me.values()))]+[d[py]]
        result.append(dict(model=model,mode=typ,scope='ME2_8',n=n,**avg(z,k)))
 return result
def mk3(x):
 y=dict(x)
 for k in ['SQ','RQ','AP50','AP75','F1_50','F1_75']:
    if k+'_3D' in x:y[k]=x[k+'_3D']
 y.update(IoU3D=x['Dice3D']/(2-x['Dice3D']),MAE=abs(x['FP']-x['FN']))
 return {k:y[k] for k in k3}
def internal():
 out=[]
 for m in D:
    q=[]
    for v in vs:
        p=r/'post21'/(m+'_'+v)/'D4_full.json'
        if m in D[:6]:
            path=(r/(m+'_'+v) if m.startswith('N') else r/m/v)/'D4.json'
            x=read(r/'pq_replay'/(m+'_'+v+'.json'));z=read(path)
            for t in ['50','75']:
                ap=z['AP'+t+'_3D'];x['AP'+t]=ap;x['F1_'+t]=2*ap/(1+ap)
            assert abs(z['PQ3D']-x['PQ3D'])<1e-7
        elif p.is_file():x=read(p)
        else:continue
        q.append(dict(model=m,mode='3D',scope=v,**mk3(x)))
    out.extend(q)
    if len(q)==2:out.append(dict(model=m,mode='3D',scope='D4',**avg(q,k3)))
 return out
def legacy():
 ref=rows(F/'frontier_metrics_20261202T134412Z.csv')
 other=rows(F/'frontier_summary.csv')
 pyra=F/'pyra_backfill_20261202'
 historical={x['model']:x for x in rows(pyra/'pyra_by_model.csv')}
 joint=F/'joint_cem_me2_20261202'
 checks=rows(pyra/'me2_11_volume_8_subset.csv')+rows(joint/'joint_me2_with_pyra.csv')
 out={}
 for m,x in historical.items():
    t=[i for i in ref if i['model']==m]
    if not t or not any(i['group'] in mb for i in t):t=[i for i in other if i['model']==m]
    d={i['group']:i for i in t if i['split'] in ('mb1','me2') and i['group']!='ALL'}
    if not x.get('SQ') and (m.startswith('wave-') or m=='mitonet3d'):
        name='0_MitoNet_Native'
        if m!='mitonet3d':
            _,bb,h=m.split('-');name='20261014_'+{'p0':'P0','cleanc0':'Clean-C0_100k','cleanc1':'Clean-C1_100k'}[bb]+'_'+h
        f=F.parent/'clean_cpt_20261123/pyra_full_benchmark_20261130/single_host_recovery/runs'/name/'mitoem2_planes.jsonl'
        if f.exists():
            try:zz=list(map(json.loads,f.open()))
            except (ValueError,UnicodeError):
                print('Corrupt plane records excluded',m);zz=[]
            if len(zz)==500 and len(set(j['z'] for j in zz))==500 and all('F1_50' in j for j in zz) and abs(st.mean(j['PQ'] for j in zz)-float(x['PQ']))<1e-6:
                x.update(RQ=st.mean(j['F1_50'] for j in zz),SQ=st.mean(j['PQ']/j['F1_50'] if j['F1_50'] else 0 for j in zz))
    d[py]=x;out[m]=d
 for f in joint.glob('results/*/pyra_by_volume.csv'):
    out[f.parent.name]={i['group']:i for i in rows(f.parent/'summary.csv')+rows(f) if i['split'] in ('me2','mb1')}
 return out,checks
def main():
 data,checks=legacy();audit=[]
 for f in sorted(r.glob('bench/*/results/*/summary.csv')):
    m=f.parent.name
    if not (r/'bench'/m/'complete.json').exists():continue
    data[m]={i['group']:i for i in rows(f) if i['split'] in ('mb1','me2')}
    p=a/'pyra2'/m/'summary.csv'
    if p.exists():data[m][py]=rows(p)[0]
 two=[x for m,d in data.items() for x in pools(m,'2D',d)]
 for c in checks:
    scope={'11-volume macro':'ME2_11','8-subset macro':'ME2_8'}.get(c['aggregation'])
    for x in two:
        if x['scope']==scope and x['model']==c['model']:
            audit.append(dict(model=x['model'],scope=scope,max_abs_diff=max(abs(float(c[k])-x[k]) for k in ('PQ','dice','AP75','MAE'))))
 save(a/'legacy_check.csv',audit)
 inn=internal()
 report('FULL_METRICS_WITH_AP','All matched metrics',two+inn)
 combined=[{**x,'mode':'2D'} for x in two if x['scope']!='MB1_7']
 detail=[]
 for m in [D[i] for i in (0,2,4,5,6,7,8,9)]:
    d={};p={}
    for k in mb|set(me)|{py}:
        path=a/'volumes'/(m+'_'+k)/'done.json'
        if not path.exists():continue
        v=read(path);d[k]=dict(n=v['n'],**mk3(v));p[k]=v
        for typ,z,ks in [('3D',d[k],k3),('2D',p[k],ck)]:
            detail.append(dict(model=m,mode=typ,volume=k,n=v['n'],spacing=v['spacing'],source=v['provenance'],**{j:z[j] for j in ks}))
    combined+=pools(m,'3D',d)+pools(m,'2D',p)
 save(r/'FULL_3D_VS_2D_COMPARISON_by_volume.csv',detail)
 report('FULL_3D_VS_2D_COMPARISON','D4 versus Head D',combined,f'{len(detail)//2} volume results with full 2D and 3D diagnostics, including auxiliary controls. D4 uses fixed thresholds .60/.95/.50, seed minimum 20 and object minimum 64.')
 cur='C00-sqrtN_30000_cem'
 extra=[]
 for model in [cur,'C00_30000_cem']:
    for scope in ['cem_validation','hq']:

        f=r/'bench'/model/'results'/model/'summary.csv'
        if f.exists():
            for t in rows(f):
                if t['split']==scope and t['group']=='ALL':extra.append(dict(model=model,scope=scope,mode='2D',**{k:t.get(k) for k in ck+['n','hole_ratio','square_holes']}))
 selected=[x for x in extra+two+inn+combined if x['model'] in (cur,'C00_30000_cem',D[4],D[-1])]
 selected=list({(x['model'],x['mode'],x['scope']):x for x in selected}.values())
 n=sum(1 for x in (r/'C00-sqrtN/formal/steps_rank0.jsonl').open())
 note=f'√N, no additional cap. Recorded steps {n}/30000. No 100k launch.'
 dec=r/'sqrt_decision.md'
 if dec.exists():note+='\n'+dec.read_text()
 else:note+=' Pending matched validation. No decision from external results.'
 report('C00_SQRTN_30K_SUMMARY','Sampling comparison',selected,note)
 print(time.ctime(),n,len(two),len(inn),len(detail)//2,flush=True)
