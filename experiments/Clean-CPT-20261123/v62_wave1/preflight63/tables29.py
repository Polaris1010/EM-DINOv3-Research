from pathlib import Path
import csv,statistics as st,json,os,sys,time,hashlib,math
r=Path('rescue20');a=r/'full10k_three_tracks'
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
 save(a/(path+'.csv'),rr)
 parts=['# '+title,info,note]
 for typ,scope in dict.fromkeys((x['mode'],x['scope']) for x in rr):
    q=[x for x in rr if x['mode']==typ and x['scope']==scope]
    parts.extend(['## '+typ+' '+scope,table(q,k3 if typ=='3D' else ['hole_ratio','square_holes'] if scope=='hq' else ck)])
 write(a/(path+'.md'),'\n\n'.join(parts)+'\n')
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

import fcntl
legacy=['N0','N2','FG1_C00_30k','FG1_C01-aug_30k','FG1_CleanC0_100k_2k','FG1_CleanC0_100k_10k_at2k','FG1_BF26_6k','FG1_BF26_10k','FG1_sqrtN_30k']
new=['N0cos29_10k','N2cos29_10k','FG1_P0cos29_10k','FG1_Affcos29_10k','Distcos29_10k']
cal=r/'mve_three_tracks'
def update():
 with (a/'export.lock').open('a') as f:
    fcntl.flock(f,fcntl.LOCK_EX)
    lock=read(cal/'lock.json')
    prec=rows(cal/'internal_d4.csv')
    ref=[x for x in prec if (float(x['fg']),float(x['seed']),int(x['nm3'])) in [(.6,.95,0),(.6,.95,lock['nm3']),(lock['fg'],lock['seed'],lock['nm3'])]]
    save(a/'internal_selected.csv',ref)
    hist=r/'FULL_3D_VS_2D_COMPARISON.csv'
    combined=[x for x in rows(hist) if x['mode']=='2D' and x['scope'] in ('MB1_6','ME2_11','ME2_10','ME2_8','Pyra')]
    detail=[]
    for m in legacy+new:
        d={};p={}
        for k in sorted(mb|set(me)|{py}):
            path=a/'volumes'/(m+'_'+k)/'done.json'
            if not path.is_file():continue
            v=read(path);d[k]=dict(n=v['n'],**mk3(v));p[k]=v
            for typ,z,ks in [('3D',d[k],k3),('2D',p[k],ck)]:
                detail.append(dict(model=m,mode=typ,volume=k,n=v['n'],spacing=v['spacing'],source=v['provenance'],**{j:z[j] for j in ks}))
        combined+=pools(m+' locked','3D',d)+pools(m+' locked','2D',p)
    official=rows(Path('../../r2_survival_20261203/final_3d_breakthrough/final_3d_breakthrough_metrics.csv'))
    scopes=dict(MB1_6_VOLUMES='MB1_6',ME2_10_VOLUMES='ME2_10',ME2_11_VOLUMES='ME2_11',ME2_8_SUBSETS='ME2_8')
    for x in official:
        if x['model'] not in ['mitonet','ais','apg'] or x['scope'] not in scopes:continue
        m=dict(mitonet='MitoNet-v1 3D',ais='μSAM2 AIS 3D',apg='μSAM2 APG 3D')[x['model']]
        s=scopes[x['scope']]
        combined.append(dict(model=m,mode='3D',scope=s,Dice3D=x['Dice3D'],PQ3D=x['PQ3D'],AP50=x['AP50_3D'],AP75=x['AP75_3D'],MAE=x['MAE3D']))
        combined.append(dict(model=m,mode='2D',scope=s,**{j:x.get(j) for j in ck}))
    save(a/'per_volume.csv',detail)
    report('FULL_3D_VS_2D_COMPARISON','Cosine 10k and frozen D4 external comparison',combined,f"Internal validation lock {lock}. Old sliced rows retained. Official baselines use published local native results only. No imputation of missing APG Pyra. {len(detail)//2} scored model-volume pairs. Historical FG1 uses a different LR schedule. MWS uses a foreground gate of 0.5 and only shares the size rule.")
    for name,title in [(new[3],'TRACK2_MWS_AFF'),(new[4],'TRACK3_INST_DISTILL'),('all','CONTROLS_10K')]:
        rr=[]
        for m in ([name] if name!='all' else new[:3])+['FG1_CleanC0_100k_2k','N0','N2']:
            for k in vs:
                for step in ([2000,6000,10000] if m in new else [2000]):
                    path=a/'internal'/f'{m}_{step}_{k}'
                    if m in ['N0','N2']:qq=[x for x in prec if x['model']==m and x['volume']==k]
                    elif (path/'COMPLETE').exists():qq=rows(path/'metrics.csv')
                    else:continue
                    cost=read(path/'cost.json') if (path/'cost.json').exists() else {}
                    for x in qq:
                        z=dict(x,step=step,**cost)
                        z.update(nm3=int(x.get('nm3',x.get('filter_nm3',0))),MAE=abs(int(x['FP'])-int(x['FN'])))
                        z['IoU3D']=float(x['Dice3D'])/(2-float(x['Dice3D']))
                        z['locked']=z['nm3']==lock['nm3'] and (m==new[3] or (float(x['fg']),float(x['seed']))==(lock['fg'],lock['seed']))
                        rr.append(z)
        save(a/(title+'.csv'),rr)
        tab=[dict(x,model=x['model']+' '+str(x['step'])+' '+x['volume']) for x in rr if x['locked']]
        body=['# '+title,info,'Frozen rule '+str(lock)+'\n\nInternal training checks at 2k, 6k, 10k. Full size sweep in CSV. Timing includes inference and restoration before D4. FG1 standalone remeasured. MWS timing excludes native resampling and graph partitioning.',table(tab,k3+['seconds','peak_GiB'])]
        for s in ('MB1_6','ME2_10','ME2_11','ME2_8','Pyra'):
            body.extend(['## '+s,table([z for z in combined if z['mode']=='3D' and z['scope']==s],k3)])
        write(a/(title+'.md'),'\n\n'.join(body))
    if len(detail)==2*17*(len(legacy)+len(new)):(a/'EXTERNAL_DONE').touch()
if __name__=='__main__':update()
