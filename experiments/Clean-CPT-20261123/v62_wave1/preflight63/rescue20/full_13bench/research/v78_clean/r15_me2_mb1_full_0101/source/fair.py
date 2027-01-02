from review import *
import numpy as np
from datetime import date
C=PF.parents[3];U=C/'frontier_baselines_20261202/assets'
V=B.parent/'v77_official_me2_cem'
f=X/'fairness'
man=read(V/'DATA_MANIFEST.json')
hist=read(C/'clean_cpt_20261123/clean_cpt_manifest.json')
cem=read(C/'cem_mitolab_three_20261118/manifest.json')
src=tab(X/'audit/release.csv')
tem=tab(X/'tem/manifest_100.csv')
meta={w['Sample UID']:w for w in tab(C.parent/'MitoNet/dataset/EMPIAR-10982/data/tem_benchmark_metadata.csv')}
assert len(meta)==100 and set(meta)=={x['image_id'] for x in tem}
ids={x['name'].split('_')[0] for x in hist['cem']['groups']}
raws={x['volume_id'] for x in hist['mitoverse']['volumes']}
gs=sorted(set(cem['groups'])-set(cem['validation']))
items=[(g,t[0]) for g in gs for t in cem['groups'][g]]
selected=[items[j] for j in np.random.default_rng(20261017).permutation(len(items))[:5000]]
assert len(items)==20447 and man['version']==24576012
r=read(C/'mb1_official_benchmark_20261015/MB1_benchmark_manifest.json')
mb=[x for x in r['entries'] if x['dataset']!='TEM-100']
assert len(mb)==6
am=['IB','ZIB','H','PIB']+native
datasets=[(x['case_id'],'ME2','v24576012',x['dataset']) for x in src]+[(x['id'],'MB-1-3D6','EMPIAR-10982',x['id']) for x in mb]+[(x['image_id'],'TEM-100','EMPIAR-10982','TEM') for x in tem]
assert len(datasets)==117
assert not set(x[0] for x in datasets)&(set(man['fold']['train'])|set(man['fold']['val']))
names={'Beta':'pancreatic beta cells','Jurkat':'T cells','Macro':'macrophages','Mossy':'cerebellar mossy terminals','Podo':'kidney podocytes','Pyra':'cortical pyramidal dendrites','Sperm':'sperm','Stem':'brainstem','c_elegans':'worm','fly_brain':'fly brain','glycolytic_muscle':'glycolytic muscle','hela_cell':'HeLa','lucchi_pp':'hippocampus','salivary_gland':'salivary gland'}
ev=[('ME2','https://www.nature.com/articles/s41597-026-07731-0','subset provenance; Pyra derives from Wei'),('release','https://github.com/pliu-ai/MitoEM2.0','local metadata.zip case manifest & hashes override generic totals'),('MitoNet','https://doi.org/10.1016/j.cels.2022.12.006','Table 1, STAR methods, public benchmark holdout'),('MB1','https://www.ebi.ac.uk/empiar/EMPIAR-10982/','6 volumes plus TEM'),('MitoNet-v1','https://zenodo.org/records/6327742','release reference; actual file hash local'),('CEM1.5M','https://www.ebi.ac.uk/empiar/EMPIAR-11035/','identifier cross-reference'),('CEM-MitoLab','https://www.ebi.ac.uk/empiar/EMPIAR-11037/','identifier cross-reference'),('micro','https://computational-cell-analytics.github.io/micro-sam/micro_sam/v2/datasets/generalist_loader.html','local 1.7.5 lines 2958,2997,3011,3653; loader scope only'),('APG','https://computational-cell-analytics.github.io/micro-sam/micro_sam/v2/automatic_prompt_generation.html','local 1.7.5 automatic_prompt_generation'),('AIS','https://computational-cell-analytics.github.io/micro-sam/micro_sam/v2/automatic_segmentation.html','local 1.7.5 automatic_segmentation')]
today=str(date.today())
write(f/'sources.csv',[dict(source=k,url=url,evidence=t,checked=today) for k,url,t in ev])
sources=[V/'DATA_MANIFEST.json',V/'ftmasked.py',V/'ft_best.pt',Y/'source/cem10.py',Y/'source/loader10.py',Y/'source/loss10.py',T/'v77_official_me2_cem/baseline.py',C/'clean_cpt_20261123/clean_cpt_manifest.json',C/'cem_mitolab_three_20261118/manifest.json',C/'mv4_official_mitonet_20261014/assets/MitoNet_v1.pth',C/'mitonet_v1_orthoplane_20261120/run.py',C/'mb1_official_benchmark_20261015/MB1_protocol.json']+[U/'micro-sam-v2/micro_sam/v2'/p for p in ['datasets/generalist_loader.py','automatic_segmentation.py','automatic_prompt_generation.py']]+[U/'micro_cache/models'/k for k in ['hvit_s_em_mito','hvit_s_em_mito_decoder']]
write(f/'versions.csv',[dict(path=p.name,hash=sha(p),size=p.stat().st_size) for p in sources])
rows=[]
for k,d,v,name in datasets:
 im=k in meta;w=meta.get(k,{})
 for m in am:
  self=m in am[:4];mic=m in native[2:];ft=m==native[1]
  supp=('ME2 training split, 27 cases + CEM supervision; exact test IDs absent' if self else 'CEM-MitoLab, benchmark holdout reported' if not mic else 'UNKNOWN; compatible loader only')
  ssl=('Clean-C0; 119 volumes and 597 CEM collections. Registered intersections empty' if self and m!='PIB' else 'natural-image upstream UNKNOWN' if self else 'UNKNOWN' if mic else 'CEM1.5M; MB1 holdout reported')
  risk='UNKNOWN'
  if d=='ME2' and (self or ft):risk='same release, distinct split IDs'
  if not self and not mic and d!='ME2':risk='published holdout; local parent isolation UNKNOWN'
  if mic and k=='lucchi_pp':risk='possible same volume; loader L2997'
  if name=='Pyra':risk+='; Wei MitoEM-H parent association; coordinate overlap UNKNOWN'
  x=dict(method=m,dataset=d,release=v,case=k,sample=k,parent=w.get('Datset info') or name,acquisition=w.get('Sample UID','UNKNOWN'),organism=w.get('Organism') or {'c_elegans':'C. elegans','fly_brain':'Drosophila','hela_cell':'human','Jurkat':'human','Pyra':'human'}.get(name,'UNKNOWN'),tissue=w.get('Biological entity') or names.get(name,'UNKNOWN'),ssl=ssl,supervised=supp,ft='ME2 train; internal val checkpoint selection' if ft else ('UNKNOWN' if mic else 'no new FT'),development='internal R12 explored, R7 frozen' if self else 'prior checkpoint choice only; no R15 search',past='TEM project results existed; selection UNKNOWN' if im else 'previously viewed by project; exact method history varies',evaluator='exposed reevaluation',spatial=risk,source='ME2;release' if d=='ME2' else 'MB1;MitoNet',evidence='loader scope only' if mic else 'manifest ID and study-level; no exhaustive coordinate alignment',reference=('generalist_loader.py:2958-3015;3653-3695' if mic else 'cem10.py:6-12; loader10.py:9-41; loss10.py:24+' if self else 'baseline.py:15-29; ftmasked.py:67-100' if ft else 'MitoNet Table 1 and STAR Methods'),CPT_ID_match=k in ids or k in raws,lab_group_uid_match=any(k in g for g in gs),supervision_uid_match=any(k in g or k in t for g,t in selected) if im else 'NA',history_B100k='different upstream; excluded from current inference',conclusion='no strict unseen-data claim',date=today,auto=True,prompt='no human prompt',input='replicated_center' if self and im else 'native_2d' if im else '3D',post='locked R0/R7' if self else 'native',url=ev[7 if mic else 0 if self else 2][1])
  rows.append(x)
write(f/'exposure_matrix.csv',rows)
units=[x for x in rows if x['dataset']!='TEM-100']+[dict(method=m,dataset='TEM-100',case='TEM100',conclusion='100 aligned images, shared acquisitions unresolved') for m in am]
assert len(rows)==936 and len(units)==144
write(f/'units.csv',units)
print(len(rows),len(units),[sum(x[a] for x in rows if x['method']=='IB' and x['dataset']=='TEM-100') for a in ('CPT_ID_match','lab_group_uid_match','supervision_uid_match')])
