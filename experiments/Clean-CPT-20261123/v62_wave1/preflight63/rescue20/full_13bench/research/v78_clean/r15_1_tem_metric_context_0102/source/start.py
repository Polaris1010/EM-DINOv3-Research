from core import *
log('S0','start','Published view and image keys match explicit sets','duplicate keys can hide incomplete methods',[R/'SHA256SUMS','audit/modules.json'])
lines=(R/'SHA256SUMS').read_text().splitlines()
rows=[]
for l in lines:
 h,k=l.split('  ',1)
 if k.startswith(('resources/','logs/')):continue
 f=R/k
 assert f.resolve().is_relative_to(R) and f.stat().st_size<100e6 and sha(f)==h,k
 rows.append(dict(name=k,sha=h,bytes=f.stat().st_size))
assert (R/'SHA256SUMS').read_text().splitlines()==lines
write('audit/published.csv',rows)
def keys(rows):return {(r['model'],r['case'],r['view']) for r in rows}
t=tab(R/'tem/manifest_100.csv');a=tab(R/'tem/per_image.csv');b=tab(R/'metrics/per_case.csv')
ours=[m+'-'+str(i) for m in ['H','PIB','IB','ZIB'] for i in [15,16,17]]
native=['MitoNet-ZS','MitoNet-FT','uSAM2-AIS','uSAM2-APG']
def exp(cases,vs):return {(m,k,v) for k in cases for m in ours+native for v in (vs if m in ours else ['native'])}
E=exp([r['image_id'] for r in t],['R0-2D-V0','R7-2D-V0'])|exp({r['case'] for r in b},['R0-V0','R7-V0','R7-V15'])
O=keys(a+b)
print(len(t),len(a),len(b),len(E),len(O),list(E-O)[:3],list(O-E)[:3])
assert len(E)==3480 and len(a+b)==len(O)==3479 and E-O=={('uSAM2-APG','me2-pyra_test01','native')} and not O-E
reg=tab(R/'registry.csv');assert keys(reg)==E and len(reg)==3480
write('registry.csv',[dict(r,verified=(r['model'],r['case'],r['view']) in O) for r in reg])
save('audit/plan.yaml',dict(signature='R15.1-20270102-REAL_REPEAT-v1',snapshot=sha(R/'SHA256SUMS'),timestamp=time.time(),models=ours+native,inputs=len({k[:2] for k in O}),views=len(O),missing=list(E-O),allow='internal paired window inference only after freeze, R15 immutable, no APG or .94 access',source='audit/published.csv',reuse='stored predictions first then intersections or individual receipts, unmatched assets NA',weight_sha=read(R/'audit/weights.json'),match='R15 source/scoring.py and temscore.py, precise policy in f3/metric_contract.csv',primary='R7 PQ2D 8 sources, no substitution'))
log('S0','end','3479 distinct verified rows, only native APG Pyra missing. TEM 2800.','Historical native masks may be absent',['audit/plan.yaml','audit/published.csv','registry.csv'],'PASS',next='audit inputs before F5')
for s in ['F1','F2']:log(s,'start','Test exact layer replication and equivalence at center, repeat and scaling','Identical depth need not imply identical image scale',['audit/plan.yaml',Y/'source/cem10.py',R/'source/temrun.py'])

