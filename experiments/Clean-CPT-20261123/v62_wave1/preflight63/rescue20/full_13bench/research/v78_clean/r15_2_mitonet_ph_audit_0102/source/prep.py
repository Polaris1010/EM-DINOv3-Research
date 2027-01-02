from core import *
import re,os
assert read('audit/ph_gate.json')['passed']
assert len(tab('s0_metadata.csv'))==109
assert all(r['spacing_nm']=='MISSING' for r in tab('s0_metadata.csv') if r['track']=='TEM')
w=MM/'assets/MitoNet_v1.pth'
assert hashlib.md5(w.read_bytes()).hexdigest()=='b56fce28d877a3c35b7ca970cec73bc9'
files=[Z/'run.py',MM/'assets/inference_upstream.py',MM/'assets/utils_upstream.py',MB/'code/infer.py',B.parents[1]/'benchmark/v77_official_me2_cem/baseline.py',B.parents[1]/'benchmark/v77_official_me2_cem/queue77.py',Path(os.environ['E'])/'consensus.py',Path(os.environ['E'])/'inference/engines.py']
(X/'audit/original').mkdir(exist_ok=True)
for f in files: (X/'audit/original'/f.name).write_bytes(f.read_bytes())
conf=dict(start='2027-01-02 09:20:42 UTC',stop_new='12:50:42 UTC',end='13:20:42 UTC',md5=hashlib.md5(w.read_bytes()).hexdigest(),weight_sha=sha(w),scripts={str(f):sha(f) for f in files},T0=read(MB/'MB1_protocol.json')['mitonet_engine_parameters'],T123=dict(scale=[1,2,4],confidence=.3,nms=7,center=.1,render_steps_native=2,upsample_factor=2,restore='Engine2d uses 2+log2(scale) render steps'),T4='NO_PIXEL_SIZE_METADATA',local3d=dict(axes='xy xz yz',min_size=500,min_extent=4,confidence=.5,median='max(1,min(5,2*int(20/dz)+1))',center=.1,nms=3,scale=1,IoU=.25,IoA=.25,render_steps=2,vote=2,cluster=.75,allow_one_view=False,consensus_size=200,consensus_extent=4,overlap_merge=100,object_graph='IoU>0'),paper3d=dict(axes='xy xz yz',confidence=.3,center=.1,nms=7,render_steps=2,scale=1,IoU=.25,IoA=.25,edge=.01,cluster=.75,min_extent=8,min_detections=2,overlap_merge=100,consensus='same min_size and extent as per-axis',median_size_vote={'C1':[3,500,2],'C2':[3,500,1],'hela_cell':[5,800,2],'fly_brain':[3,500,2],'lucchi_pp':[7,5000,2],'glycolytic_muscle':[5,3000,2],'salivary_gland':[7,1000,1]}),paper='https://pmc.ncbi.nlm.nih.gov/articles/PMC9883049/',scales='https://empanada.readthedocs.io/en/latest/tutorials/2d_tutorial.html',interpretation='PaperSpec as requested. Exact historical implementation unavailable. Skip automatic single-vote cluster zeroing in paper arm only.')
save('s0_mitonet_param_diff.json',conf)
print('weight',conf['weight_sha'])
def old(k):return (A/'source'/k).read_text()
def new(k,s): (X/'source'/k).write_text(s)
def ph(s):return s.replace("read(R/'audit/weights.json')","read(X/'audit/ph_gate.json')['weights']")
new('fwd.py',ph(old('fwd.py')).replace("m.startswith('PIB')","m.startswith('PH-')"))
s=ph(old('pair.py'));s=s.replace(' claim(i)','').replace('def:', 'def claim(i):').replace("for arm in ['H','PIB','IB']:","for arm in ['PH']:").replace("if __name__=='__main__':run(int(sys.argv[1]))","""if __name__=='__main__':
 claim(1)
 for n in range(3):run(n)
 print('PH_INFER_COMPLETE',flush=True)""").replace('     subj=',"     assert time.time()<datetime.datetime(2027,1,2,12,50,tzinfo=datetime.timezone.utc).timestamp(),'timebox'\n     subj=")
s=s.replace(" assert i in [0,1,2]"," assert i in [0,1,2] and read(X/'audit/ph_gate.json')['passed']")
new('ph.py',s)
s=ph(old('plane_score.py')).replace('while True:', 'for _pass in range(1):').replace('if n==99:break','assert n==33').replace(' time.sleep(65)','')
new('ph_score.py',s)
for l in (A/'f5/SHA256SUMS').read_text().splitlines():
 h,n=l.split('  ');assert sha(A/'f5'/n)==h
P=X/'f5'
(P/'planes.csv').write_bytes((A/'f5/planes.csv').read_bytes())
q=read(A/'f5/protocol.yaml');q.update(code=sha('source/ph.py'),engine=sha('source/fwd.py'),order='PH 15,16,17 REAL REPEAT, full XY in pairs',original=sha(A/'f5/SHA256SUMS'))
save(P/'protocol.yaml',q)
write(P/'cache_decisions.csv',[dict(model='PH-'+str(i),case=k) for i in [15,16,17] for k in sorted({v['case'] for v in tab(P/'planes.csv')})])
(P/'SHA256SUMS').write_text(''.join(sha(P/k)+'  '+k+'\n' for k in ['protocol.yaml','planes.csv','cache_decisions.csv']))
print('S0 PH ready')

