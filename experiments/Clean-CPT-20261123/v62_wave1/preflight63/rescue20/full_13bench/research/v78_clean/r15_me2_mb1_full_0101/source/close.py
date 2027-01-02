from pack import *
from review import log
from collections import Counter
d=X/'resources';j=X/'audit'
rr=tab(d/'workers.csv')
c=[]
for r in rr:
 if r['state']=='DONE':
  c.append(dict(task=r['task'],wall_s=float(r['end'])-float(r['start']),maxRSS_GiB=r['rss'],peak_device_MiB=r['trace_peak_allocated_mib']))
write(d/'costs.csv',c)
time_c=sum(v['wall_s'] for v in c if v['task'] in ['py_'+m for m in models])/3600
time_t=sum(v['wall_s'] for v in c if v['task'].startswith('tem2_'))/3600
ram=read(X/'locks/py_uSAM2-APG/heartbeat')
apg=read(X/'pred/py_uSAM2-APG/READY') if (X/'pred/py_uSAM2-APG/READY').exists() else {}
kind=apg.get('level','PENDING')
res=f"""# APG capacity review

M0 found no complete Pyra APG mask. No documented cgroup event tied a historical failure to a particular allocation. Earlier OOM attribution is UNKNOWN. The original single M1 job used the recorded 1.7.5 checkpoint, segmentation mode and auto tiles [4,512,512] with halo [2,128,128]. No other new job was assigned to its host. Actual Pyra status: {kind}. Highest observed M1 RSS {int(ram['VmHWM'].split()[0])/2**20:.2f} GiB at the most recent ledger update. This is a lower bound until exit. Check the live heartbeat before scheduling.

Initial memory accounting omitted the local uint64 halo store retained by bioimage_py 0.2.2 stitching.py during multicut and final renumbering. This adds up to 281.25 GiB of addressable arrays. The revised conservative upper envelope of 559.25 GiB exceeds this host. See memory_plan.csv. The attempt to request a safe interruption of the specific R15 M1 worker was rejected by automatic approval review. No signal was sent. No other process was targeted.

M2 changes only that store from a zero-filled uint64 C array to a new same-layout NPY memory map. Local random and image arrays round-tripped. The original Lucchi++ and ME2 Stem input arrays and historical complete APG labels were checked under the same automatic tiling settings. The original small-volume label files and the M2 outputs matched byte for byte. Both contained nonempty same-label transitions over block boundaries. The second test required a fresh process after repeated dynamic inspection failed before its forward. The correspondence concerns these two inputs only. There is no independent Pyra E0 reference. M3/M4 were not applied. M5 independently counts native-grid integer overlaps by plane and runs whole-volume matching. It cannot lower propagation memory.

Recovery procedure for the owner only, after confirming M1 has safely exited and is not recoverable, and after rechecking the host budget, driver, GPU UUID and exclusivity. Do not start alongside the native process. From the delivery directory with the recorded micro-sam environment and an isolated scratch path, the prepared command is `CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=source TMPDIR="$PWD/scratch" XDG_CACHE_HOME="$PWD/scratch" python -Bu source/m2recovery.py`. The worker verifies absence of the old PID and requires failed status and successful paired tests. A native full result takes precedence. Run scoring only after READY. No threshold, dtype, memory window, image resolution or label rule may change.

Resource totals for completed downstream inference jobs, in single-device worker wall hours including setup and I/O: Pyra {time_c:.2f}, TEM {time_t:.2f}. These sums are not elapsed latency or accelerator-active times. No training was performed.
"""
(d/'apg_recovery.md').write_text(res)
log('S3','Will native APG fit, and is alternate storage lossless?','same native grids and two reference label files','resources/memory_plan.csv resources/apg_equivalence.csv resources/apg_recovery.md','Initial budgeting omitted dense local block store','Historical APG equivalence on small volumes does not establish E0','M2 exact on both tests. Full Pyra status '+kind,'No equality claim on Pyra.','PASS' if apg else 'PARTIAL')
assert len(tab(X/'manifest.csv'))==len(tab(X/'registry.csv'))==3480
assert len(tab(X/'tem/per_image.csv'))==2800
assert len(tab(j/'second_recompute.csv'))==312
assert len(tab(X/'fairness/exposure_matrix.csv'))==936
assert len(tab(X/'fairness/units.csv'))==144
miss=tab(j/'missing.csv')
assert not tab(j/'unexpected.csv')
assert not miss or miss==[dict(model='uSAM2-APG',case='me2-pyra_test01',view='native')]
log('S7','Are key sets, disclosure and local packaging complete?','bidirectional set comparisons and independent weighting','audit/key_counts.csv audit/second_recompute.csv audit/missing.csv audit/unexpected.csv','Full counts do not ensure comparability','No retained 3D partitions for three native methods','Unresolved R15 views: '+str(len(miss)),'Keep incomplete tracks NA. No remote publication.','PARTIAL' if miss else 'PASS')
files={}
def add(folder,names):
 for name in names.split():
  p=X/folder/name
  assert p.is_file(),p
  files[str(p.relative_to(X))]=p
add('', 'REPORT.md protocol.yaml registry.csv manifest.csv')
add('audit','anchor_checks.csv index64.json input_hashes.csv input_pyra.json key_counts.csv missing.csv modules.json r14_effects.csv r14_rebuild.csv r14_recount_receipt.csv release.csv score_recompute.csv second_recompute.csv stage_reviews.jsonl unexpected.csv weights.json')
add('metrics','denominator_changes.csv error_types.csv mb1_3d6.csv mb1_all7.csv mb1.csv me2_10.csv me2_11.csv me2_8.csv native_gaps.csv paired_effects.csv per_case.csv per_seed.csv pyra.csv size_analysis.csv summary.csv')
add('tem','adapter_checks.csv missing_keys.csv per_image.csv per_seed.csv protocol_2d.yaml summary.csv')
add('resources','apg_equivalence.csv apg_recovery.md costs.csv memory_plan.csv')
add('fairness','FAIRNESS.md exposure_matrix.csv sources.csv units.csv versions.csv')
add('source','agg.py apg.py cases.py check_t.py dispatch.py draw.py equiv.py fair.py forward.py hist.py hjobs.py large.py ledger.py localdecode.py localqueue.py m2check.py m2stem.py m2recovery.py nfsdecode.py nfsq.py node.py pre.py produce.py pydecode.py pyscore.py queue15.py recount.py release.py review.py scoring.py second.py tables.py temcheck.py temfinish.py temlaunch.sh temretry.py temretry.sh temrun.py temscore.py')
add('paper','captions_en.md case_index.csv claim_evidence.csv fig2_event_stats.csv fig3_data.csv limitations_en.md paired.csv paired.tex pq_contrasts.csv results_en.md sizes.csv structure.csv table1b.csv table1b.tex table1c.csv table1.csv table1c.tex table1.tex table2.csv table2.tex table_mb1_full.csv volume.csv volume.tex')
for p in files.values():
 try:clean(p.read_text())
 except:print(p.name,'needs review');raise
print('preflight passed',len(files),sum(p.stat().st_size for p in files.values()),'files',time_c,time_t)
if '--archive' in sys.argv:
 assert git('rev-parse','HEAD')==read(root/'R14.json')['commit']
 pack('R15',files)
 for tag in ['R14','R15']:
  for r in tab(root/(tag+'_manifest.csv')):assert sha(repo/tag/r['path'])==r['archive_sha']
 add('archive','R14.json R14_manifest.csv R15.json R15_manifest.csv')
 add('source','pack.py close.py')
 add('resources','memory_trace.csv gpu_map.csv host_budget.csv workers.csv')
 add('audit','r14_files.csv')
 add('tem','infer.csv manifest_100.csv')
 add('paper','fig1.pdf fig1.png fig1.svg fig2_internal.pdf fig2_internal.png fig2_internal.svg fig3.pdf fig3.png fig3.svg')
 sums=X/'SHA256SUMS'
 sums.write_text(''.join(sha(f)+'  '+k+'\n' for k,f in sorted(files.items())))
 for l in sums.read_text().splitlines():
  a,b=l.split('  ',1);assert sha(X/b)==a
 save(X/('PARTIAL' if miss or not apg else 'ALL_DONE'),dict(missing=miss,resource=kind,details='resources/apg_recovery.md',verified=len(files),sha256=sha(sums)))
