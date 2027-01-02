from pre import *
import datetime
cc=read(B/'zero_train_mech_1227/audit/modules.json')
assert cc['version']=='0.13.0' and cc['commit']=='d5b507e7c1521c5da477df094fc5e57a6c7a37bb'
extra={'common':'6F64B45B827BC7CA556C34DCFEEF0E236A088062EBBBFDF7AF19A71A2FBCA2D5','humanization':'6BB73C11D53D2D7905B26159C1AEBBFAF2CF90E4087979C8AAE6A24A55F35E43','paper-reviewer':'BC8BFE67EBE466734E5A962791F4F6ECC1E34FEE722454D55C14518F756A583B','paper-writer':'9903B459EBE7EA632A05BCD25718BCBD07BF6B8CB34F2A76500FAB30D2D39575','visual-composer':'2624C220ED54A65E96CA531B35D7DFEEA341C1119C95971F687FFAC4F446A4E0'}
cc['files']=sorted(set(cc['files']+[f'tmp/ccfa_read_1215/ccf-{x}/SKILL.md {h}' for x,h in extra.items()]))
cc['mode']='manual single review, workspace copy'
def log(stage,question,control,evidence,bias,counter,result,limit,status='PASS'):
 p=X/'audit/stage_reviews.jsonl'
 if p.exists() and stage in [json.loads(l)['stage'] for l in p.read_text().splitlines()]:return
 files={f:sha(X/f) for f in evidence.split()}
 with p.open('a') as h:h.write(json.dumps(dict(stage=stage,review_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),modules='audit/modules.json',module_sha=sha(X/'audit/modules.json'),question=question,control=control,evidence=files,bias=bias,strongest_counterexample=counter,finding=result,allowed_claim_and_limit=limit,status=status))+'\n')
if __name__=='__main__':
 save(X/'audit/modules.json',cc)
 log('S0','Is a compatible device free under both host and scheduler budgets?','two probes plus UUID and job locks','protocol.yaml resources/memory_plan.csv resources/94_a.json resources/94_b.json','No cluster-wide reservation guarantee','A relay may be waiting despite no PID','Five trusted nodes accessible. APG isolated. Unpinned nodes excluded.','Only claim the observed reservation state. Recheck pressure.')
 log('S1','Do receipts reproduce the locked 3-seed reference?','R14 file digest and independent per-case rebuild','audit/r14_rebuild.csv audit/anchor_checks.csv audit/r14_files.csv archive/R14.json','Shared historical evaluator','Matching rounded means can hide per-case errors','421 manifest entries and 576 views, 4 anchors verified. Local commit isolated.','Receipt-level verification. Integer recount independently tracked.')
 log('S2','Does the 3D transfer keep inputs fixed?','R14 weights and R11 validated functions','audit/release.csv audit/input_pyra.json audit/weights.json audit/index64.json protocol.yaml','Large-volume memory and ID ordering','Independent slab scores would split long objects','One held-out Pyra input. Global linear indices above 2^33 and face stitching checked.','These tests qualify implementation, not scientific benefit.')
 log('S2-T','Are all samples independent single images?','100 one-to-one image IDs and fixed decoder tests','tem/manifest_100.csv tem/protocol_2d.yaml source/temcheck.py source/temretry.py','2D native versus replicated window','Repeating z cannot supply missing 3D evidence','100 annotated images. Mask function imported in isolation after old module initialization failed.','Adapter results only. No validation of z continuity.')
