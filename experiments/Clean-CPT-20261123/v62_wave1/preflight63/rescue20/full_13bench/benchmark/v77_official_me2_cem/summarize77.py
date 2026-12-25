from pathlib import Path
import json,csv,os,threading,statistics,datetime,sys
Y=Path(__file__).resolve().parent
X=Y.parents[1]/'research'/Y.name
models='N0_10k C0_FG1_10k C7_FG1_10k C9_FG1_10k P0_FG1_10k C0_FG0_10k zs ft ais'.split()
fields='model volume mSA PQ3D SQ RQ Dice3D TP FP FN seconds peak_gpu rss'.split()
def emit():
 rows=[];coverage=[]
 for m in models:
  f=Y/m/'metrics.csv'
  if not f.is_file():coverage.append((m,0));continue
  with open(f)as fp:a=list(csv.DictReader(fp))
  assert len(set(r['volume']for r in a))==len(a)
  coverage.append((m,sum(r['volume']not in ('ME2-8','ME2-11','ME2-10','MB1-6')for r in a)))
  rows.extend(a)
 with open(Y/'table.tmp','w')as out:
  w=csv.DictWriter(out,fields);w.writeheader();w.writerows(rows)
 (Y/'table.tmp').replace(Y/'ALL_MODELS.csv')
 print(datetime.datetime.now(datetime.timezone.utc).isoformat(),coverage,flush=True)
 lines=['# v7.7 · Full volume evaluation','', 'Nonblind, single seed. MB1 excludes TEM-100 and includes salivary gland. Lucchi exposure limits strict OOD claims for μSAM2. ME2 supervised for six BCD models and FT. MitoNet ZS has no ME2 fine-tuning. FT uses ME2 only, fixed valid crops for validation, masked Empanada loss. All MitoNet models use three axes and a spacing-dependent median kernel. The median window mapping is an implementation choice.','', 'Common overlap scoring. Native reference recheck is only claimed for JSON entries marked reference_checked. GPU reserved memory and peak process RSS are GiB, not node totals. Counts on aggregate rows are means.','', '|model|volumes / 17|','|---|---:|']+[f'|{m}|{n}|'for m,n in coverage]
 for g in ['MB1-6','ME2-10','ME2-11','ME2-8']:
  lines+=['','## '+g,'','|model|mSA|PQ3D|SQ|RQ|Dice3D|','|---|---:|---:|---:|---:|---:|']
  for r in rows:
   if r['volume']==g:lines+=['|'+r['model']+'|'+'|'.join('%.5f'%float(r[c]) for c in fields[2:7])+'|']
 (Y/'summary.tmp').write_text('\n'.join(lines)+'\n');(Y/'SUMMARY.md').write_bytes((Y/'summary.tmp').read_bytes()) if False else (Y/'summary.tmp').replace(Y/'SUMMARY.md')
 if len(rows)==9*21 and all(n==17 for m,n in coverage):
  (Y/'COVERAGE_COMPLETE').touch();return True
if __name__=='__main__':
 while not emit():threading.Event().wait(90)
