from node import *
import csv,itertools,datetime,statistics
R=B/'r15_me2_mb1_full_0101';Y=B/'wave_r11_seed17_1229';W=B/'wave_r10_1228';V=B/'wave_r9_1227'
def read(p):return json.loads(Path(p).read_text())
def tab(p):return list(csv.DictReader(Path(p).open()))
def write(p,a):
 p=Path(p);a=list(a);t=p.with_suffix('.part')
 with t.open('w') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in a for k in r)));w.writeheader();w.writerows(a)
 t.replace(p)
def log(stage,action,hypothesis,alt,inputs,decision='INCONCLUSIVE',lim='fixed predictions, no tuning',next='test paired counterexamples'):
 m=read('audit/modules.json')
 r=dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),stage=stage,action=action,modules=m['files'][:9],location=m['project'],version=m['version'],review='single evidence audit',scope='hypothesis, literature, paired controls, integrity, reporting limits',evidence=hypothesis,alternative=alt,decision=decision,limits=lim,next=next,inputs={str(k):sha(k) for k in inputs})
 with open('audit/stage_reviews.jsonl','a') as f:f.write(json.dumps(r,ensure_ascii=False)+'\n')
def ck(m):
 return (Y if m.endswith('17') else B/'wave_r8_1227' if m=='H-15' else V if m.startswith(('H-','PH-')) else W)/'training'/m/'iteration_10000.pth'

A=B/'r15_1_tem_metric_context_0102'
C=B.parents[7]
MM=C/'mv4_official_mitonet_20261014'
Z=C/'mitonet_v1_orthoplane_20261120'
MB=C/'mb1_official_benchmark_20261015'
