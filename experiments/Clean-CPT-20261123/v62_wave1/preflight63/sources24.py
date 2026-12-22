from pathlib import Path
import csv,json,math,collections,time
r=Path('rescue20');a=r/'C00-sqrtN/formal'
w={x['source']:int(x['clean_slices']) for x in csv.DictReader(open('sources.csv')) if int(x['clean_slices'])}
assert len(w)==12
def read(rank):
 for i,line in enumerate((a/f'steps_rank{rank}.jsonl').open(),1):
    if not line.endswith('\n'):break
    x=json.loads(line)
    assert x['step']==i and x['rank']==rank and sum(x['sources'].values())==x['mv'] and 0<=x['mv']<=16
    yield x
def report():
 c=collections.Counter();n=0
 for xx in zip(*(read(i) for i in range(3))):
    n+=1
    for x in xx:c.update(x['sources'])
 total=sum(c.values());alln=n*48
 assert c.keys()==w.keys() and n<=30000
 rows=[dict(step=n,source=k,samples=v,mv_total=total,total=alln,share_mv=v/total,share_all=v/alln,legal_slices=w[k],per_slice_mean=v/w[k],expected_mv=math.sqrt(w[k])/sum(map(math.sqrt,w.values())),cap='none') for k,v in c.most_common()]
 t=r/'extra23/counts.temp'
 with t.open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
 t.replace(r/'C00_SQRTN_30K_SOURCES.csv')
 s=rows[0]
 title=f"Uncapped sqrt(N), steps 1–{n} across all three ranks. Largest cumulative source {s['source']}: {s['samples']:,} / {total:,} MV draws ({s['share_mv']:.4%}), {s['share_all']:.4%} of {alln:,} total draws. Target MV share {s['expected_mv']:.4%}."
 print(time.ctime(),title,flush=True)
 t.write_text('# Source exposure audit\n\n'+title+'\n\nCounts include repeat visits. Exposure per legal slice is a source mean. Smoke runs excluded.\n\n|Source|Draws|MV share|All share|Target|Mean per slice|\n|---|---:|---:|---:|---:|---:|\n'+''.join('|{source}|{samples}|{share_mv:.4%}|{share_all:.4%}|{expected_mv:.4%}|{per_slice_mean:.2f}|\n'.format(**x) for x in rows))
 t.replace(r/'C00_SQRTN_30K_SOURCES.md')
 return n
while report()<30000:time.sleep(240)
