from pathlib import Path
import sys,json
w=Path(__file__).parent
m=sys.argv[1]
assert sys.argv[3]=='2000' and m in {'C7','C8','C9'}
d=w/(m+'_FG1_10k')
assert 'paired PASS 2000' in (w/(m+'.log')).read_text()
assert (d/'iteration_2000.pth').stat().st_size>1000000
early_run=d
line=json.loads((d/'trace.jsonl').read_text().splitlines()[1999])
assert line['update']==2000 and line['actual']==2000
s0=(w/'iv.py').read_text().replace('exec(s)',"""assert "meta=read(run/'DONE.json')" in s
s=s.replace("meta=read(run/'DONE.json')","assert run==early_run and step==2000").replace("arm=meta['arm']","arm='N2'").replace("assert meta['actual']==10000","assert line['actual']==2000")
exec(s)""")
exec(s0)
