from pathlib import Path
import sys
w=Path(__file__).parent
tag,layer,step=sys.argv[1:]
assert layer in ('2','3') and step in ('2000','6000')
out=w/f'paired{step}_s{layer}'
sys.argv=[sys.argv[0],layer,'-10']
if tag=='infer':
 src=(w/'d9.py').read_text().replace("d=Path(__file__).parent/('stage'+sys.argv[1])","d=out").replace("in [10000]","in ["+step+"]")
 src=src.replace("cs=pick(ref['on'],3*i+j)", """basefile=w/('stage'+sys.argv[1])/f'{k}-{j}-10000.npz'
   orig=np.load(basefile)
   assert np.array_equal(starts,orig['starts'])
   cs=dict(zip(orig['keys'].tolist(),orig['points']))""")
 assert 'basefile=' in src and 'd=out' in src
else:
 assert (out/'READY').exists()
 file={'score':'effects_r.py','proxy':'proxy_v2.py'}[tag]
 src=(w/file).read_text().replace("A/'R2'/('stage'+str(stage))","out").replace("w/('stage'+str(stage))","out")
 assert '=out' in src and "('stage'+str(stage))" not in src
exec(compile(src,tag,'exec'))
