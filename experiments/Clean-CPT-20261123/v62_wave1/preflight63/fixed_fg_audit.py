import json,math
from pathlib import Path
refs=[]
for d in (Path('FG0'),Path('FG1')):
    r=json.loads((d/'DONE.json').read_text())
    s=json.loads((d/'steps.json').read_text())
    assert len(s)==r['actual']==200
    refs.append([r['cnn'],r['valid'],[(x['data_sha'],x['target'],x['source'],x['lr'],x['epoch']) for x in s]])
    assert refs[-1]==refs[0]
    assert all(math.isfinite(x['loss']) for x in s)
    print(json.dumps(dict(variant=d.name,val=r['val'],impact=r['impact'],init=r['finit'],actual=r['actual'],peak=r['peak'],seconds=r['seconds'],**{k:v for k,v in r['last'].items() if k not in ['target','source','actual','seconds']})))
