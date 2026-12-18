from pathlib import Path
import hashlib,collections,json,sys,random,bisect
b=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(b/'ssl_diversity_d12_100k_20261018/code'))
from sampling import choose
root=b/'clean_cpt_20261123'
spec=json.loads((root/'clean_cpt_manifest.json').read_text())
pool=spec['mitoverse'];cem=spec['cem']
class Groups:
    pass
# Move constant CEM prefix sums outside loop without changing floating-point addition order.
import inspect
src=inspect.getsource(choose)
groups=cem['groups'];cumulative=[];total=0.
for g in groups:total+=g['probability'];cumulative.append(total)
code=src[:src.index("  groups=cem")]+src[src.index('  group=groups'):]
exec(code.replace('def choose','def fast'))
keys=collections.Counter()
ids=set()
zset=set()
digest=bytes(32)
import sqlite3,io
from PIL import Image
from sampling import read_member
db=sqlite3.connect('file:'+str(b.parent/cem['index'])+'?mode=ro&immutable=1',uri=True)
archive=(b.parent/'MitoNet/dataset/cem1.5m.zip').open('rb')
dims={}
def shape(i):
    if i not in dims:
        rec=db.execute('select offset,compressed,bytes,crc,method from images where id=?',(i,)).fetchone()
        with Image.open(io.BytesIO(read_member(archive,*rec))) as im:dims[i]=[im.height,im.width]
    return dims[i]
for batch in range(300000):
    items=[]
    for i in range(batch*16,batch*16+16):
        r=fast(pool,cem,.5,0,i)
        if i<256 or i%8192==0:assert r==choose(pool,cem,.5,0,i)
        if 'image_id' in r:
            ids.add(r['image_id'])
            r.update(native_hw=shape(r['image_id']) ,format_adapter='native_PIL_RGB_then_unchanged_official_RRC')
        else:zset.add((r['volume_id'],r['z']))
        keys[r['volume_id']]+=1
        items.append(r)
    digest=hashlib.sha256(digest+hashlib.sha256(json.dumps(items,sort_keys=True).encode()).digest()).digest()
    if batch==2:print(dims,digest.hex(),flush=True)
    if batch==2:assert digest.hex()=='aa250c0d574b245b4f351ea4d647c1014630bcf82c87a29da2497084a932fd38'
    if batch==2:
        with open('dims.bin','xb') as output:
            import struct
            for j,(i,*rec) in enumerate(db.execute('select id,offset,compressed,bytes,crc,method from images order by offset')):
                with Image.open(io.BytesIO(read_member(archive,*rec))) as im:
                    dims[i]=[im.height,im.width]
                    output.write(struct.pack('<IHH',i,im.height,im.width))
                if j%100000==0:print(j,flush=True)
    if batch%30000==29999:print(batch+1,digest.hex(),flush=True)
assert sum(keys.values())==4800000
with open('exposure_replay.json','x') as f:json.dump(dict(counts=keys,cem_unique=len(ids),mv_unique=len(zset),sample_chain=digest.hex()),f)
for run in ('Clean_C0_100k','Clean_C1_30k_to_100k'):
    assert digest.hex()==json.loads((root/'runs'/run/'result_rank0.json').read_text())['sample_chain']
with open('exposure.json','x') as f:json.dump(dict(counts=keys,cem_unique=len(ids),mv_unique=len(zset),sample_chain=digest.hex()),f)
