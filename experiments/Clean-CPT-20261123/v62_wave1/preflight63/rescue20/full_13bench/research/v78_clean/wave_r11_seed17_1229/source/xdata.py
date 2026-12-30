from base8 import *
from plan import mem,timewait,stamp
import types,shutil
assert (Y/'status/A_PASS').is_file()
ext=Y/'external'
mb=F.parent/'benchmark/v78_mb1_1226c'
test=F.parent/'benchmark/me2_24576012_r2'
sys.path.insert(0,str(mb))
import mbdata
ts=types.ModuleType('ten')
ts.__file__=str(test/'testset.py')
src=(test/'testset.py').read_text().split('def prep(')[0].replace("if r['split']=='test'","if r['split']=='test' and r['case_id']!='me2-pyra_test01'").replace('len(case)==11','len(case)==10').replace('==5602','==5102')
exec(src,vars(ts))
keys=list(mbdata.M)+list(ts.case)
assert len(set(keys))==len(keys)==16 and not any('pyra' in k.lower() for k in keys)
arms=list(jobs)
assert len(set(arms))==7
def work(m,k):
 assert m in arms and k in keys
 return ext/'cache'/f'{m}_{k}'
def scored(m,k):return ext/'score'/f'{m}_{k}.json'
def reserve(n):
 d=ext/'locks'/n
 try:d.mkdir()
 except FileExistsError:return False
 dump(d/'owner',dict(host=host(),pid=os.getpid(),time=time.time()))
 return True
def prep(k):
 assert k in keys
 if k in mbdata.M:
  src0=Path('rescue20/external22')/('input_'+k)
  assert (src0/'ready').is_file()
 else:
  src0=test/'prep'/k
  assert (src0/'READY').is_file()
 return np.load(src0/'x.npy',mmap_mode='r'),read(src0/'props.json')
def good(m):
 assert m in arms
 p=path(m)
 assert read(p/'DONE.json')['actual']==10000
 assert read(p/'config.json')['config']==read(p/'config10000.json')==meta(m)
 assert read(p/'config.json')['source']==sha(Y/'source/patched/interfaces.py')
 assert read(p/'encoder_initial.json')==read(p/'encoder_final.json')
 return read(Y/'validation'/(m+'_10000.json'))['hash']
