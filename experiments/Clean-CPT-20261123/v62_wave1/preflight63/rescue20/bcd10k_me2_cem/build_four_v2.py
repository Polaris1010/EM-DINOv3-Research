from pathlib import Path
import hashlib,json
R=Path(__file__).resolve().parent
assert not (R/'bcd_internal_lock.json').exists()
name='N2_FG0_BCD_ME2CEM_10k'
def make(source,out,changes):
    src=(R/source).read_text()
    for old,new in changes:
        assert old in src,old
        src=src.replace(old,new)
    compile(src,out,'exec')
    path=R/out
    if path.exists():assert path.read_text()==src
    else:path.write_text(src)
make('decode.py','decode4.py',[("models=('N0","models=('N0"),("C0_FG1_BCD_ME2CEM_10k')","C0_FG1_BCD_ME2CEM_10k','"+name+"')")])
make('predict.py','predict4.py',[('from decode import','from decode4 import')])
make('lock.py','lock4.py',[('from decode import','from decode4 import'),('        assert all(row','        assert len(q)==8 and len({(x["model"],x["volume"]) for x in q})==8\n        assert all(row')])
make('verify_joint.py','verify_four.py',[("C0_FG1_BCD_ME2CEM_10k']","C0_FG1_BCD_ME2CEM_10k','"+name+"']"),('seq[0]==seq[1]==seq[2]','seq[0]==seq[1]==seq[2]==seq[3]'),('verified_{limit}','verified_four_{limit}')])
make('joint_relay.py','relay_four.py',[
 ('from decode import','from decode4 import'),('from lock import','from lock4 import'),('from verify_joint import','from verify_four import'),
 ("R/'predict.py'","R/'predict4.py'"),("R/'decode.py'","R/'decode4.py'"),
 ("'FG1_BCD_10k']","'FG1_BCD_10k','N2_FG0_BCD_10k']"),
 ('range(3)','range(4)'),('len(rows)==102','len(rows)==136'),
 ('ThreadPoolExecutor(3)','ThreadPoolExecutor(4)'),
 ('while not verify(200):wait()',"""assert len(models)==4 and models[3]=='N2_FG0_BCD_ME2CEM_10k'
    print('four arms',models,flush=True)
    while not (R/'FOUR_ACTIVE').exists():wait()
    for checkpoint in (50,200,2000,6000):
        while not verify(checkpoint):wait()"""),
 ('    report(setting)',"""    assert len(setting['detail'])==8 and len(setting['grid_scores'])==36
    report(setting)""")])
from decode4 import models,grid,val
from verify_four import names
assert tuple(names)==models and len(models)==4 and len(grid)==36 and len(val)==2
print(models)
