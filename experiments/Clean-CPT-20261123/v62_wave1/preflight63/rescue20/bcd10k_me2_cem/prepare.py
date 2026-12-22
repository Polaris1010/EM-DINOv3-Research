from pathlib import Path
import json,shutil
r=Path(__file__).resolve().parent
old=r.parent/'bcd10k'
models=('N0_BCD_ME2CEM_10k','P0_FG1_BCD_ME2CEM_10k','CleanC0_FG1_BCD_ME2CEM_10k')
arms=dict(zip(models,['N0','N1','N2']))
assert (old/'LABELS_READY').exists()
p=next((old/'prepared').glob('Dataset*'))
d=r/'prepared'/p.name
d.mkdir(parents=True)
for f in p.glob('*.json'):shutil.copyfile(f,d/f.name)
h=d/'nnUNetPlans_3d_fullres';h.mkdir()
for f in (p/h.name).iterdir():
    if f.is_file():(h/f.name).symlink_to(f.resolve())
s=(old/'train.py').read_text()
s=s[:s.index("assert {'N0_BCD")]+f"assert {arms!r}[run]==arm\n"+s[s.index("assert (pre/"):]
s=s.replace('        h=digest(batch',"""        if (self.n+1)%4==0:
            import cem
            batch=cem.batch(self.n//4,batch)
        h=digest(batch""").replace("sample=dict(target=","sample=dict(domain='cem' if (self.n+1)%4==0 else 'me2',target=")
(r/'train.py').write_text(s)
s=(old/'decode.py').read_text()
s=s[:s.index('models=')]+f'models={models!r}\n'+s[s.index('grid='):]
(r/'decode.py').write_text(s.replace('name==models[2]','False'))
s=(old/'predict.py').read_text().replace("rescue20/bcd10k","rescue20/bcd10k_me2_cem")
(r/'predict.py').write_text(s)
s=(old/'relay.py').read_text()
(r/'lock.py').write_text('from decode import *\nimport statistics as st\n'+s[s.index('def lock():'):s.index('def report(')])
