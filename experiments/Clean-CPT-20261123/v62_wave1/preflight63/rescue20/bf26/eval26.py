import sys,hashlib
from pathlib import Path
m,k=sys.argv[1:]
py=k=='me2-pyra_test01'
src=Path('pyra24.py' if py else 'external23.py')
assert hashlib.sha256(src.read_bytes()).hexdigest()==('279503020b4e7d5aa026ac1f6001ad15216d445f3a9080ca283e1c8a7d1c4a70' if py else '694d2945c7bc1a1d6a32630ab417f36f04f5079fe2ad7a88af8498bb1b5a0e0b')
code=src.read_text()
assert m in ('FG1_BF26_6k','FG1_BF26_10k')
if m.endswith('_6k'):
    path=next(Path('rescue20/FG1_CleanC0_100k_10k').glob('results/**/checkpoint_best.pth'))
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    assert h.hexdigest()=='385a377d63b7a3032faeb3d8fa1e7a7a23f4f988c8a07b3c94882dc878cc64d9'
    code=code.replace("trajectory=name=='FG1_CleanC0_100k_10k_at2k'","trajectory=True").replace("'actual':2000","'actual':6000").replace("else 2000)","else 6000)").replace("run/'iteration_2000.pth'",f"Path({str(path)!r})")
    assert str(path) in code and 'else 6000)' in code
print('D4',m,k,src,flush=True)
exec(compile(code,str(src),'exec'))
