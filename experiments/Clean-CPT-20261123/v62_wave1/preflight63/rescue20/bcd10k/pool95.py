from pathlib import Path
import os,sys
assert os.uname().nodename=='mira-4090-5' and sys.argv[1] in ('0','2')
code=Path(__file__).with_name('border_pool.py').read_text()
code=code.replace("assert host in ('mira-4090-4','mira-4090-6')","assert host=='mira-4090-5'").replace("assert g in ('123' if six else '23')","assert g in ('0','2')")
code=code.replace("    for k in keys[:3]", """    p=R/'external'/models[0]/py
    if not (p/'done.json').exists():
        nums=[int(l.split()[0]) for l in (p/'predict.log').read_text().splitlines() if l.split() and l.split()[0].isdigit()]
        if not nums or max(nums)>16200 or mem()<365:return
    if mem()<260:return
    for k in keys[:3]""").replace("if mem()<(365 if six else 335):continue","if mem()<260:continue")
exec(compile(code,'border_pool.py','exec'))
