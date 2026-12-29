from base8 import *
s=(Y/'drive8.py').read_text()
s=s[:s.index('assert jid in')]+"""is16=jid.endswith('16')
spec=meta(jid)
import torch
"""+s[s.index('modeldir='):]
s=s.replace(" (Y/'source/patched'/(jid+'.py')).open('x').write(s)"," compile(s,'dry','exec')")
s=s.replace("(Y/'source/patched'/(jid+'.generator.py')).open('x').write(src78)","src78=src78[:src78.index('exec(compile(build(s)')]+'''generated=build(s)'''")
for m in jobs:
 ctx=dict(__file__=str(Y/'drive8.py'))
 sys.argv=['dry',m]
 exec(s,ctx)
 print(m,len(ctx['generated']))
 assert 'snapshot9(self)' in ctx['generated'] and 'dist=dist*0.' in ctx['generated']
 assert 'res=super().train_step(batch)' in ctx['generated']
 dump(Y/'audit'/('dry'+m+'.json'),dict(code=digest(ctx['generated'])))
