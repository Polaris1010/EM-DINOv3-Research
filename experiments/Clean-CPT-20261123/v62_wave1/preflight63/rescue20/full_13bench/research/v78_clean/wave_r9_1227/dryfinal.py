from base8 import *
s=(Y/'drive9.py').read_text()
s=s[:s.index('assert jid in')]+"""is16=jid.endswith('16')
spec=meta(jid)
import torch
"""+s[s.index('modeldir='):]
s=s.replace(" (Y/'source/patched'/(jid+'.py')).open('x').write(s)"," compile(s,'dry','exec')")
s=s.replace("(Y/'source/patched'/(jid+'.generator.py')).open('x').write(src78)","src78=src78[:src78.index('exec(compile(build(s)')]+'''generated=build(s)'''")
for m in jobs:
 ctx=dict(__file__=str(Y/'drive9.py'))
 sys.argv=['dry',m]
 exec(s,ctx)
 g=ctx['generated']
 assert 'snapshot9(self)' in g and 'dist=dist*0.' in g and 'seed='+str(meta(m)['seed']) in g
 print(m,len(g))
 assert 'res=super().train_step(batch)' in ctx['generated']
 dump(Y/'audit'/('dryfinal'+m+'.json'),dict(code=digest(ctx['generated'])))
