from base8 import *
s=(E/'s1.py').read_text().replace("m='C4-15'","m='HM-15'").replace("gpu=claim(0)","gpu=claim(3)")
s=s[:s.index('f.r8cap=0')]+"""
assert sha(Y/'source/patched/interfaces.py')==sha(E/'source/patched/interfaces.py')
assert f.r8half and not f.r8cap and 'EM_STAGE2_RMS_CAP' not in os.environ
y=f(*args)
assert torch.equal(ref[1],y[1]) and (ref[0]!=xs[0]).any()
torch.testing.assert_close(y[0],(xs[0]+ref[0])*.5,atol=2e-5,rtol=1e-5)
assert torch.equal(f.r8stats[0][:,5],f.r8stats[0][:,3]*.5)
print('actual half PASS')
"""+s[s.index("with torch.no_grad():\n f.gates"):]
(Y/'s1.py').open('x').write(s)
s=(E/'drive8.py').read_text()
s=s.replace('spec=meta(jid)',"assert reserve('train_'+jid)\nspec=meta(jid)")
s=s.replace(" dump(out/file,rec)",""" dump(out/file,rec)
 anchor=Path(os.environ['e'])/'training'/('H-15' if jid.endswith('15') else 'C4-16')/file
 assert rec==read(anchor),(jid,i,rec,read(anchor))""")
s=s.replace(" assert np.array_equal(values[1", """ assert np.array_equal(values[0,:,2:4]*.5,values[0,:,4:6])
 assert np.array_equal(values[1""")
s=s.replace("            dump(out/f'config{self.n}.json',spec)", """            snapshot9(self)
            dump(out/f'config{self.n}.json',spec)""")
s=s.replace("launcher=(Z/",'''def snapshot9(t):
 import random
 assert 'EM_STAGE2_RMS_CAP' not in os.environ
 torch.save(dict(config=spec,step=t.n,epoch=t.current_epoch,cem=t.n//4,py=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),scheduler=t.lr_scheduler.state_dict(),lr=t.optimizer.param_groups[0]['lr'],next_index=t.n,trace=sha(out/'trace.jsonl')),out/f'rng_{t.n}.pt')
launcher=(Z/''')
(Y/'drive8.py').open('x').write(s)
