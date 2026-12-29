from record8 import *
from plan import timewait
import torch
from switches import distance
assert read(Y/'status/s1_ok')['sha']==sha(E/'source/patched/interfaces.py')
for m in jobs:assert (Y/'audit'/('dryfinal'+m+'.json')).exists()
x=torch.zeros(2,3,4,4,requires_grad=True)
y=torch.zeros_like(x);y[:,:,2:]=1
ok=torch.ones_like(x[:,0]).bool()
d=distance(x.sigmoid(),y,ok,'L1')
assert d.item()>0 and torch.autograd.grad(d*0,x,retain_graph=True)[0][:,2].abs().max()==0 and torch.autograd.grad(d,x)[0][:,2].abs().max()>0
assert read(Y/'status/reuse')[0]['model']=='H-15'
while not (Y/'status/data_ok').is_file():timewait(15)
assert sha(Y/'audit/inputs.csv')==sha(E/'audit/inputs.csv')
add('S0','PASS','R8 reuse','38 train/val hashes + CEM manifest, 6 checkpoints and scores, audit/inputs.csv '+sha(Y/'audit/inputs.csv'),'ZIP and HEAD unresolved, executed source anchored; no independent seed for R8 mask','H-15 grade A','high on identities only','reject changed ROI')
add('S1','PASS','Stage2 alone halves',read(Y/'status/s1_ok'),'amplitude compensation possible. Clipping path disabled, exact original fusion SHA','nonzero residual, BF16, gradient, graph-preserving zero, seven dry generators','implementation; verify runtime trajectory','quarantine mismatch')
dump(Y/'status/release',dict(source=sha(Y/'drive9.py'),env='unset',version=sha(Y/'protocol.json')))
print('PASS')
