"""Replay the archived A0.5 implementation unchanged through validation."""
from pathlib import Path
D=Path(__file__).resolve().parent
s=(D/'screen.py').read_text(encoding='utf8')
s=s.replace("D=Path(__file__).resolve().parent","WORK=Path(__file__).resolve().parent\nD=WORK.parent")
s=s.replace("root=D/arm;root.mkdir()","root=WORK/'A05_exact_replay';root.mkdir()")
s=s[:s.index("for tag,budget in")]+'''
from model import sha
ck=D/'A05/screen/best.pt'
assert sha(ck)==read(ck.parent/'trained.json')['weights_sha256']
base,helper=build('cellpose');net=Net(base)
net.restore(torch.load(ck,map_location='cpu',weights_only=True))
for k in spl['val']:
    validate(net,k,'replay')
    x=np.load(root/('replay'+k+'.npy'),mmap_mode='r')
    for name,file in [('historical',D/'A05'/('screen'+k+'.npy')),('W0',WORK/'W0'/('step0'+k+'.npy'))]:
        if not file.exists():continue
        y=np.load(file,mmap_mode='r')
        n=sum(np.count_nonzero(a!=b) for a,b in zip(x,y))
        mismatch=sum(np.count_nonzero((a!=0)!=(b!=0)) for a,b in zip(x,y))
        print('REPLAY_DIFF',k,name,n,mismatch,x.size,flush=True)
print('DONE',flush=True)
'''
compile(s,'v35_step0_replay.py','exec')
(D/'v35_step0_replay.py').write_text(s,encoding='utf8')
