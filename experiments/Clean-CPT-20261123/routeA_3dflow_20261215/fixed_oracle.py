"""Fixed-mask replay on cached C1 joint NoRAG. Unmatched components retain unique identities."""
import csv,sys,hashlib,os
from pathlib import Path
import numpy as np
from collections import Counter,defaultdict
from oracle import metrics,VolumeScore,intersections,counts
D=Path(__file__).resolve().parent
R=D.parent/'r2_survival_20261203'
sys.path.insert(0,str(R/'final_3d_unification'))
from final3d import volumes
def score(v):
    root=R/'final_3d_breakthrough/work/native_joint'/v.key
    ids,base=[np.load(root/(k+'.npy'),mmap_mode='r') for k in ('fragments','norag_pp3')]
    assert ids.shape==base.shape==v.shape
    keys=['O0_filtered','O0_retain','O1','O3','O4']
    vs={k:VolumeScore() for k in keys}
    sha={k:hashlib.sha256() for k in keys}
    last=defaultdict(dict);breaks=Counter()
    for z in v.score_indices:
        gt,valid=v.gt(z)
        g=np.asarray(gt,dtype='int64')
        a=ids[z].astype('int64');b=base[z].astype('int64')
        if valid is not None:g,a,b=[np.where(valid,t,0) for t in (g,a,b)]
        assert a.max()<10**7 and g.max()<2**32 and b.max()<2**32
        votes=defaultdict(list)
        for (i,j),n in intersections(g,a).items():votes[j].append((n,-i))
        lut=np.zeros(int(a.max())+1,np.int64)
        for i in counts(a):lut[i]=-max(votes[i])[1] if votes[i] else 2**32+z*10**7+i
        unmatched=np.where(a>0,2**32+z*10**7+a,0)
        pred=[b,np.where(b,b,unmatched),lut[a],g,np.where((g>0)&(a>0),g,unmatched)]
        for key,p in zip(keys,pred):
            sha[key].update(np.packbits(p>0).tobytes())
            vs[key].add(g,p,None)
            now=defaultdict(list)
            for (i,j),n in intersections(g,p).items():now[i].append((n,-j))
            for i,ls in now.items():
                j=max(ls)[1]
                if i in last[key] and last[key][i][0]==z-1 and last[key][i][1]!=j:breaks[key]+=1
                last[key][i]=(z,j)
    fixed=['O0_retain','O1','O4']
    assert len({sha[k].digest() for k in fixed})==1
    assert len({vs[k].result()['Dice3D'] for k in fixed})==1
    assert vs['O3'].result()['PQ3D']==1
    for key,s in vs.items():
        deg=Counter(i for i,j in s.overlaps);links=Counter(j for i,j in s.overlaps)
        n=max(len(s.gt),1)
        yield dict(volume=v.key,method=key,foreground_sha256=sha[key].hexdigest(),**metrics(s),
          mean_fragments=sum(deg.values())/n,mean_gt_per_pred=sum(links.values())/max(len(s.pred),1),
          any_hit_recall=len(deg)/n,missed_all=1-len(deg)/n,id_changes=breaks[key],normalized_mae=abs(len(s.pred)-len(s.gt))/n)
if __name__=='__main__':
 assert os.getenv('TMUX') and os.environ['CUDA_VISIBLE_DEVICES']==''
 keys={r['volume'] for r in csv.DictReader(open(D/'step2_oracle_decomp.csv',encoding='utf-8-sig'))}
 assert len(keys)==17
 for part in (False,True):
    for v in volumes({k for k in keys if ('pyra' in k.lower())==part}):
        print('START',v.key,flush=True)
        rows=list(score(v))
        with open('02_ORACLE_PER_VOLUME.csv','a',newline='') as f:
            w=csv.DictWriter(f,rows[0])
            if not f.tell():w.writeheader()
            w.writerows(rows)
        keys.remove(v.key)
        print('REMAINING',len(keys),flush=True)
 assert not keys
