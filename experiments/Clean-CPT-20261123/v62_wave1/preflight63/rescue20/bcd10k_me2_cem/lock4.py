from decode4 import *
import statistics as st
def lock():
    rows=[]
    for i,t in enumerate(grid):
        q=[read(R/'internal'/n/k/f'grid_{i}.json') for n in models for k in val]
        assert len(q)==8 and len({(x["model"],x["volume"]) for x in q})==8
        assert all(row['volume'] in val and row['thresholds']==list(t) for row in q)
        rows.append(dict(index=i,thresholds=t,pq=st.mean(r['PQ3D'] for r in q),detail=q))
    win=max(rows,key=lambda x:x['pq'])
    data=dict(models=models,volumes=val,min_seed_vox=20,min_size_nm3=15000000,
              order=['t_fg','t_c','t_d','t_mask'],objective='unweighted model and volume mean PQ3D, first grid point breaks ties',
              grid_scores=[r['pq'] for r in rows],**win)
    path=R/'bcd_internal_lock.json'
    if path.exists():assert read(path)['index']==win['index']
    else:dump(path,data)
    return read(path)
