"""Print only a complete 4 x 2 internal development table, preserving run files."""
import json,csv,sys,math
from pathlib import Path
root=Path(__file__).resolve().parent
rows=[]
for i in range(4):
    arm='N'+str(i)
    for k in ('jiang25_vol2','muller21_high_c1'):
        r=json.loads((root/f'v62_pair_{arm}_{k}/DONE.json').read_text())
        assert r['arm']==arm and r['volume']==k and r['scored_planes']==(100 if k=='jiang25_vol2' else 1097)
        assert 0 <= r['tp_post'] <= r['tp_pre'] <= r['gt_px']
        assert math.isclose(r['Dice3D'],2*r['tp_post']/(r['gt_px']+r['pred_px']),abs_tol=1e-6)
        r['recall_before_ws']=r['tp_pre']/r['gt_px']
        r['recall_after_ws']=r['tp_post']/r['gt_px']
        rows.append(r)
w=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]))
w.writeheader()
w.writerows(rows)
