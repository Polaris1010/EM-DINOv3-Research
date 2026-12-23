from pathlib import Path
import csv,json,statistics,datetime
A=Path(__file__).parent
U=A.parents[1]
f=(U/'EXPERIMENT_REGISTRY.csv').open('w')
w=csv.writer(f);w.writerow(['run','n','last_loss','peak_GiB','s_step','status'])
lines=['# v7.5 | '+str(datetime.datetime.now(datetime.timezone.utc)),'2130123 reference, aa5307e published audit. Freeze external scores. ME2 12 train + Jiang25/Muller development only. No CPT or B/C.','S7/G3/G5 interpolate FP32 BCD logits between CNN and fused decoder outputs at each scale. G5 EMA 0.99; auxiliary 0.1; C/D low-D contour (includes outer) x6. No external routing.','## Training']
for m in ['S7','G3','G5']:
 d=A/(m+'_FG1_10k')
 a=[json.loads(t) for t in (d/'trace.jsonl').open() if t.endswith('\n')]
 last=a[-1]
 assert all(x['actual']==i for i,x in enumerate(a,1))
 row=[m,len(a),round(last['loss'],5),round(last['peak_reserved_GiB'],2),round((last['seconds']-a[-51]['seconds'])/50,3),'200 paired PASS' if (d/'step200.READY').exists() else 'pending']
 w.writerow(row);lines.append(str(row));print(row)
lines+=['## D1 | partner 3 FG1, 2 FG0, 1 P0. Locked pure ME2 parameters.','model volume Dice PQ SQ RQ bridge Split Merge']
for p in sorted(A.glob('D1*.json')):
 x=json.loads(p.read_text())
 s=' '.join(str(round(x[t],5) if isinstance(x[t],float) else x[t]) for t in ('model','volume','Dice3D','PQ3D','SQ','RQ','cross_rate','Split','Merge'))
 lines.append(s)
 if p.name.startswith('D1_3'):print(s)
 w.writerow([x['model']+'_'+x['volume'],1,'','','','complete'])
lines+=['## D2/D3 | contact-enriched windows; normalized by dz/dxy. AP = average precision. Preliminary linear probes with iteration warnings cannot release M2.']
for p in sorted((A/'probe').glob('*.csv')):
 for x in csv.DictReader(p.open()):
  if x['volume'] in ['jiang25_vol2','muller21_high_c1'] and x.get('task') not in ('small','thin'):
   lines.append(p.name+' '+str(x))
(U/'STATE_AND_DECISIONS.md').write_text('\n\n'.join(lines))

