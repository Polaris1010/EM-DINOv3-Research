from review import *
tem=X/'tem';j=X/'audit'
rs=tab(tem/'per_image.csv'); assert len(rs)==len({(x['model'],x['case'],x['view']) for x in rs})==2800
assert all((X/'locks'/('tem2_'+m)/'DONE').is_file() for m in models)
w=tab(tem/'per_seed.csv')
for r in w:
 x=[v for v in rs if (v['model'],v['view'])==(r['model'],r['view'])]
 assert len(x)==100 and len({v['case'] for v in x})==100
 assert sum(int(v['GT']) for v in x)==2891
 for c in ['PQ','mSA','Dice','IoU','F1_50','F1_75']:assert abs(float(r[c])-sum(float(t[c]) for t in x)/100)<1e-8
log('S1-count','Does archived R14 match raw overlap counts?','R0 partition hash and R7 LUT plus pair checks','audit/r14_recount_receipt.csv audit/r14_effects.csv','Same scorer family','SA can diverge with tie handling','All 576 passed; 16 APG reconstructions scored from native IDs.','Three other baseline families have receipts only for 3D.')
log('S4','What can be claimed about exposure?','TEM UIDs against three manifests and ME2 split IDs','fairness/sources.csv fairness/exposure_matrix.csv fairness/versions.csv fairness/FAIRNESS.md','Loader inclusion need not imply checkpoint exposure','Lucchi and MitoEM-H parent overlap plausible','936 sample records, 144 units. FT lineage located.','Fixed descriptive comparisons only. UNKNOWN for unresolved upstream identity.')
log('S5-T','Does each image contribute exactly once?','R14 tie rule, ten SA bins per image; exact zero retained','tem/per_image.csv tem/per_seed.csv tem/summary.csv','Flat 2D repeated-input context versus native engines','A correct mean could hide duplicate images','28 sets of 100, each 2891 GT instances. Pixel-IoU and F1 verified.','TEM measures only 2D; no V15 or axial inference. All7 requires separate arithmetic.')
save(X/'TEM_COMPLETE',dict(n=2800,ids=100,sha=sha(tem/'per_image.csv')))
