from pathlib import Path
import os,ctypes,select,sys,csv,statistics,shutil
out=Path('rescue20/full10k_three_tracks')
p=Path('rescue20/mve_three_tracks')
def refresh():
    rr=list(csv.DictReader((p/'TRACK1_TTA_PS.csv').open()))
    if not rr:return
    tmp=out/'track.tmp'
    with tmp.open('w') as f:
        w=csv.DictWriter(f,fieldnames=rr[0]);w.writeheader();w.writerows(rr)
    tmp.replace(out/'TRACK1_TTA_PS.csv')
    print('scored rows',len(rr),flush=True)
    with tmp.open('w') as f:
        print('# Unsupervised polarity and scale routing\n\nHead D evaluated on 175 CEM-val images and two internal volumes. FG1 6k uses 3D validation only. Clean-C0 prototype uses the first training view per CEM train collection with positive foreground. One decision per image or volume. Synthetic inversion swaps candidates, ties retain input. Müller is reversed and excluded from normal-polarity rates. No test labels in routing.\n',file=f)
        print('|model|source|rule|n|flip %|synthetic recovery %|Dice|PQ|\n|---|---|---|---|---|---|---|---|',file=f)
        for m,k in sorted(set((x['model'],x['key'].split('/')[0]) for x in rr)):
            for field in ['entropy','cos']:
                for mode in ['default','polarity','scale']:
                    sel=[];cor=[]
                    for z in sorted(set(x['key'] for x in rr if x['model']==m and x['key'].split('/')[0]==k)):
                        cand=[x for x in rr if x['key']==z and x['model']==m and ((float(x['scale'])==1 or mode=='scale') and (int(x['inv'])==0 or mode=='polarity'))]
                        if len(cand)!={'default':1,'polarity':2,'scale':3}[mode]:continue
                        sel.append(max(cand,key=lambda x:float(x[field])))
                        if mode=='polarity' and k!='muller21_high_c1':cor.append(float(cand[0][field])>float(cand[1][field]))
                    if not sel:continue
                    avg=lambda j:statistics.mean(float(x[j]) for x in sel)
                    print(f"|{m}|{k}|{field} {mode}|{len(sel)}|{100*avg('inv'):.2f}|{100*statistics.mean(cor) if cor else 'NA'}|{avg('dice'):.5f}|{avg('pq'):.5f}|",file=f)
    tmp.replace(out/'TRACK1_TTA_PS.md')
refresh()
if not (p/'TTA_DONE').exists():
    fd=ctypes.CDLL(None).syscall(434,1522605,0)
    if fd>=0:select.select([fd],[],[])
    refresh()
assert (p/'TTA_DONE').exists()
assert len(list(csv.DictReader((out/'TRACK1_TTA_PS.csv').open())))==179*4
(out/'TTA_DONE').touch()
