from tables29 import *
def append_final():
    import fcntl
    if not all((a/'volumes'/(m+'_'+k)/'done.json').is_file() for m in legacy+new for k in mb|set(me)|{py}):return
    update()
    if not (a/'EXTERNAL_DONE').is_file():return
    target=r/'FULL_3D_VS_2D_COMPARISON.md'
    with target.open('a+',encoding='utf-8') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX)
        fp.seek(0)
        if '<!-- fullcos29-final -->' not in fp.read():
            fp.write('\n\n<!-- fullcos29-final -->\n'+(a/target.name).read_text()+'\n')
if __name__=='__main__':
    dst=r/'MIN_SIZE_2D_3D_ABLATION.md'
    if not dst.exists():
        with dst.open('x') as out:
            print('# Cellpose physical area and D4 physical volume\n\nNo external calibration. 2D stopped before re-inference because both Joint validation caches are absent. 3D tuning uses Jiang25 and Müller only.\n\n|Head D|fg|iterations|min area (px)|cached maps|\n|---|---:|---:|---:|---:|',file=out)
            for n in ['C00_30000_cem','C01-aug_30000_cem','Clean-C0_100k','C00_30000_joint','C10_30000_joint']:
                p=r/'bench'/n if n!='Clean-C0_100k' else F.parent/'clean_cpt_20261123/eval_wave1_seed20261014/runs/Clean-C0_100k/cellpose'
                params=read(p/'lock_receipt.json')['receipt']['params'] if n.endswith('joint') else read(p/'locked.json')['params']
                print('|'+n+'|'+'|'.join(map(str,params))+'|'+str(len(list((p/'tuning_predictions').glob('*.npy'))))+'|',file=out)
            print('\nPhysical area equals pixel count times dx times dy. Per-image calibrated spacing is required. No uniform CEM pixel size was assumed. Locked 3D parameters and volume quantiles are recorded in mve_three_tracks/lock.json, gt_quantiles.csv and internal_d4.csv. The 3D rule maximizes mean internal PQ subject to FN not increasing by more than 1% relative per model-volume. The calibrated comparison is saved separately until all 17 volumes per arm have passed.\n',file=out)
    ext=Path('ext29.py')
    if 'from notes29 import append_final' not in ext.read_text():
        with ext.open('a') as f:f.write("\nif not os.getenv('COMPILE_ONLY'):\n    from notes29 import append_final\n    append_final()\n")
    print(dst.read_text()[:530])
