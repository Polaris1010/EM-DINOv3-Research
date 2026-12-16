"""Inspect exact 12+2 Zarr inputs prior to nnU-Net planning."""
import csv,json,sys
from pathlib import Path
from importlib.metadata import version
import numpy as np,zarr
D=Path(__file__).resolve().parent
P=D.parent
split=json.loads((P/'splits_final.json').read_text())[0]
data=P.parents[3]/'MitoVerse_data'
manifest={x['volume_id']:x for x in json.loads((P.parent/'routeA_3dflow_20261215/01_SPACING_MANIFEST.json').read_text())}
print('nnunetv2',version('nnunetv2'),flush=True)
with (D/'NNUNET_BC_INPUT_AUDIT_v2.csv').open('x',newline='') as f:
    for role in ('train','val'):
        for key in split[role]:
            r=manifest[key]
            g=zarr.open_group(str(data/r['zarr']),mode='r')
            assert g['img'].shape==g['mito'].shape==tuple(r['native_shape'])
            assert np.issubdtype(g['mito'].dtype,np.integer)
            spacing=g.attrs.asdict().get('mitoverse',{}).get('voxel_nm')
            verified=bool(r['verified'] and spacing and spacing[::-1]==r['spacing_zyx_nm'])
            z,h,w=g['img'].shape
            sl=np.s_[max(0,z//2-2):z//2+2,h//4:h//4+32,w//4:w//4+32]
            valid=None if 'mask' not in g else int((g['mask'][sl]!=0).sum())
            row=dict(volume=key,role=role,shape_zyx=str(g['img'].shape),dtype=str(g['img'].dtype),
                     label_dtype=str(g['mito'].dtype),native_voxel_metadata=str(spacing),
                     zyx_nm=str(r['spacing_zyx_nm']) if verified else None,
                     verified_spacing=verified,has_validity_mask='mask' in g,sample_valid=valid)
            if not f.tell():writer=csv.DictWriter(f,row);writer.writeheader()
            writer.writerow(row);f.flush()
            print(row,flush=True)

