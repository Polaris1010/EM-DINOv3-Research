"""Fill the official Pyra test case and merge with locked 10-volume Frontier scores."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import statistics
import subprocess
import time


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'pyra_backfill_20261202'
SOURCE = ROOT.parent / 'clean_cpt_20261123/pyra_full_benchmark_20261130'
CASE = 'me2-pyra_test01'
CONSOLE = ROOT.parent.parent / 'envs/meddinov3/bin/python'
SCALARS = ('dice', 'iou', 'PQ', 'AP50', 'AP75', 'F1_50', 'F1_75', 'MAE')
NETWORKS = {
    'dinov2-panoptic': CONSOLE, 'dinov2-cellpose': CONSOLE,
    'mitonet2d': ROOT.parent / 'mv4_official_mitonet_20261014/venv/bin/python',
    'microsam1-ais': ROOT / 'envs/microsam2/bin/python',
    'microsam2-ais': ROOT / 'envs/microsam2/bin/python',
    'microsam2-apg': ROOT / 'envs/microsam2/bin/python',
    'sam3': ROOT / 'envs/sam3/bin/python', 'omniem': ROOT / 'envs/omniem/bin/python',
    'biomedparse-v2': CONSOLE,
    'nnunet-cc': ROOT / 'envs/nnunet/bin/python',
    'nnunet-watershed': ROOT / 'envs/nnunet/bin/python',
}
HISTORY = {
    'wave-p0-panoptic': ('20261014', 'P0', 'Head C'),
    'wave-p0-cellpose': ('20261014', 'P0', 'Head D'),
    'wave-cleanc0-panoptic': ('20261014', 'Clean-C0_100k', 'Head C'),
    'wave-cleanc0-cellpose': ('20261014', 'Clean-C0_100k', 'Head D'),
    'wave-cleanc1-panoptic': ('20261014', 'Clean-C1_100k', 'Head C'),
    'wave-cleanc1-cellpose': ('20261014', 'Clean-C1_100k', 'Head D'),
    'mitonet3d': ('0', 'MitoNet', 'Native'),
}
HISTORICAL_METRICS = {'dice':'Dice', 'iou':'IoU'}


def record(path, data):
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(data, indent=2) + '\n')
    pending.replace(path)


def score(model):
    import numpy as np
    import torch
    from frontier_eval import score_plane, summarize, jsonl
    from frontier_models import model as build_model

    torch.set_num_threads(2)
    assert torch.cuda.device_count() == 1
    directory = OUTPUT / 'runs' / model
    case_dir = directory / 'cases'
    case_dir.mkdir(parents=True, exist_ok=True)
    prepared = json.loads((SOURCE / 'prepared.json').read_text())
    raw = np.load(SOURCE / 'raw_native_uint8.npy', mmap_mode='r')
    headers = json.loads((OUTPUT / 'label_memmap.json').read_text())
    for header in headers.values():
        header['shape'] = tuple(header['shape'])
    gt, roi = (np.memmap(SOURCE / f'{name}.nii', mode='r', **headers[name]) for name in ('gt', 'mask'))
    assert raw.shape == (500, 4096, 4096) and len(prepared['annotated_z']) == 500
    done = case_dir / f'me2__{CASE}.jsonl'
    stage = done.with_suffix('.part')
    if not done.is_file():
        seen = {r['z'] for r in jsonl(stage)} if stage.exists() else set()
        start = time.monotonic()
        if model == 'biomedparse-v2':
            from biomedparse_smoke import ENV, HF_HOME
            from scipy.ndimage import label
            grid_file = directory / 'official_512.npy'
            if not grid_file.is_file():
                env = os.environ | {'HF_HOME': str(HF_HOME), 'HF_HUB_OFFLINE': '1'}
                subprocess.run([str(ENV / 'bin/python'), '-u', __file__, 'biomed-native', str(grid_file)],
                               env=env, check=True)
            grid = np.load(grid_file, mmap_mode='r')
            assert grid.shape == (500, 512, 512)
            def predict(z, _image):
                fg = grid[z].repeat(8, axis=0).repeat(8, axis=1).astype(bool, copy=False)
                return fg, label(fg)[0]
        else:
            predictor = build_model(model, directory)
            def predict(_z, image):
                return predictor(image)
        with stage.open('a', buffering=1) as out, torch.inference_mode():
            for z in prepared['annotated_z']:
                if z in seen:
                    continue
                truth, valid = np.asarray(gt[:, :, z]), np.asarray(roi[:, :, z]) > 0
                if prepared['transpose_xy']:
                    truth, valid = truth.T, valid.T
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                t0 = time.monotonic()
                fg, ids = predict(z, raw[z])
                torch.cuda.synchronize()
                elapsed = (time.monotonic() - t0) * 1000
                peak = torch.cuda.max_memory_allocated() / 2**30
                result = score_plane(fg, ids, truth, valid)
                out.write(json.dumps(dict(split='me2', group='ME2-Pyra', case=CASE, z=z,
                                          ms_per_slice=elapsed, peak_gib=peak, **result), allow_nan=False) + '\n')
                if z % 25 == 0:
                    print(f'{model} Pyra z={z}/499', flush=True)
        assert {row['z'] for row in jsonl(stage)} == set(prepared['annotated_z'])
        assert len(jsonl(stage)) == 500
        stage.replace(done)
        print(model, '500 planes', time.monotonic() - start, flush=True)
    summarize(directory, expected={'me2': (500, 1)})
    record(directory / 'DONE.json', {'model': model, 'case': CASE, 'planes': 500})


def biomed_native(destination):
    import hydra
    import numpy as np
    import sys
    import torch
    from torch.nn import functional as F
    project = ROOT / 'assets/biomedparse-v2'
    sys.path.insert(0, str(project))
    from inference import postprocess, merge_multiclass_masks
    from utils import process_input
    torch.set_num_threads(2)
    with hydra.initialize_config_dir(version_base=None, config_dir=str(project / 'configs/model')):
        network = hydra.utils.instantiate(hydra.compose(config_name='biomedparse_3D'), _convert_='object')
    network.load_pretrained(str(ROOT / 'assets/biomedparse-weights/biomedparse_v2.ckpt'))
    network.to('cuda').eval()
    with torch.no_grad():
        raw = np.load(SOURCE / 'raw_native_uint8.npy', mmap_mode='r')
        inputs, padding, native, axis = process_input(raw, 512)
        assert axis == 0 and native == 4096 and not any(n for pair in padding for n in pair)
        result = network({'image': inputs.to('cuda').int()[None], 'text': ['mitochondria']},
                         mode='eval', slice_batch_size=4)['predictions']
        masks = F.interpolate(result['pred_gmasks'], size=(512,512), mode='bicubic',
                              align_corners=False, antialias=True)
        volume = merge_multiclass_masks(postprocess(masks, result['object_existence']), [1])
        # The official nearest upsampling is evaluated independently for each XY plane.
        # Keeping the compact mask avoids allocating the entire restored 4096² volume on CUDA.
        sample = volume[:1].float().unsqueeze(0)
        check = F.interpolate(sample, size=(4096,4096), mode='nearest')[0,0].cpu().numpy()
        assert np.array_equal(check, sample[0,0].cpu().numpy().repeat(8,0).repeat(8,1))
        np.save(destination, volume.to(dtype=torch.uint8,device='cpu').numpy())


def csv_rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def refresh():
    from frontier_eval import write_csv
    historical = csv_rows(SOURCE / 'single_host_recovery/pyra_test_by_seed.csv')
    pyra_rows, totals, pending = [], [], []
    split = json.loads((ROOT.parent.parent / 'MitoVerse_data/splits/mitoem2.0.json').read_text())
    subsets = {r['id']: r['me2'] for r in split['volumes'] if r['split']=='test'}
    subsets[CASE] = 'ME2-Pyra'
    for model in (*HISTORY,*NETWORKS):
        original = ROOT / 'results' / model / 'summary.csv'
        if model in HISTORY:
            row, = (r for r in historical if (r['seed'],r['model'],r['head'])==HISTORY[model])
            values = {k: row[HISTORICAL_METRICS.get(k,k)] for k in SCALARS}
            pyra = dict(model=model, group=CASE, n=500, status='reused', **values)
        else:
            run = OUTPUT / 'runs' / model
            if not (run/'DONE.json').is_file():
                pending.append(model)
                continue
            row, = (r for r in csv_rows(run/'summary.csv') if r['group']==CASE)
            pyra = {**row, 'model':model, 'status':'measured'}
        pyra_rows.append(pyra)
        if not original.is_file():
            pending.append(model)
            continue
        rows = [r for r in csv_rows(original) if r['split']=='me2' and r['group']!='ALL'] + [pyra]
        assert {r['group'] for r in rows}==set(subsets), model
        assert sum(int(r['n']) for r in rows)==5602, model
        by_subset = [[r for r in rows if subsets[r['group']]==sub] for sub in sorted(set(subsets.values()))]
        for level,groups in (('11-volume macro',[[row] for row in rows]), ('8-subset macro',by_subset)):
            data = {k:statistics.mean(statistics.mean(float(r[k]) for r in group) for group in groups) for k in SCALARS}
            totals.append(dict(model=model,aggregation=level,n_volumes=11,n_subsets=8,n=5602,**data))
    write_csv(OUTPUT/'pyra_by_model.csv',pyra_rows)
    write_csv(OUTPUT/'me2_11_volume_8_subset.csv',totals)
    record(OUTPUT/'STATUS.json',{'complete_models':len(totals)//2,'pending':pending})
    if not pending:
        record(OUTPUT/'ALL_DONE.READY',{'models':len(totals)//2,'volumes':11,'planes':5602})


def queue(models):
    import frontier_queue as engine
    from frontier_nnunet_cc import checkpoint_ready
    OUTPUT.mkdir(exist_ok=True)
    running = {}
    waiting = list(models)
    while waiting or running:
        for model,(proc,handle,idx) in list(running.items()):
            if proc.poll() is None:
                continue
            handle.close()
            print('EXIT', model, idx, proc.returncode, flush=True)
            del running[model]
        with (OUTPUT/'summary.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            refresh()
        busy = {idx for _,_,idx in running.values()}
        ready = [m for m in waiting if not m.startswith('nnunet-') or
                 (checkpoint_ready() and (ROOT/'training/nnunet'/f'locked_{m.split("-")[1]}.json').is_file())]
        for (idx,uuid),model in zip(((idx,uuid) for idx,uuid in engine.gpu_idle() if idx not in busy), ready):
            env = os.environ | {'CUDA_VISIBLE_DEVICES': uuid, 'OMP_NUM_THREADS':'2', 'OPENBLAS_NUM_THREADS':'2',
                   'MICROSAM_CACHEDIR': str(ROOT/'assets/micro_cache'), 'HF_HOME':str(ROOT/'assets/hf'),
                   'TORCH_HOME':str(ROOT/'assets/torch')}
            if model=='microsam1-ais':
                env['FRONTIER_MICROSAM1_WEIGHTS']=str(ROOT/'assets/micro_fetch')
            log = (OUTPUT/f'{model}.log').open('a')
            proc = subprocess.Popen([str(NETWORKS[model]),'-u',__file__,'run',model], env=env,
                                    stdout=log, stderr=subprocess.STDOUT)
            running[model] = (proc,log,idx)
            waiting.remove(model)
            print('START', model, idx, proc.pid, flush=True)
        if waiting or running:
            time.sleep(30)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=('run','queue','biomed-native'))
    parser.add_argument('values',nargs='+')
    args=parser.parse_args()
    {'run': lambda:score(args.values[0]), 'queue':lambda:queue(args.values),
     'biomed-native':lambda:biomed_native(args.values[0])}[args.action]()
