"""Finish the requested matched comparison and publish lightweight evidence."""
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from joint_cem_me2 import HERE,PARENT,cuda_guard

BRANCH='codex/argon-results-20261122'
REPOSITORY='https://github.com/Polaris1010/EM-DINOv3-Research.git'
ARCHIVE=Path('experiments/Clean-CPT-20261123/joint_cem_me2_20261202')
PAIRS=[(m,a) for m in ('Clean-C0_100k','Clean-C1_100k') for a in ('panoptic','cellpose')]
BASELINES=[(f'CEM-only {model} / {arm}',PARENT/'results'/f'wave-{model}-{arm}'/'summary.csv')
           for model in ('cleanc0','cleanc1') for arm in ('panoptic','cellpose')]
INDOMAIN=PARENT/'mitoem2_indomain_vs_usam2'
SPLITS={'mb1':2595,'me2':5102}


def run_hq(arm,index,uuid):
    import torch
    from functools import partial
    import wave_train_v1 as wave
    import frontier_eval as fe
    import frontier_models as fm
    cuda_guard(index,uuid)
    wave.ROOT=HERE/'hq_scoring_setup'
    trainer,build,_,cfg=wave.configure('Clean-C0_100k',arm)
    from heads_decode import predict,decoded_grid
    folder=INDOMAIN/'runs/Clean-C0_100k'/arm
    locked=json.loads((folder/'locked.json').read_text())
    assert locked['validation']=='jiang25_vol2' and trainer.sha(folder/'best.pt')==locked['weights_sha256']
    model,_=build(arm)
    model.head.load_state_dict(torch.load(folder/'best.pt',map_location='cpu',weights_only=True),strict=True)
    model.eval()
    params=tuple(locked['params'])
    def infer(image):
        maps=predict(model,image,arm)
        return maps[0]>cfg['inference']['semantic_threshold'],next(decoded_grid(arm,maps,[params]))[1]
    fe.OUT=HERE
    fm.model=lambda _n,_o:infer
    fe.summarize=partial(fe.summarize,expected={'hq':(20,None)})
    fe.evaluate('me2-train-hq-'+arm,False,cases=(c for c in fe.benchmark_cases() if c.split=='hq'))


def hq_baselines():
    import frontier_queue as queue
    for arm in ('panoptic','cellpose'):
        destination=HERE/'results'/('me2-train-hq-'+arm)/'summary.csv'
        while not destination.is_file():
            devices=list(queue.gpu_idle())
            if not devices:
                time.sleep(30)
                continue
            index,uuid=devices[0]
            subprocess.run([sys.executable,'-u',__file__,'hq',arm,str(index),uuid],
                           env=os.environ|{'CUDA_VISIBLE_DEVICES':uuid},check=True)


def read(path):
    with path.open(newline='') as file:
        return list(csv.DictReader(file))


def generate():
    import frontier_eval as fe
    joint=[(f'CEM+ME2 {m} / {a}',HERE/'results'/f'{m}-{a}'/'summary.csv') for m,a in PAIRS]
    me2=[(f'ME2-only Clean-C0 / {a}',INDOMAIN/'results'/f'me2-indomain-{a}'/'summary.csv') for a in ('panoptic','cellpose')]
    apg=[('μSAM2 APG',PARENT/'results/microsam2-apg/summary.csv')]
    measurements=[]
    for key,path in BASELINES+me2+joint+apg:
        source=read(path)
        assert {r['split']:int(r['n']) for r in source if r['group']=='ALL' and r['split'] in SPLITS}==SPLITS
        measurements.extend(dict(model=key,**r) for r in source)
    for name,_ in me2:
        arm=name.rsplit(' ',1)[1]
        measurements.extend(dict(model=name,**r) for r in read(HERE/'results'/('me2-train-hq-'+arm)/'summary.csv'))
    fe.write_csv(HERE/'joint_cem_me2_all_metrics.csv',measurements)
    report=['# Clean-CPT 双源联合监督适配','',
            '四组使用冻结的 Clean-C0 或 Clean-C1、原版 Head C/D、batch 4、40,000 updates、seed 20261014。'
            '每步从 20,447 张 CEM-MitoLab 训练图与 13 个本地 ME2 训练卷各抽两张。'
            '放弃使用未按区域切分的本地 Pyra 占位训练条目。','',
            '锁参采用 CEM-val 固定 175 张的来源等权 PQ 与 `jiang25_vol2` 100 层的 PQ 各占一半。'
            '同分时按同口径 AP75、阈值字典序选定。全部模型统一比较 MB-1 七组、ME2 十卷及 HQ-5nm 二十视野。','',
            '| 模型 | 评测范围 | N | Dice | PQ | AP75 | MAE | 方孔 |',
            '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in measurements:
        if row['group']!='ALL':
            continue
        cells=[row['model'],row['split'],row['n'],*(f'{float(row[k]):.4f}' if row.get(k) else '—'
               for k in ('dice','PQ','AP75','MAE')),row.get('square_holes') or '—']
        report.append('| '+' | '.join(cells)+' |')
    files=['joint_cem_me2.py','finalize_joint.py','joint_cem_me2_all_metrics.csv','JOINT_CEM_ME2_SUMMARY.md']
    sample_hashes=set()
    pyra=[]
    report+=['','## 训练运行记录','']
    for model,arm in PAIRS:
        folder=HERE/'runs'/model/arm
        checkpoint=json.loads((folder/'trained.json').read_text())
        assert checkpoint['step']==40000 and checkpoint['frozen_encoder_verified']
        sample_hashes.add(checkpoint['prefix_draw_sha256'])
        label=model+'-'+arm
        report.append(f'- {label}，物理 GPU {checkpoint["gpu"]}，40k 用时 {checkpoint["seconds"]/60:.1f} 分钟，保留显存峰值 {checkpoint["peak_reserved"]/2**30:.2f} GiB。')
        for item in ('protocol.json','trained.json','validation_grid.csv'):
            name=label+'_'+item
            shutil.copyfile(folder/item,HERE/name)
            files.append(name)
        output=HERE/'results'/label/'me2_with_pyra.csv'
        if output.is_file():
            pyra.extend(dict(model=label,**row) for row in read(output))
    assert len(sample_hashes)==1
    report.extend(['','μSAM2 APG 的监督来源见独立数据审计。其训练数据规模、架构与预算均不同，MB-1 Lucchi++ 存在已确认的训练数据重叠。',''])
    if pyra:
        fe.write_csv(HERE/'joint_me2_with_pyra.csv',pyra)
        files.append('joint_me2_with_pyra.csv')
        report.extend(['ME2 含 Pyra 的 11 卷等权和 8 子集等权结果另见 `joint_me2_with_pyra.csv`。',''])
    (HERE/'JOINT_CEM_ME2_SUMMARY.md').write_text('\n'.join(report),encoding='utf-8')
    return files


def archive(files):
    root=HERE/'publication_checkout'
    env=os.environ|{'GIT_TERMINAL_PROMPT':'0','GIT_HTTP_LOW_SPEED_LIMIT':'1','GIT_HTTP_LOW_SPEED_TIME':'30'}
    def git(*args):
        return subprocess.check_output(['git','-C',str(root),*args],env=env,text=True,timeout=120).strip()
    if not root.exists():
        subprocess.run(['git','clone','--local','--branch',BRANCH,str(PARENT/'archive_repo'),str(root)],env=env,check=True)
        git('remote','set-url','origin',REPOSITORY)
    try:
        git('fetch','origin',BRANCH)
    except (subprocess.CalledProcessError,subprocess.TimeoutExpired):
        print('Remote fetch unavailable; preparing the validated local commit.',flush=True)
    else:
        git('merge','--ff-only','FETCH_HEAD')
    folder=root/ARCHIVE
    folder.mkdir(parents=True,exist_ok=True)
    paths=[]
    for name in files:
        src=HERE/name
        assert src.stat().st_size<2_000_000 and ('/opt/'+'data/').encode() not in src.read_bytes()
        assert src.suffix in ('.md','.csv','.json','.py')
        shutil.copy2(src,folder/name)
        paths.append(str(ARCHIVE/name))
    result=subprocess.check_output([sys.executable,'scripts/validate_repository.py'],cwd=root,text=True)
    (HERE/'CI_VALIDATION.json').write_text(result)
    git('add','--',*paths)
    staged=git('diff','--cached','--name-only').splitlines()
    assert set(staged).issubset(paths)
    if staged:
        git('-c','user.name=Codex','-c','user.email=codex@users.noreply.github.com','commit','-m',
            'Archive matched Clean-CPT CEM and ME2 joint supervision')
    sha=git('rev-parse','HEAD')
    (HERE/'LOCAL_COMMIT.json').write_text(json.dumps({'sha':sha})+'\n')
    git('push','origin','HEAD:refs/heads/'+BRANCH)
    (HERE/'ALL_DONE.READY').write_text(json.dumps({'sha':sha,'report':f'{REPOSITORY[:-4]}/blob/{sha}/{ARCHIVE}/JOINT_CEM_ME2_SUMMARY.md'})+'\n')


if __name__=='__main__':
    if len(sys.argv)>1:
        _,_,arm,index,uuid=sys.argv
        run_hq(arm,int(index),uuid)
    else:
        prerequisites=[HERE/'results'/f'{m}-{a}'/'PRIMARY_DONE.json' for m,a in PAIRS]
        prerequisites.extend(INDOMAIN/'results'/('me2-indomain-'+a)/'summary.csv' for a in ('panoptic','cellpose'))
        until=time.monotonic()+12*3600
        while not all(p.is_file() for p in prerequisites):
            if time.monotonic()>until:
                raise TimeoutError('The required model evaluations are still incomplete')
            time.sleep(30)
        hq_baselines()
        if (PARENT/'pyra_backfill_20261202/label_memmap.json').is_file():
            pyra_deadline=time.monotonic()+4*3600
            while time.monotonic()<pyra_deadline and not all((p.parent/'PYRA_DONE.json').is_file() for p in prerequisites[:4]):
                time.sleep(30)
        files=generate()
        (HERE/'METRICS_READY.json').write_text(json.dumps({'files':files})+'\n')
        archive(files)
