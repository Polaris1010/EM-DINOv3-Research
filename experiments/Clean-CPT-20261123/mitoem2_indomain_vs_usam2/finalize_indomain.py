"""Assemble and publish the final two-arm in-domain comparison."""
from pathlib import Path
import csv
import json
import os
import shutil
import subprocess
import time


HERE = Path(__file__).resolve().parent
FRONTIER = HERE.parent
BRANCH = 'codex/argon-results-20261122'
REPOSITORY = 'https://github.com/Polaris1010/EM-DINOv3-Research.git'
DESTINATION = Path('experiments/Clean-CPT-20261123/mitoem2_indomain_vs_usam2')
ARMS = ('panoptic', 'cellpose')
MODELS = {
    'Clean-C0 CEM-only / Head C': FRONTIER/'results/wave-cleanc0-panoptic/summary.csv',
    'Clean-C0 CEM-only / Head D': FRONTIER/'results/wave-cleanc0-cellpose/summary.csv',
    'Clean-C0 ME2-train / Head C': HERE/'results/me2-indomain-panoptic/summary.csv',
    'Clean-C0 ME2-train / Head D': HERE/'results/me2-indomain-cellpose/summary.csv',
    'μSAM2 APG': FRONTIER/'results/microsam2-apg/summary.csv',
}
METRICS = ('dice','iou','PQ','AP50','AP75','MAE')


def write_rows(path, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def prepare():
    rows = []
    for model,path in MODELS.items():
        with path.open(newline='') as f:
            source = [r for r in csv.DictReader(f) if r['split'] in ('mb1','me2')]
        assert {(r['split'],int(r['n'])) for r in source if r['group']=='ALL'}=={('mb1',2595),('me2',5102)}
        rows.extend(dict(model=model,**r) for r in source)
    totals = [r for r in rows if r['group']=='ALL']
    write_rows(HERE/'mitoem2_indomain_comparison.csv',totals)
    write_rows(HERE/'mitoem2_indomain_by_group.csv',[r for r in rows if r['group']!='ALL'])
    lines = ['# Clean-C0 的 MitoEM 2.0 同域监督适配','','两组在同一 Clean-C0 编码器上只训练读出头。'
             '使用同一批 13 个本地 ME2 训练卷、batch 4、40,000 updates、seed 20261014。'
             '本地 Pyra 占位条目指向未按区域切分的原卷，已排除。'
             '在 `jiang25_vol2` 的 100 张切片锁定后处理，测试范围为固定 ME2 10 卷和 MB-1 七组。','',
             '| 模型 | 评测 | 样本数 | Dice | IoU | PQ | AP50 | AP75 | MAE |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in totals:
        fields=[r['model'],r['split'],r['n'],*(f'{float(r[k]):.4f}' for k in METRICS)]
        lines.append('| '+' | '.join(fields)+' |')
    lines+=['','训练保留原版 Head C/D、固定编码器与 Gauss + Stride-120。'
             'Han24 训练和评分使用有效区掩膜。MB-1 按七组等权，ME2 按十卷等权。'
             'μSAM2 与本实验共享部分 ME2 标注来源，监督语料总量和训练预算不同。'
             '另外，μSAM2 的 Lucchi 训练卷与 MB-1 Lucchi++ 重叠。','']
    files=['USAM2_DATASET_AUDIT.md','MITOEM2_INDOMAIN_SUMMARY.md','mitoem2_indomain_comparison.csv',
           'mitoem2_indomain_by_group.csv','mitoem2_indomain.py','finalize_indomain.py']
    for arm in ARMS:
        run=HERE/'runs/Clean-C0_100k'/arm
        audit={k:json.loads((run/k).read_text()) for k in ('protocol.json','trained.json','locked.json')}
        assert audit['trained.json']['step']==40000 and audit['trained.json']['frozen_encoder_verified']
        verify=f'{arm}_training_receipt.json'
        (HERE/verify).write_text(json.dumps(audit,indent=2)+'\n')
        files.append(verify)
        grid=f'{arm}_validation_grid.csv'
        shutil.copyfile(run/'validation_grid.csv',HERE/grid)
        files.append(grid)
        elapsed=audit['trained.json']['seconds']/60
        peak=audit['trained.json']['peak_reserved']/2**30
        params=audit['locked.json']['params']
        lines.append(f'- `{arm}` 在 GPU {audit["trained.json"]["gpu"]} 完成训练，耗时 {elapsed:.1f} 分钟，CUDA 保留显存峰值 {peak:.2f} GiB，验证锁参 `{params}`。')
    (HERE/'MITOEM2_INDOMAIN_SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return files


def publish(names):
    checkout=HERE/'publication_checkout'
    env=os.environ | {'GIT_TERMINAL_PROMPT':'0', 'GIT_PAGER':'cat'}
    def git(*arguments):
        return subprocess.check_output(['git','-C',str(checkout),*arguments],env=env,text=True).strip()
    if not checkout.exists():
        subprocess.run(['git','clone','--local','--branch',BRANCH,str(FRONTIER/'archive_repo'),str(checkout)],env=env,check=True)
        git('remote','set-url','origin',REPOSITORY)
    try:
        git('fetch','origin',BRANCH)
    except subprocess.CalledProcessError:
        print('Remote fetch failed. Preparing the checked local commit at the available base.',flush=True)
    else:
        git('merge','--ff-only','FETCH_HEAD')
    dest=checkout/DESTINATION
    dest.mkdir(parents=True,exist_ok=True)
    for name in names:
        source=HERE/name
        assert source.stat().st_size<2_000_000 and bytes('/opt/'+'data/', 'utf-8') not in source.read_bytes()
        shutil.copyfile(source,dest/name)
    validator=checkout/'scripts/validate_repository.py'
    result=subprocess.check_output(['python3',str(validator)],cwd=checkout,text=True)
    (HERE/'CI_VALIDATION.json').write_text(result)
    git('add','--',*(str(DESTINATION/name) for name in names))
    staged=git('diff','--cached','--name-only').splitlines()
    assert all(k in {str(DESTINATION/n) for n in names} for k in staged)
    if staged:
        git('-c','user.name=Codex','-c','user.email=codex@users.noreply.github.com','commit','-m',
            'Archive MitoEM 2.0 in-domain comparison and micro-SAM2 provenance audit')
    sha=git('rev-parse','HEAD')
    (HERE/'LOCAL_COMMIT.json').write_text(json.dumps({'sha':sha},indent=2)+'\n')
    git('push','origin',f'HEAD:refs/heads/{BRANCH}')
    url=f'https://github.com/Polaris1010/EM-DINOv3-Research/blob/{sha}/{DESTINATION}/MITOEM2_INDOMAIN_SUMMARY.md'
    (HERE/'ALL_DONE.READY').write_text(json.dumps({'commit':sha,'report':url},indent=2)+'\n')


if __name__=='__main__':
    till=time.monotonic()+8*3600
    while not all(path.is_file() for path in MODELS.values()):
        if time.monotonic()>till:
            raise TimeoutError('The training and evaluations did not produce both summary files')
        time.sleep(30)
    artifacts=prepare()
    (HERE/'METRICS_READY.json').write_text(json.dumps({'files':artifacts},indent=2)+'\n')
    publish(artifacts)
