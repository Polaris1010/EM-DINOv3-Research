"""Read only GPU counters on authorized indices, attribute PID peaks only to this run."""
import csv,os,subprocess,time
from pathlib import Path
host=os.uname().nodename
cards={'mira-4090-7':'1,2,3','mira-4090-8':'0,1,2,3','mira-4090-5':'0,1,2,3'}[host]
def query(kind,cols):
    raw=subprocess.check_output(['nvidia-smi','-i',cards,'--query-'+kind+'='+cols,'--format=csv,noheader,nounits'],text=True,timeout=12)
    return list(csv.reader(raw.splitlines(),skipinitialspace=True))
peaks={}
with open('w2_b/resources_'+host+'.csv','x') as f:
 w=csv.writer(f);w.writerow('unix gpu free_MiB utilization pid task used_MiB observed_peak_MiB'.split())
 for _ in range(2880):
    try:
        states={u:(i,m,v) for i,u,m,v in query('gpu','index,uuid,memory.free,utilization.gpu')}
        for uuid,pid,used in query('compute-apps','gpu_uuid,pid,used_memory'):
            proc=Path('/proc')/pid
            if (proc/'cwd').resolve()!=Path.cwd():continue
            args=(proc/'cmdline').read_bytes().decode().split(chr(0))
            task=next((Path(a).name for a in args if a.endswith('.py')),'')
            if task not in ['aug_share.py','wave2_det.py','wave3_grl.py','five_transfer.py']:continue
            peaks[pid]=max(peaks.get(pid,0),int(used))
            w.writerow([int(time.time()),*states[uuid],pid,task,used,peaks[pid]])
        f.flush()
    except (OSError,ValueError,subprocess.SubprocessError):pass
    time.sleep(15)
