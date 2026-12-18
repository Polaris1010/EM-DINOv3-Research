"""Read-only per-node audit. Run on each authorized node, redirect stdout to a new CSV."""
import csv,os,socket,subprocess,sys,shutil,time
from pathlib import Path

def query(*args):
    return subprocess.check_output(args,text=True,timeout=20).strip()
def rows(k,cols):
    return list(csv.reader(query('nvidia-smi','--query-'+k+'='+cols,'--format=csv,noheader,nounits').splitlines(),skipinitialspace=True))
def main(shared):
    host=socket.gethostname()
    cards=rows('gpu','index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu')
    procs=rows('compute-apps','gpu_uuid,pid,process_name,used_memory')
    topo=query('nvidia-smi','topo','-m')
    info=Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0]
    import torch
    dist=torch.distributed.is_available() and torch.distributed.is_nccl_available()
    data=Path(shared)
    t=time.perf_counter()
    with data.open('rb') as fh:
        size=sum(len(fh.read(1<<20)) for _ in range(128))
    speed=size/(1<<20)/(time.perf_counter()-t)
    w=csv.writer(sys.stdout)
    w.writerow('host,index,uuid,device,total_mib,used_mib,free_mib,util,processes,cpu_affinity,load1,available_kib,tmp_free_bytes,read_mib_s_cached_possible,nccl_compiled,topology'.split(','))
    for card in cards:
        ps=[p[1:] for p in procs if p[0]==card[1]]
        w.writerow([host,*card,ps,len(os.sched_getaffinity(0)),os.getloadavg()[0],info,shutil.disk_usage('/tmp').free,speed,dist,topo])
if __name__=='__main__':main(sys.argv[1])
