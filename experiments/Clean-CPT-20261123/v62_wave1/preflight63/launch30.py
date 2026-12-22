import os,sys,socket,subprocess,signal,select
from pathlib import Path
work=Path('rescue20/full10k_three_tracks')
work.mkdir(exist_ok=True)
tasks={
'mira-4090-4':[(0,'equal10k_n0',2987518,2987521,'equal27.py N0 N0eq27_10k','full10k_n0','full29.py N0 N0cos29_10k'),(1,'equal10k_n2',2987524,2987527,'equal27.py N2 N2eq27_10k','full10k_n2','full29.py N2 N2cos29_10k'),(2,'base_p0_fg1',2987531,2987534,'equal27.py N1 FG1_P027_2k','full10k_p0_fg1','full29.py N1 FG1_P0cos29_10k')],
'mira-4090-5':[(0,'mve_mws_aff',1522073,1522075,'aux28.py N2 FG1_Aff27','full10k_mws_aff','tracks29.py N2 FG1_Affcos29_10k'),(1,'mve_inst_distill',1522066,1522068,'aux28.py N0 Dist27','full10k_inst_distill','tracks29.py N0 Distcos29_10k')]}
for gpu,old,parent,pid,args,new,cmd in tasks[socket.gethostname()]:
    assert not (Path('rescue20')/cmd.split()[-1]).exists()
    if Path(f'/proc/{pid}').exists():
        import ctypes
        libc=ctypes.CDLL(None,use_errno=True)
        fd=libc.syscall(434,pid,0)
        assert fd>=0,ctypes.get_errno()
        assert Path(f'/proc/{pid}/cwd').resolve()==Path.cwd()
        assert Path(f'/proc/{pid}/cmdline').read_bytes().strip(b'\0').split(b'\0')[1:]==[b'-Bu',*args.encode().split()]
        assert int(Path(f'/proc/{pid}/stat').read_text().split()[3])==parent
        assert int(subprocess.check_output(['tmux','display','-p','-t',old,'#{pane_pid}']))==parent
        print('Superseded by explicit 10k cosine protocol',args,pid,flush=True)
        assert libc.syscall(424,fd,signal.SIGINT,None,0)==0
        assert select.select([fd],[],[],60)[0]
    subprocess.run(['tmux','new-session','-d','-s',new,f'exec bash run27.sh {gpu} {cmd} >{work}/{new}.log 2>&1'],check=True)
    print(new,subprocess.check_output(['tmux','display','-p','-t',new,'#{pane_pid}']).decode(),flush=True)
