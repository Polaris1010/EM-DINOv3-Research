set -eu
p=../../../../../envs/meddinov3/bin/python
after(){
 name=$1;shift
 for s in "$@"; do
  while tmux has-session -t "=$s" 2>/dev/null;do sleep 60;done
 done
 "$p" -B collect_rescue.py "$name"
}
after t1 a1_C00 a1_C01-aug &
after joint joint13_C00 joint13_C10 &
after cpt v2rescue &
(while ! test -s rescue20/N1_muller21_high_c1/READY;do sleep 180;done;after bc bc_C00 bc_C01-aug) &
wait
