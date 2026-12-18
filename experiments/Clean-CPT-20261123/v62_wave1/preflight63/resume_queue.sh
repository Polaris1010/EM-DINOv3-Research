#!/bin/bash
set -eu
test "$(hostname)" = mira-4090-7
for arm in C00 C10; do
 for k in $(seq 1 180); do
  ok=yes
  for i in 1 2 3; do
    test "$(nvidia-smi -i "$i" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 300 || ok=no
    test -z "$(nvidia-smi -i "$i" --query-compute-apps=pid --format=csv,noheader)" || ok=no
  done
  if [ "$ok" = yes ];then break;fi
  sleep 15
 done
 test "$ok" = yes
 bash cpt.sh "$arm" restore resume.py
 while tmux has-session -t "v63_${arm}_restore" 2>/dev/null; do sleep 10; done
done
