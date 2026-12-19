#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test "$(hostname)" = mira-4090-7
sha256sum -c w2_b/GATES.READY
case "$1" in
 C10) script=w2_det.sh; test ! -e w2_b/C10/formal;;
 C11) script=w3_queue.sh; test ! -e w2_b/C11/smoke;;
 *) exit 2;;
esac
# Change placement only. Keep the verified trainer and its digest unchanged.
body=$(sed 's/mira-4090-5) cards="0 1 2"/mira-4090-7) cards="1 2 3"/;s/nvidia-smi --query-gpu/nvidia-smi -i 1,2,3 --query-gpu/' "$script")
grep -Fq 'mira-4090-7) cards="1 2 3"; main=C10' <<<"$body"
exec bash -c "$body" "$script" w2_b
