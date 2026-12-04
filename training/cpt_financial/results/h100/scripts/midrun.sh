#!/usr/bin/env bash
# The whole night: exercises for 40k passages (1.5 h box), servers stopped, GPUs checked free,
# then the three reading runs (mid.sh); midft.sh runs separately and starts on "mid done".
set -u
log() { echo "$(date -u +%H:%M:%S) $*" | tee -a ~/mid/mid.txt; }
STOP=1 ~/synth.sh 40000 ~/mid/exercises.jsonl 5400
busy=8
for t in $(seq 30); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 1000' | wc -l)
  [ $busy = 0 ] && break; sleep 10
done
[ $busy = 0 ] || { log "GPUs still busy after the servers stopped: $busy"; exit 1; }
~/mid.sh
