#!/usr/bin/env bash
# Exercise writing: Llama-3.3-70B-Instruct, 8-bit (FP8), two 4-GPU copies (the serving study's best
# per GPU). Usage: synth.sh N OUT [SECONDS]  -- N passages, time-boxed to SECONDS (default none).
# Servers are started if not up, and left up (the full run follows the trial); STOP=1 stops them.
set -u
cd ~/lightserve
P=~/venv/bin/python
mkdir -p ~/mid
log() { echo "$(date -u +%H:%M:%S) $*" | tee -a ~/mid/mid.txt; }
up() { curl -sf localhost:$1/health >/dev/null; }
if ! up 8100 || ! up 8101; then
  for i in 0 1; do
    g=$([ $i = 0 ] && echo 0,1,2,3 || echo 4,5,6,7)
    CUDA_VISIBLE_DEVICES=$g VLLM_ALLREDUCE_USE_FLASHINFER=0 nohup ~/vllm-venv/bin/vllm serve \
      ~/models/Llama-3.3-70B-Instruct --served-model-name synth --port $((8100 + i)) --tensor-parallel-size 4 \
      --quantization fp8 --max-model-len 4096 --gpu-memory-utilization 0.88 > ~/mid/synth_server_$i.log 2>&1 &
    echo $! > ~/mid/synth_server_$i.pid
  done
  for p in 8100 8101; do for t in $(seq 120); do up $p && break; sleep 10; done; done
fi
up 8100 && up 8101 || { log "synth servers FAILED"; exit 1; }
log "synth servers up"
name=$(basename $2 .jsonl); t0=$(date +%s)
timeout ${3:-0} $P -m training.cpt_financial.exercises synth --n $1 --out $2 > ~/mid/$name.log 2>&1
rc=$?
log "synth $name exit $rc ($([ $rc = 124 ] && echo time box) $(( $(date +%s) - t0 )) s): $(grep -a passages ~/mid/$name.log | tail -1)"
if [ "${STOP:-0}" = 1 ]; then
  for i in 0 1; do kill $(cat ~/mid/synth_server_$i.pid) 2>/dev/null; done; sleep 30
  log "synth servers stopped"
fi
