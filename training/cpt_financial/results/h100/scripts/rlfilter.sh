#!/usr/bin/env bash
# RL v2 step 1: which validation questions get mixed answers from the 50/50-mix model? (GPU 4)
set -u
cd ~/lightserve
log() { echo "$(date -u +%H:%M:%S) $*" | tee -a ~/exams/rl2.txt; }
CUDA_VISIBLE_DEVICES=4 nohup ~/vllm-venv/bin/vllm serve ~/models/mix50-sft --served-model-name mix50 \
  --port 8004 --max-model-len 8192 --gpu-memory-utilization 0.85 > ~/exams/vllm_rlfilter.log 2>&1 &
spid=$!
for t in $(seq 90); do curl -sf localhost:8004/health >/dev/null && break; sleep 10; done
log "filter server up"
~/venv/bin/python -m training.qlora_financial.rl_filter --url http://localhost:8004 --model mix50 \
  --out ~/rl/val_mixed.jsonl > ~/exams/rl_filter.log 2>&1
log "filter exit $?: $(tail -1 ~/exams/rl_filter.log)"
kill $spid; wait $spid 2>/dev/null
log "filter done"
