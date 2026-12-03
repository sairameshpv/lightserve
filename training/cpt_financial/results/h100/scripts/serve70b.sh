#!/usr/bin/env bash
# Retry of the 70B server: FlashInfer's all-reduce kernel needs an on-the-spot build ('ninja' not on
# PATH) -> off; vLLM falls back to its standard GPU-to-GPU reduce. Port 8000, so llama70b.sh's health
# wait picks it up and runs its exams; stopped as soon as llama70b.sh logs "llama70b done".
N=llama70b_v3
VLLM_ALLREDUCE_USE_FLASHINFER=0 ~/vllm-venv/bin/vllm serve ~/models/$N-sft --served-model-name $N v2 --port 8000 \
  --tensor-parallel-size 8 --max-model-len 8192 --gpu-memory-utilization 0.85 > ~/exams/vllm_${N}_retry.log 2>&1 &
spid=$!
echo "$(date -u +%H:%M:%S) 70B server retry started (pid $spid, FlashInfer all-reduce off)" >> ~/exams/llama70b.txt
until grep -q "llama70b done" ~/exams/llama70b.txt; do kill -0 $spid 2>/dev/null || break; sleep 5; done
kill $spid 2>/dev/null; wait $spid 2>/dev/null
echo "$(date -u +%H:%M:%S) 70B server retry stopped" >> ~/exams/llama70b.txt
