#!/usr/bin/env bash
# 70B, v3 data (the model-size effect alone): after v4.sh is done, add-on on 4-bit Llama-3.3-70B-Instruct,
# 8 GPUs in step (16 examples per update: 8 x 1 x 2), merge into bf16, serve across 8 GPUs, same exams.
set -u
cd ~/lightserve
set -a; . ~/hf_token.env; set +a
P=~/venv/bin/python
log() { echo "$(date -u +%H:%M:%S) $*" | tee -a ~/exams/llama70b.txt; }
until grep -q "v4 done" ~/exams/v4.txt 2>/dev/null; do sleep 60; done
sleep 60
N=llama70b_v3
log "$N start"
~/venv/bin/torchrun --nproc_per_node 8 --master_port 29510 -m training.qlora_financial.train \
  --model ~/models/Llama-3.3-70B-Instruct --run-name $N --data-dir training/qlora_financial/data/v3 \
  --output-dir ~/sft --liger --flash-attn --grad-accum 2 > ~/sft_$N.log 2>&1
log "$N exit $?"
CUDA_VISIBLE_DEVICES= $P -m training.cpt_financial.merge --base ~/models/Llama-3.3-70B-Instruct \
  --adapter ~/sft/$N/adapter --out ~/models/$N-sft > ~/exams/merge_$N.log 2>&1
log "merge: $(tail -1 ~/exams/merge_$N.log)"
# FlashInfer's all-reduce builds a kernel on first use and 'ninja' isn't on the PATH: off (the
# 2026-12-03 run needed serve70b.sh for this; vLLM then uses its standard all-reduce)
VLLM_ALLREDUCE_USE_FLASHINFER=0 nohup ~/vllm-venv/bin/vllm serve ~/models/$N-sft --served-model-name $N v2 --port 8000 \
  --tensor-parallel-size 8 --max-model-len 8192 --gpu-memory-utilization 0.85 > ~/exams/vllm_$N.log 2>&1 &
spid=$!
for t in $(seq 180); do curl -sf localhost:8000/health >/dev/null && break; sleep 10; done
log "server up"
mkdir -p ~/exams/$N
$P -m training.qlora_financial.official_eval --url http://localhost:8000 --model $N --out-dir ~/exams/$N/official > ~/exams/official_$N.log 2>&1
$P -m training.qlora_financial.sample_eval --url http://localhost:8000 --data-dir training/qlora_financial/data/v3 \
  --out ~/exams/$N/samples.jsonl --compare /nonexistent > ~/exams/sample_$N.log 2>&1
$P -m training.qlora_financial.sample_eval --data-dir training/qlora_financial/data/v3 \
  --out ~/exams/$N/samples.jsonl --checkers --calculator > ~/exams/calc_$N.log 2>&1
log "exams $N exit $?"
kill $spid 2>/dev/null
log "llama70b done"
