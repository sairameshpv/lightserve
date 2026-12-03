#!/usr/bin/env bash
# v4 answer format, 8B: 3 seeds on the base model + 2 on the 50/50 mix (GPUs 0-4), then merge and
# the same exams as v3 (official sets + our 1,404 questions from data/v3: same questions, same gold).
set -u
cd ~/lightserve
set -a; . ~/hf_token.env; set +a
P=~/venv/bin/python
log() { echo "$(date -u +%H:%M:%S) $*" | tee -a ~/exams/v41.txt; }
TRAIN="--data-dir $HOME/v4src/v41 --output-dir $HOME/sft --bf16-base --bf16-adapters --liger --flash-attn --ckpt-skip-layers 7 --chat-template-from meta-llama/Meta-Llama-3-8B-Instruct"
base_of() { case $1 in *mix50*) echo ~/models/mix50 ;; *) echo ~/models/Meta-Llama-3-8B ;; esac; }
until grep -q "llama70b done" ~/exams/llama70b.txt 2>/dev/null; do sleep 60; done; sleep 60

RUNS="v41_control:42 v41_control_s1:1 v41_control_s2:2 v41_mix50:42 v41_mix50_s1:1"
gpu=0; pids=(); names=""
for spec in $RUNS; do
  n=${spec%%:*}; s=${spec##*:}
  CUDA_VISIBLE_DEVICES=$gpu $P -m training.qlora_financial.train --model $(base_of $n) --run-name $n --seed $s $TRAIN > ~/sft_$n.log 2>&1 &
  pids+=($!); names="$names $n"; gpu=$((gpu + 1))
done
log "v41 fine-tunes started:$names"
wait "${pids[@]}"
log "v41 fine-tunes done"
pids=()
for n in $names; do
  CUDA_VISIBLE_DEVICES= $P -m training.cpt_financial.merge --base $(base_of $n) --adapter ~/sft/$n/adapter --out ~/models/$n-sft > ~/exams/merge_$n.log 2>&1 &
  pids+=($!)
done
wait "${pids[@]}"
gpu=0; spids=(); pids=()
for n in $names; do
  CUDA_VISIBLE_DEVICES=$gpu nohup ~/vllm-venv/bin/vllm serve ~/models/$n-sft --served-model-name $n v2 \
    --port $((8000 + gpu)) --max-model-len 8192 --gpu-memory-utilization 0.85 > ~/exams/vllm_$n.log 2>&1 &
  spids+=($!); gpu=$((gpu + 1))
done
for ((i = 0; i < gpu; i++)); do for t in $(seq 90); do curl -sf localhost:$((8000 + i))/health >/dev/null && break; sleep 10; done; done
log "servers up"
gpu=0
for n in $names; do
  (
    url=http://localhost:$((8000 + gpu)); mkdir -p ~/exams/$n
    $P -m training.qlora_financial.official_eval --url $url --model $n --out-dir ~/exams/$n/official > ~/exams/official_$n.log 2>&1
    $P -m training.qlora_financial.sample_eval --url $url --data-dir training/qlora_financial/data/v3 \
      --out ~/exams/$n/samples.jsonl --compare /nonexistent > ~/exams/sample_$n.log 2>&1
    $P -m training.qlora_financial.sample_eval --data-dir training/qlora_financial/data/v3 \
      --out ~/exams/$n/samples.jsonl --checkers --calculator > ~/exams/calc_$n.log 2>&1
    log "exams $n exit $?"
  ) &
  pids+=($!); gpu=$((gpu + 1))
done
wait "${pids[@]}"
kill "${spids[@]}" 2>/dev/null
log "v41 done"
