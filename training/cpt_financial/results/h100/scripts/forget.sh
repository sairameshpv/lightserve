#!/usr/bin/env bash
# Did reading 10-Ks cost general knowledge? Standard tests (Open LLM Leaderboard v1 shot counts:
# MMLU 5-shot, ARC-Challenge 25-shot, HellaSwag 10-shot) on the models BEFORE any fine-tune:
# the base model, the reader, and the 25/50/75% weight mixes. GPUs 5-7, after RL v2's training.
set -u
set -a; . ~/hf_token.env; set +a
L=~/lmeval-venv/bin/lm_eval
log() { echo "$(date -u +%H:%M:%S) $*" | tee -a ~/exams/forget.txt; }
until grep -q "grpo2_mix50 train exit" ~/exams/rl2.txt 2>/dev/null; do sleep 60; done
log "start"
run() {  # run GPU MODEL_NAME PATH TASK SHOTS [extra]
  CUDA_VISIBLE_DEVICES=$1 $L --model vllm --model_args pretrained=$3,gpu_memory_utilization=0.85,max_model_len=4096 \
    --tasks $4 --num_fewshot $5 --batch_size auto --output_path ~/forget/$2/$4 ${6:-} > ~/forget/$2_$4.log 2>&1
}
mkdir -p ~/forget
run 5 trial ~/models/Meta-Llama-3-8B mmlu 5 "--limit 20"
log "trial exit $?: $(grep -aE '^\|mmlu ' ~/forget/trial_mmlu.log | head -1)"
models="base:$HOME/models/Meta-Llama-3-8B reader:$HOME/models/cpt-bf16 mix25:$HOME/models/mix25 mix50:$HOME/models/mix50 mix75:$HOME/models/mix75"
one() {  # all three tests for one model on one GPU
  gpu=$1; name=$2; path=$3
  run $gpu $name $path mmlu 5; a=$?
  run $gpu $name $path arc_challenge 25; b=$?
  run $gpu $name $path hellaswag 10; c=$?
  log "$name exit $a/$b/$c"
}
set -- $models
one 5 ${1%%:*} ${1#*:} & one 6 ${2%%:*} ${2#*:} & one 7 ${3%%:*} ${3#*:} & wait
one 5 ${4%%:*} ${4#*:} & one 6 ${5%%:*} ${5#*:} & wait
log "forget done"
