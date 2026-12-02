#!/usr/bin/env bash
# Night queue (Dec 2): exams for the 4 seed repeats, then the two all-weights fine-tunes on 8 GPUs
# (control = original base, reader = read model), their bf16 copies, and the same exams.
set -u
cd ~/lightserve
set -a; . ~/hf_token.env; set +a
P=~/venv/bin/python
log() { echo "$(date -u +%H:%M:%S) $*" | tee -a ~/exams/night.txt; }
TRAIN="--data-dir training/qlora_financial/data/v3 --output-dir $HOME/sft --liger --flash-attn --chat-template-from meta-llama/Meta-Llama-3-8B-Instruct"

exam() {  # exam <model names...>: one vLLM server per GPU, then official + 1,404 questions + calculator
  local gpu=0 m
  for m in "$@"; do
    CUDA_VISIBLE_DEVICES=$gpu nohup ~/vllm-venv/bin/vllm serve ~/models/$m-sft --served-model-name $m v2 \
      --port $((8000 + gpu)) --max-model-len 8192 --gpu-memory-utilization 0.85 > ~/exams/vllm_$m.log 2>&1 &
    gpu=$((gpu + 1))
  done
  for ((i = 0; i < gpu; i++)); do
    for t in $(seq 90); do curl -sf localhost:$((8000 + i))/health >/dev/null && break; sleep 10; done
  done
  log "servers up: $*"
  gpu=0
  for m in "$@"; do
    (
      url=http://localhost:$((8000 + gpu)); mkdir -p ~/exams/$m
      $P -m training.qlora_financial.official_eval --url $url --model $m --out-dir ~/exams/$m/official > ~/exams/official_$m.log 2>&1
      $P -m training.qlora_financial.sample_eval --url $url --data-dir training/qlora_financial/data/v3 \
        --out ~/exams/$m/samples.jsonl --compare /nonexistent > ~/exams/sample_$m.log 2>&1
      $P -m training.qlora_financial.sample_eval --data-dir training/qlora_financial/data/v3 \
        --out ~/exams/$m/samples.jsonl --checkers --calculator > ~/exams/calc_$m.log 2>&1
      log "exams $m exit $?"
    ) &
    gpu=$((gpu + 1))
  done
  wait
  kill $(pgrep -f "^/home/ubuntu/vllm-venv/bin/python") 2>/dev/null; sleep 30
}

# 1. the seed repeats: wait for their 4 add-ons, merge, exams
SEEDS="control_s1 reader_s1 control_s2 reader_s2"
for r in $SEEDS; do until [ -s ~/sft/$r/adapter/adapter_model.safetensors ]; do sleep 30; done; done
while pgrep -f "^/home/ubuntu/venv/bin/python -m training.qlora_financial.train" >/dev/null; do sleep 15; done
log "seed fine-tunes done"
for r in $SEEDS; do
  case $r in control*) B=~/models/Meta-Llama-3-8B ;; *) B=~/models/cpt-bf16 ;; esac
  CUDA_VISIBLE_DEVICES= $P -m training.cpt_financial.merge --base $B --adapter ~/sft/$r/adapter --out ~/models/$r-sft > ~/exams/merge_$r.log 2>&1 &
done
wait
log "seed merges: $(ls -d ~/models/*_s?-sft | wc -l) of 4"
exam $SEEDS

# 2. all-weights fine-tunes, one after the other on all 8 GPUs; bf16 copy for serving
for r in control reader; do
  case $r in control) B=~/models/Meta-Llama-3-8B ;; *) B=~/models/cpt-bf16 ;; esac
  log "full $r start"
  ~/venv/bin/torchrun --nproc_per_node 8 -m training.qlora_financial.train --full --model $B --run-name full_$r $TRAIN \
    > ~/sft_full_$r.log 2>&1
  log "full $r exit $?"
  CUDA_VISIBLE_DEVICES= $P -m training.cpt_financial.merge --base ~/sft/full_$r/model --out ~/models/full_$r-sft \
    > ~/exams/merge_full_$r.log 2>&1
  log "full $r bf16 copy: $(tail -1 ~/exams/merge_full_$r.log)"
done
exam full_control full_reader
log "night done"
