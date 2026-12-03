#!/usr/bin/env bash
# Teacher-to-student: the 70B's next-word probabilities on every training answer (2 copies, GPUs 0-1
# and 2-3), then the 50/50-mix model's v3 fine-tune + matching loss, 3 seeds (GPUs 0-2), merge, exams.
# kd2: teacher pass already done (Dec 3); FlashAttention on (same loss, 6x faster); starts 45 s apart (MLflow db).
set -u
cd ~/lightserve
set -a; . ~/hf_token.env; set +a
P=~/venv/bin/python
T=~/teacher70b
log() { echo "$(date -u +%H:%M:%S) $*" | tee -a ~/exams/kd.txt; }
log "kd2 start"
KD="--model $HOME/models/mix50 --data-dir training/qlora_financial/data/v3 --output-dir $HOME/sft \
  --chat-template-from meta-llama/Meta-Llama-3-8B-Instruct --bf16-base --bf16-adapters --ckpt-skip-layers 7 \
  --teacher $T --kd-weight 0.5 --flash-attn"
CUDA_VISIBLE_DEVICES=0 $P -m training.qlora_financial.train $KD --run-name kd_practice --max-steps 2 > ~/sft_kd_practice.log 2>&1
rc=$?; log "practice run exit $rc: $(grep -a "Peak GPU" ~/sft_kd_practice.log)"
[ $rc -eq 0 ] || exit 1
names=""; pids=(); gpu=0
for spec in kd_mix50:42 kd_mix50_s1:1 kd_mix50_s2:2; do
  n=${spec%%:*}; s=${spec##*:}
  CUDA_VISIBLE_DEVICES=$gpu $P -m training.qlora_financial.train $KD --run-name $n --seed $s > ~/sft_$n.log 2>&1 &
  pids+=($!); names="$names $n"; gpu=$((gpu + 1)); sleep 45
done
log "student fine-tunes started:$names"
wait "${pids[@]}"
log "student fine-tunes done"
for n in $names; do
  until [ "$(df --output=avail -BG ~ | tail -1 | tr -dc 0-9)" -ge 20 ]; do sleep 60; done
  CUDA_VISIBLE_DEVICES= $P -m training.cpt_financial.merge --base ~/models/mix50 --adapter ~/sft/$n/adapter \
    --out ~/models/$n-sft > ~/exams/merge_$n.log 2>&1
  log "merge $n: $(tail -1 ~/exams/merge_$n.log | cut -c1-80)"
done
gpu=0; spids=(); pids=()
for n in $names; do
  CUDA_VISIBLE_DEVICES=$gpu nohup ~/vllm-venv/bin/vllm serve ~/models/$n-sft --served-model-name $n v2 \
    --port $((8010 + gpu)) --max-model-len 8192 --gpu-memory-utilization 0.85 > ~/exams/vllm_$n.log 2>&1 &
  spids+=($!); gpu=$((gpu + 1))
done
for ((i = 0; i < gpu; i++)); do for t in $(seq 90); do curl -sf localhost:$((8010 + i))/health >/dev/null && break; sleep 10; done; done
log "servers up"
gpu=0
for n in $names; do
  (
    url=http://localhost:$((8010 + gpu)); mkdir -p ~/exams/$n
    $P -m training.qlora_financial.official_eval --url $url --model $n --out-dir ~/exams/$n/official > ~/exams/official_$n.log 2>&1
    $P -m training.qlora_financial.sample_eval --url $url --data-dir training/qlora_financial/data/v3 \
      --out ~/exams/$n/samples.jsonl --compare /nonexistent > ~/exams/sample_$n.log 2>&1
    $P -m training.qlora_financial.sample_eval --data-dir training/qlora_financial/data/v3 \
      --out ~/exams/$n/samples.jsonl --checkers --calculator > ~/exams/calc_$n.log 2>&1
    $P -m training.qlora_financial.paper_grader ~/exams/$n/official/answers.jsonl > ~/exams/$n/official/paper.txt 2>&1
    log "exams $n exit $?"
  ) &
  pids+=($!); gpu=$((gpu + 1))
done
wait "${pids[@]}"
kill "${spids[@]}" 2>/dev/null
log "kd done"
