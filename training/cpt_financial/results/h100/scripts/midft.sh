#!/usr/bin/env bash
# After mid.sh: the v3 add-on fine-tune (as the mix50 runs) on the three new readers, 8 at once
# (E x3, P x3, B x2), then 2 at a time: merge, serve, official exams + our 1,404 + papers' graders,
# delete the merged copies; then MMLU / ARC / HellaSwag on the three readers (before fine-tuning).
set -u
cd ~/lightserve
set -a; . ~/hf_token.env; set +a
P=~/venv/bin/python
log() { echo "$(date -u +%H:%M:%S) $*" | tee -a ~/mid/mid.txt; }
until grep -q "mid done" ~/mid/mid.txt 2>/dev/null; do sleep 60; done
TRAIN="--data-dir training/qlora_financial/data/v3 --output-dir $HOME/sft --liger --flash-attn \
  --chat-template-from meta-llama/Meta-Llama-3-8B-Instruct --bf16-base --bf16-adapters --ckpt-skip-layers 7"
names=""; pids=(); gpu=0
for spec in midE:E:42 midE_s1:E:1 midE_s2:E:2 midP:P:42 midP_s1:P:1 midP_s2:P:2 midB:B:42 midB_s1:B:1; do
  IFS=: read n arm s <<< "$spec"
  CUDA_VISIBLE_DEVICES=$gpu $P -m training.qlora_financial.train --model ~/models/mid_$arm --run-name $n --seed $s \
    $TRAIN > ~/sft_$n.log 2>&1 &
  pids+=($!); names="$names $n"; gpu=$((gpu + 1)); sleep 45  # staggered: MLflow's database
done
log "fine-tunes started:$names"
wait "${pids[@]}"
log "fine-tunes done: $(for n in $names; do echo -n "$n $(grep -ac Traceback ~/sft_$n.log) "; done)(tracebacks)"
# 2 at a time: merge, serve (GPUs 0-1), exams, delete the two merged copies (16 GB each; the disk
# can't hold all 8, and each is rebuilt from its add-on in a minute if needed)
set -- $names
while [ $# -gt 0 ]; do
  batch="$1 ${2:-}"; shift; [ $# -gt 0 ] && shift
  gpu=0; spids=(); pids=()
  for n in $batch; do
    arm=${n:3:1}
    CUDA_VISIBLE_DEVICES= $P -m training.cpt_financial.merge --base ~/models/mid_$arm --adapter ~/sft/$n/adapter \
      --out ~/models/$n-sft > ~/exams/merge_$n.log 2>&1
    log "merge $n: $(tail -1 ~/exams/merge_$n.log | cut -c1-80)"
    CUDA_VISIBLE_DEVICES=$gpu nohup ~/vllm-venv/bin/vllm serve ~/models/$n-sft --served-model-name $n v2 \
      --port $((8010 + gpu)) --max-model-len 8192 --gpu-memory-utilization 0.85 > ~/exams/vllm_$n.log 2>&1 &
    spids+=($!); gpu=$((gpu + 1))
  done
  for ((i = 0; i < gpu; i++)); do for t in $(seq 90); do curl -sf localhost:$((8010 + i))/health >/dev/null && break; sleep 10; done; done
  gpu=0
  for n in $batch; do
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
  kill "${spids[@]}" 2>/dev/null; wait "${spids[@]}" 2>/dev/null; sleep 20
  for n in $batch; do rm -rf ~/models/$n-sft; done
done
log "exams done"
# general knowledge of the three readers (as forget.sh), one GPU each
L=~/lmeval-venv/bin/lm_eval
gpu=0
for arm in E P B; do
  (
    for t in mmlu:5 arc_challenge:25 hellaswag:10; do
      CUDA_VISIBLE_DEVICES=$gpu $L --model vllm --model_args pretrained=$HOME/models/mid_$arm,gpu_memory_utilization=0.85,max_model_len=4096 \
        --tasks ${t%%:*} --num_fewshot ${t##*:} --batch_size auto --output_path ~/forget/mid_$arm/${t%%:*} \
        > ~/forget/mid_${arm}_${t%%:*}.log 2>&1
    done
    log "forget mid_$arm done"
  ) &
  gpu=$((gpu + 1))
done
wait
log "midft done"
