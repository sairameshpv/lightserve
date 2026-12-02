#!/usr/bin/env bash
# Day queue (Dec 2), after night.sh: (P) training speed study on the H100s, (S) weight averaging
# of the read + original models, (F) add-on fine-tunes: the 50% mix x 3 seeds + seeds 3/4 of
# control and reader, (G) seed repeats of the all-weights fine-tunes, then the 50% mix all-weights.
set -u
cd ~/lightserve
set -a; . ~/hf_token.env; set +a
P=~/venv/bin/python
BASE=~/models/Meta-Llama-3-8B
log() { echo "$(date -u +%H:%M:%S) $*" | tee -a ~/exams/day.txt; }
TRAIN="--data-dir training/qlora_financial/data/v3 --output-dir $HOME/sft --liger --flash-attn --chat-template-from meta-llama/Meta-Llama-3-8B-Instruct"
LORA="--bf16-base --bf16-adapters --ckpt-skip-layers 7"

exam() {  # exam <names>: ~/models/<name>-sft served one per GPU; waits for the exams only
  local gpu=0 m pids=()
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
    pids+=($!)
    gpu=$((gpu + 1))
  done
  wait "${pids[@]}"
  kill $(pgrep -f '^/home/ubuntu/vllm-venv/bin/python /home/ubuntu/vllm-venv/bin/vllm serve') 2>/dev/null
  sleep 30
}

# wait for night.sh to finish (its last servers stopped by the watchdog)
until grep -q "watchdog stopped the servers" ~/exams/night.txt 2>/dev/null; do sleep 30; done
sleep 30
log "day start"

# (S, CPU part) the three mixes, built while the speed study runs
for a in 25 50 75; do
  CUDA_VISIBLE_DEVICES= $P -m training.cpt_financial.average --reader ~/models/cpt-bf16 --original $BASE \
    --alpha 0.$a --out ~/models/mix$a > ~/exams/average_$a.log 2>&1 &
done

# (P) speed study: all-weights reading of the base model, 20 updates of 1M tokens each, no saves
bench() {  # bench <name> <gpus> <per_gpu> [extra flags]
  local name=$1 g=$2 p=$3; shift 3
  CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((g - 1))) timeout 1800 ~/venv/bin/torchrun --nproc_per_node $g \
    -m training.cpt_financial.pretrain --full --bench 20 --model $BASE --corpus-dir ~/corpus \
    --out-dir ~/bench --run-name $name --tokens 200000000 --tokens-per-update 1048576 --per-gpu $p \
    --lr 2e-5 --warmup 2 "$@" > ~/bench_$name.log 2>&1
  log "bench $name exit $? $(grep -h BENCH ~/bench_$name.log | head -1)"
}
bench g8_p4 8 4
bench g8_p2 8 2
bench g8_p8 8 8
bench g4_p4 4 4
bench g2_p4 2 4
bench g8_p1_nockpt 8 1 --no-act-ckpt
bench g8_p2_nockpt 8 2 --no-act-ckpt
bench g8_p4_compile 8 4 --compile
wait  # the mixes
log "mixes: $(ls -d ~/models/mix?? | tr '\n' ' ')"

# (S) mixes: 10-K and WikiText scores, one GPU each
for i in 0 1 2; do
  a=$((25 + 25 * i))
  CUDA_VISIBLE_DEVICES=$i $P -m training.cpt_financial.evaluate --model ~/models/mix$a --corpus-dir ~/corpus \
    --out ~/eval_mix$a.json > ~/exams/eval_mix$a.log 2>&1 &
done
wait
for a in 25 50 75; do log "mix$a: $(grep -h '^\[{' ~/exams/eval_mix$a.log)"; done

# (F) add-on fine-tunes, 7 at once: the 50% mix x 3 seeds, control and reader seeds 3 and 4
gpu=0
RUNS=""
for spec in mix50:42 mix50_s1:1 mix50_s2:2 control_s3:3 control_s4:4 reader_s3:3 reader_s4:4; do
  name=${spec%%:*}; seed=${spec##*:}
  case $name in mix50*) M=~/models/mix50 ;; control*) M=$BASE ;; reader*) M=~/models/cpt-bf16 ;; esac
  CUDA_VISIBLE_DEVICES=$gpu $P -m training.qlora_financial.train --model $M --run-name $name --seed $seed \
    $TRAIN $LORA > ~/sft_$name.log 2>&1 &
  RUNS="$RUNS $name"
  gpu=$((gpu + 1))
done
wait
log "add-on fine-tunes done:$RUNS"
for name in $RUNS; do
  case $name in mix50*) M=~/models/mix50 ;; control*) M=$BASE ;; reader*) M=~/models/cpt-bf16 ;; esac
  CUDA_VISIBLE_DEVICES= $P -m training.cpt_financial.merge --base $M --adapter ~/sft/$name/adapter \
    --out ~/models/$name-sft > ~/exams/merge_$name.log 2>&1 &
done
wait
exam $RUNS

# (G) all-weights fine-tunes on 8 GPUs: seeds 1 and 2 of control and reader, then the 50% mix
FULL=""
for spec in full_control_s1:control:1 full_reader_s1:reader:1 full_control_s2:control:2 full_reader_s2:reader:2 full_mix50:mix50:42; do
  IFS=: read name kind seed <<< "$spec"
  case $kind in control) M=$BASE ;; reader) M=~/models/cpt-bf16 ;; mix50) M=~/models/mix50 ;; esac
  log "$name start"
  ~/venv/bin/torchrun --nproc_per_node 8 -m training.qlora_financial.train --full --model $M --run-name $name \
    --seed $seed $TRAIN > ~/sft_$name.log 2>&1
  log "$name exit $?"
  CUDA_VISIBLE_DEVICES= $P -m training.cpt_financial.merge --base ~/sft/$name/model --out ~/models/$name-sft \
    > ~/exams/merge_$name.log 2>&1 && rm -rf ~/sft/$name/model  # keep the 16 GB copy, drop the 30 GB one
  FULL="$FULL $name"
done
exam $FULL
log "day done"
