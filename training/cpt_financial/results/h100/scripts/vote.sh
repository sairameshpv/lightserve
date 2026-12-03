#!/usr/bin/env bash
# Majority voting (16 answers per question) on the official exams for the v3 add-on models
# (50/50 mix and control, seed 42), on GPUs 5 and 6 while v4.1 uses GPUs 0-4.
# The merged models were deleted earlier; rebuilt here from their adapters (CPU).
set -u
cd ~/lightserve
set -a; . ~/hf_token.env; set +a
P=~/venv/bin/python
log() { echo "$(date -u +%H:%M:%S) $*" | tee -a ~/exams/vote.txt; }
until grep -q "v41 fine-tunes started" ~/exams/v41.txt 2>/dev/null; do sleep 60; done
log "start"
spec="mix50:$HOME/models/mix50:5 control:$HOME/models/Meta-Llama-3-8B:6"
# Merges one at a time, each only if v4.1's merges (~80 GB) + 10 GB still fit after its 16 GB.
for s in $spec; do
  IFS=: read n base gpu <<< "$s"
  free=$(df --output=avail -BG ~ | tail -1 | tr -dc 0-9)
  if [ -d ~/models/$n-sft ]; then continue; fi
  if [ "$free" -lt 106 ]; then log "$n skipped: only ${free} GB free"; continue; fi
  CUDA_VISIBLE_DEVICES= $P -m training.cpt_financial.merge --base $base \
    --adapter ~/sft/$n/adapter --out ~/models/$n-sft > ~/exams/merge_vote_$n.log 2>&1
  log "$n merged: $(tail -1 ~/exams/merge_vote_$n.log)"
done
pids=()
for s in $spec; do
  IFS=: read n base gpu <<< "$s"
  [ -d ~/models/$n-sft ] || continue
  (
    port=$((8000 + gpu))
    CUDA_VISIBLE_DEVICES=$gpu nohup ~/vllm-venv/bin/vllm serve ~/models/$n-sft --served-model-name $n \
      --port $port --max-model-len 8192 --gpu-memory-utilization 0.85 > ~/exams/vllm_vote_$n.log 2>&1 &
    spid=$!
    for t in $(seq 90); do curl -sf localhost:$port/health >/dev/null && break; sleep 10; done
    log "$n server up"
    $P -m training.qlora_financial.official_eval --url http://localhost:$port --model $n --samples 16 \
      --out-dir ~/exams/$n/official_vote > ~/exams/official_vote_$n.log 2>&1
    log "$n exams exit $?"
    kill $spid
    $P -m training.qlora_financial.paper_grader ~/exams/$n/official_vote/answers.jsonl > ~/exams/$n/official_vote/paper.txt 2>&1
    $P -m training.qlora_financial.paper_grader --key vote ~/exams/$n/official_vote/answers.jsonl >> ~/exams/$n/official_vote/paper.txt 2>&1
    log "$n graded"
  ) &
  pids+=($!)
done
wait "${pids[@]}"
log "vote done"
