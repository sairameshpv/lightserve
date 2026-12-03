#!/usr/bin/env bash
# Full GRPO run on the v3 50/50-mix model, 8 GPUs (2 questions x 8 answers per GPU per update:
# 4,000 questions -> 250 updates), then merge, serve on GPU 0, the same exams as every other model.
set -u
cd ~/lightserve
set -a; . ~/hf_token.env; set +a
P=~/venv/bin/python
N=grpo_mix50
log() { echo "$(date -u +%H:%M:%S) $*" | tee -a ~/exams/rl.txt; }
log "$N start"
~/venv/bin/torchrun --nproc-per-node 8 -m training.qlora_financial.grpo --model ~/models/mix50-sft \
  --output-dir ~/rl/$N > ~/rl_$N.log 2>&1
rc=$?; log "$N train exit $rc"
[ $rc -eq 0 ] || exit 1
CUDA_VISIBLE_DEVICES= $P -m training.cpt_financial.merge --base ~/models/mix50-sft --adapter ~/rl/$N/adapter \
  --out ~/models/$N-sft > ~/exams/merge_$N.log 2>&1
log "merge: $(tail -1 ~/exams/merge_$N.log)"
CUDA_VISIBLE_DEVICES=0 nohup ~/vllm-venv/bin/vllm serve ~/models/$N-sft --served-model-name $N v2 --port 8000 \
  --max-model-len 8192 --gpu-memory-utilization 0.85 > ~/exams/vllm_$N.log 2>&1 &
spid=$!
for t in $(seq 90); do curl -sf localhost:8000/health >/dev/null && break; sleep 10; done
log "server up"
mkdir -p ~/exams/$N
$P -m training.qlora_financial.official_eval --url http://localhost:8000 --model $N --out-dir ~/exams/$N/official > ~/exams/official_$N.log 2>&1
$P -m training.qlora_financial.sample_eval --url http://localhost:8000 --data-dir training/qlora_financial/data/v3 \
  --out ~/exams/$N/samples.jsonl --compare /nonexistent > ~/exams/sample_$N.log 2>&1
$P -m training.qlora_financial.sample_eval --data-dir training/qlora_financial/data/v3 \
  --out ~/exams/$N/samples.jsonl --checkers --calculator > ~/exams/calc_$N.log 2>&1
$P -m training.qlora_financial.paper_grader ~/exams/$N/official/answers.jsonl > ~/exams/$N/official/paper.txt 2>&1
log "exams $N exit $?"
kill $spid 2>/dev/null
log "rl done"
