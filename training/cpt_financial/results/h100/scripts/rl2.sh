#!/usr/bin/env bash
# RL v2: GRPO on the validation questions whose answers disagree (rl_filter.py -> ~/rl/val_mixed.jsonl),
# GPUs 4-7, 3 passes; same settings as the Dec 3 run otherwise. Then merge, serve, the same exams.
set -u
cd ~/lightserve
set -a; . ~/hf_token.env; set +a
P=~/venv/bin/python
N=grpo2_mix50
log() { echo "$(date -u +%H:%M:%S) $*" | tee -a ~/exams/rl2.txt; }
log "$N start ($(wc -l < ~/rl/val_mixed.jsonl) questions)"
CUDA_VISIBLE_DEVICES=4,5,6,7 ~/venv/bin/torchrun --nproc-per-node 4 --master-port 29504 -m training.qlora_financial.grpo \
  --model ~/models/mix50-sft --rows ~/rl/val_mixed.jsonl --epochs 3 --output-dir ~/rl/$N > ~/rl_$N.log 2>&1
rc=$?; log "$N train exit $rc; $(grep -a "updates skipped in all" ~/rl_$N.log | head -1)"
[ $rc -eq 0 ] || exit 1
# the merge needs ~16 GB: wait for room rather than fail
until [ "$(df --output=avail -BG ~ | tail -1 | tr -dc 0-9)" -ge 20 ]; do sleep 60; done
CUDA_VISIBLE_DEVICES= $P -m training.cpt_financial.merge --base ~/models/mix50-sft --adapter ~/rl/$N/adapter \
  --out ~/models/$N-sft > ~/exams/merge_$N.log 2>&1
log "merge: $(tail -1 ~/exams/merge_$N.log)"
CUDA_VISIBLE_DEVICES=4 nohup ~/vllm-venv/bin/vllm serve ~/models/$N-sft --served-model-name $N v2 --port 8004 \
  --max-model-len 8192 --gpu-memory-utilization 0.85 > ~/exams/vllm_$N.log 2>&1 &
spid=$!
for t in $(seq 90); do curl -sf localhost:8004/health >/dev/null && break; sleep 10; done
log "server up"
mkdir -p ~/exams/$N
$P -m training.qlora_financial.official_eval --url http://localhost:8004 --model $N --out-dir ~/exams/$N/official > ~/exams/official_$N.log 2>&1
$P -m training.qlora_financial.sample_eval --url http://localhost:8004 --data-dir training/qlora_financial/data/v3 \
  --out ~/exams/$N/samples.jsonl --compare /nonexistent > ~/exams/sample_$N.log 2>&1
$P -m training.qlora_financial.sample_eval --data-dir training/qlora_financial/data/v3 \
  --out ~/exams/$N/samples.jsonl --checkers --calculator > ~/exams/calc_$N.log 2>&1
$P -m training.qlora_financial.paper_grader ~/exams/$N/official/answers.jsonl > ~/exams/$N/official/paper.txt 2>&1
log "exams $N exit $?"
kill $spid 2>/dev/null
log "rl2 done"
