#!/usr/bin/env bash
# GRPO 10-update test on GPU 7 (idle during v4.1), on the v3 50/50-mix model that vote.sh rebuilds.
set -u
cd ~/lightserve
set -a; . ~/hf_token.env; set +a
log() { echo "$(date -u +%H:%M:%S) $*" | tee -a ~/exams/rltest.txt; }
until grep -qE "mix50 (merged|skipped)" ~/exams/vote.txt 2>/dev/null; do sleep 60; done
if grep -q "mix50 skipped" ~/exams/vote.txt; then log "no mix50 model (disk): not run"; exit 0; fi
log "start"
CUDA_VISIBLE_DEVICES=7 timeout 90m ~/venv/bin/python -m training.qlora_financial.grpo \
  --model ~/models/mix50-sft --max-steps 10 --output-dir ~/rl/grpo_test > ~/rl_grpo_test.log 2>&1
log "exit $? (124 = 90-minute limit)"
