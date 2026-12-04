#!/usr/bin/env bash
# Reading that teaches answering: build the reading folders from the checked exercises, then three
# short full-weight reading runs on all 8 GPUs, one after another:
#   E = reader + pages with exercises, P = reader + the same pages plain, B = base + pages with exercises
# each followed by the 10-K / WikiText check and a 16 GB bf16 copy (the 32 GB fp32 one is deleted).
set -u
cd ~/lightserve
set -a; . ~/hf_token.env; set +a
P=~/venv/bin/python
log() { echo "$(date -u +%H:%M:%S) $*" | tee -a ~/mid/mid.txt; }
if [ "${SKIP_BUILD:-0}" != 1 ]; then
  $P -m training.cpt_financial.exercises build --exercises ~/mid/exercises.jsonl --out-root ~/mid \
    > ~/mid/build.log 2>&1
  log "build exit $?: $(tail -1 ~/mid/build.log)"
fi
for spec in E:cpt-bf16:E P:cpt-bf16:P B:Meta-Llama-3-8B:E; do
  arm=${spec%%:*}; rest=${spec#*:}; model=${rest%%:*}; dir=${rest#*:}
  tokens=$(( $(du -b ~/mid/$dir/train_*.bin ~/mid/$dir/gen_000.bin | awk '{s+=$1} END {print s}') / 4 ))
  # one pass; checks every 125 updates (3 in all, so the stop-on-rise rule can't end one arm early);
  # no restart points at all, not even the trainer's final one (each is ~90 GB; Dec 3 it filled the disk)
  ~/venv/bin/torchrun --nproc_per_node 8 -m training.cpt_financial.pretrain --full --model ~/models/$model \
    --corpus-dir ~/mid/$dir --out-dir ~/mid/runs --run-name mid_$arm --tokens $tokens \
    --tokens-per-update 262144 --per-gpu 4 --lr 2e-5 --warmup 30 --eval-every 125 --save-every 0 \
    > ~/mid/read_$arm.log 2>&1
  rc=$?
  log "read $arm exit $rc ($tokens tokens): $(grep -a '"updates"' ~/mid/read_$arm.log | tail -1 | cut -c1-200)"
  [ $rc -eq 0 ] || exit 1
  CUDA_VISIBLE_DEVICES= $P -m training.cpt_financial.merge --base ~/mid/runs/mid_$arm/model \
    --out ~/models/mid_$arm > ~/mid/merge_$arm.log 2>&1 && rm -rf ~/mid/runs/mid_$arm/model
  log "bf16 copy $arm: $(tail -1 ~/mid/merge_$arm.log | cut -c1-120)"
done
# the checks after all three, one GPU each (not during the next arm's run: it uses every GPU)
gpu=0
for arm in E P B; do
  CUDA_VISIBLE_DEVICES=$gpu $P -m training.cpt_financial.evaluate --model ~/models/mid_$arm --corpus-dir ~/corpus \
    --out ~/mid/eval_mid_$arm.json > ~/mid/eval_$arm.log 2>&1 &
  gpu=$((gpu + 1))
done
wait
log "checks: $(for a in E P B; do echo -n "$a $(grep -ao 'perplexity[^,]*' ~/mid/eval_mid_$a.json | head -2 | tr '\n' ' ') | "; done)"
log "mid done"
