#!/usr/bin/env bash
# After the two fine-tunes: merge (control, reader, v3 reference), serve each on its own GPU with
# vLLM, then the official exams (FinQA test, ConvFinQA dev, TAT-QA test) and our 1,404 questions.
set -u
cd ~/lightserve
set -a; . ~/hf_token.env; set +a
P=~/venv/bin/python
mkdir -p ~/exams
log() { echo "$(date -u +%H:%M:%S) $*" | tee -a ~/exams/progress.txt; }

log "merge start"
CUDA_VISIBLE_DEVICES= $P -m training.cpt_financial.merge --base ~/models/Meta-Llama-3-8B --adapter ~/sft/control/adapter --out ~/models/control-sft > ~/exams/merge_control.log 2>&1 &
CUDA_VISIBLE_DEVICES= $P -m training.cpt_financial.merge --base ~/models/cpt-bf16 --adapter ~/sft/reader/adapter --out ~/models/reader-sft > ~/exams/merge_reader.log 2>&1 &
CUDA_VISIBLE_DEVICES= $P -m training.cpt_financial.merge --adapter ~/sft/v3/adapter --out ~/models/v3-sft > ~/exams/merge_v3.log 2>&1 &
wait
for m in control reader v3; do log "merge $m: $(tail -1 ~/exams/merge_$m.log)"; done

# one model per GPU; "v2" is the name sample_eval.py asks for
gpu=0
for m in control reader v3; do
  CUDA_VISIBLE_DEVICES=$gpu nohup ~/vllm-venv/bin/vllm serve ~/models/$m-sft --served-model-name $m v2 \
    --port $((8000 + gpu)) --max-model-len 8192 --gpu-memory-utilization 0.85 > ~/exams/vllm_$m.log 2>&1 &
  gpu=$((gpu + 1))
done
for port in 8000 8001 8002; do
  until curl -sf localhost:$port/health >/dev/null; do sleep 10; done
done
log "servers up"

gpu=0
for m in control reader v3; do
  (
    url=http://localhost:$((8000 + gpu)); mkdir -p ~/exams/$m
    $P -m training.qlora_financial.official_eval --url $url --model $m --out-dir ~/exams/$m/official \
      > ~/exams/official_$m.log 2>&1
    log "official $m exit $?"
    $P -m training.qlora_financial.sample_eval --url $url --data-dir training/qlora_financial/data/v3 \
      --out ~/exams/$m/samples.jsonl --compare /nonexistent > ~/exams/sample_$m.log 2>&1
    log "sample $m exit $?"
    $P -m training.qlora_financial.sample_eval --data-dir training/qlora_financial/data/v3 \
      --out ~/exams/$m/samples.jsonl --checkers --calculator > ~/exams/calc_$m.log 2>&1
    log "calculator rescoring $m exit $?"
  ) &
  gpu=$((gpu + 1))
done
wait
log "all done"
