#!/usr/bin/env bash
# 70B serving study: the fine-tuned Llama-3.3-70B (v3) under vLLM, on real exam prompts
# (~/bench_prompts.jsonl: 400 prompts, each answer fixed to the 70B's own answer length).
# --custom-output-len -1: use each prompt's own length (its default, 256, overrides them; found Dec 3).
# Usage: serve_bench.sh CONFIG...   (CONFIG = tp4_bf16 | tp4_fp8 | tp2_fp8 | tp4_bf16_spec | tp8_bf16)
# Each: start the server, 4 load levels (1 / 8 / 32 / 128 requests at once), stop the server.
# tp4_fp8 also sits the official exams (is 8-bit as accurate?).
set -u
cd ~/lightserve
P=~/venv/bin/python
M=~/models/llama70b_v3-sft
OUT=${OUT:-~/bench70b}; mkdir -p $OUT
# GPUS: the 4 GPUs to use (default 0-3; tp2 uses the first 2). Prefix caching OFF: the same 400 prompts are
# sent at every load level, so a cache would skip the prompt work in later levels (found Dec 3, first run).
G=(${GPUS:-0 1 2 3})
log() { echo "$(date -u +%H:%M:%S) $*" | tee -a ~/exams/bench.txt; }
for cfg in "$@"; do
  extra=""; gpus=${G[0]},${G[1]},${G[2]},${G[3]}; tp=4
  case $cfg in
    tp4_bf16) ;;
    tp4_fp8) extra="--quantization fp8" ;;
    tp2_fp8) extra="--quantization fp8"; gpus=${G[0]},${G[1]}; tp=2 ;;
    tp4_bf16_spec) extra="--speculative-config {\"model\":\"$HOME/models/mix50-sft\",\"num_speculative_tokens\":3}" ;;
    tp8_bf16) gpus=0,1,2,3,4,5,6,7; tp=8 ;;
    *) log "unknown config $cfg"; continue ;;
  esac
  CUDA_VISIBLE_DEVICES=$gpus VLLM_ALLREDUCE_USE_FLASHINFER=0 nohup ~/vllm-venv/bin/vllm serve $M \
    --served-model-name llama70b --port 8100 --tensor-parallel-size $tp --max-model-len 8192 \
    --gpu-memory-utilization 0.85 --disable-prefix-caching $extra > $OUT/server_$cfg.log 2>&1 &
  spid=$!
  up=0; for t in $(seq 120); do curl -sf localhost:8100/health >/dev/null && { up=1; break; }; kill -0 $spid 2>/dev/null || break; sleep 10; done
  if [ $up = 0 ]; then log "$cfg server FAILED (see $OUT/server_$cfg.log)"; kill $spid 2>/dev/null; wait $spid 2>/dev/null; continue; fi
  log "$cfg server up"
  for c in 1 8 32 128; do
    n=$(( c == 1 ? 40 : c == 8 ? 160 : 400 ))
    ~/vllm-venv/bin/vllm bench serve --backend openai --base-url http://localhost:8100 --model llama70b \
      --tokenizer $M --dataset-name custom --dataset-path ~/bench_prompts.jsonl --skip-chat-template --custom-output-len -1 \
      --ignore-eos --num-prompts $n --max-concurrency $c --request-rate inf --disable-tqdm \
      --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,99 \
      --save-result --result-dir $OUT --result-filename ${cfg}_c$c.json > $OUT/bench_${cfg}_c$c.log 2>&1
    log "$cfg c=$c exit $?"
  done
  if [ $cfg = tp4_fp8 ]; then
    $P -m training.qlora_financial.official_eval --url http://localhost:8100 --model llama70b \
      --out-dir $OUT/exams_fp8/official > ~/exams/official_llama70b_v3_fp8.log 2>&1
    log "$cfg exams exit $?"
  fi
  curl -s localhost:8100/metrics | grep -E "^vllm:spec_decode" > $OUT/spec_metrics_$cfg.txt
  kill $spid; wait $spid 2>/dev/null; sleep 15
  log "$cfg done"
done
log "bench batch done: $*"
