#!/usr/bin/env bash
# 10 updates each: speed with FlashAttention, and the same loss as without it?
cd ~/lightserve
set -a; . ~/hf_token.env; set +a
P=~/venv/bin/python
COMMON="--model $HOME/models/mix50 --data-dir training/qlora_financial/data/v3 --output-dir $HOME/sft_speed \
  --chat-template-from meta-llama/Meta-Llama-3-8B-Instruct --bf16-base --bf16-adapters --ckpt-skip-layers 7 --max-steps 10"
KD="--teacher $HOME/teacher70b --kd-weight 0.5"
CUDA_VISIBLE_DEVICES=0 $P -m training.qlora_financial.train $COMMON --run-name old2 --liger --flash-attn > ~/speed_old2.log 2>&1 &
sleep 45
CUDA_VISIBLE_DEVICES=1 $P -m training.qlora_financial.train $COMMON --run-name kd_flash $KD --flash-attn > ~/speed_kd_flash.log 2>&1 &
sleep 45
CUDA_VISIBLE_DEVICES=2 $P -m training.qlora_financial.train $COMMON --run-name kd_sdpa $KD > ~/speed_kd_sdpa.log 2>&1 &
wait
for n in old2 kd_flash kd_sdpa; do
  echo "$n: $(tr '\r' '\n' < ~/speed_$n.log | grep -oE '10/10 \[[^]]*\]' | head -1) tracebacks=$(grep -c Traceback ~/speed_$n.log)"
  grep -oE "\{'loss'[^}]*\}" ~/speed_$n.log | head -1 | cut -c1-300
done
