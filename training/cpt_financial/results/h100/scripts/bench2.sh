#!/usr/bin/env bash
# Serving study rerun with prefix caching off, on GPUs 4-7 once RL v2's exams and the forgetting check are done.
until grep -q "rl2 done" ~/exams/rl2.txt 2>/dev/null && grep -q "forget done" ~/exams/forget.txt 2>/dev/null; do sleep 60; done
echo "$(date -u +%H:%M:%S) rerun without prefix caching on GPUs 4-7" >> ~/exams/bench.txt
GPUS="4 5 6 7" OUT=~/bench70b_nocache ~/serve_bench.sh tp4_bf16 tp4_fp8 tp2_fp8 tp4_bf16_spec
