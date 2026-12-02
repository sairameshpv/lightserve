#!/usr/bin/env bash
# Stop the last vLLM servers once both all-weights exams are logged (night.sh's final wait never returns otherwise).
until [ "$(grep -cE 'exams full_(control|reader) exit' ~/exams/night.txt)" -ge 2 ]; do sleep 30; done
sleep 5
kill $(pgrep -f '^/home/ubuntu/vllm-venv/bin/python /home/ubuntu/vllm-venv/bin/vllm serve') 2>/dev/null
echo "$(date -u +%H:%M:%S) watchdog stopped the servers" >> ~/exams/night.txt
