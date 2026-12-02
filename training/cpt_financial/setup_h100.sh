#!/usr/bin/env bash
# Runs ON the H100 machine (not the Mac), once, right after it is created. Everything downloads
# straight from the internet to the machine's 1 TB disk; nothing passes through the Mac.
# Before it: the code is copied over (rsync) and the Hugging Face token is put in ~/hf_token.env
# (HF_TOKEN=...). Usage: bash ~/lightserve/training/cpt_financial/setup_h100.sh
set -euo pipefail
cd ~
[ -s ~/hf_token.env ] || { echo "missing ~/hf_token.env"; exit 1; }
set -a; . ~/hf_token.env; set +a

curl -LsSf https://astral.sh/uv/install.sh | sh         # fast pip replacement
export PATH="$HOME/.local/bin:$PATH"
# Python's C headers: Triton (Liger's GPU code) compiles a small helper on first use and needs them.
sudo apt-get update -q && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q python3.12-dev
uv venv --python 3.12 ~/venv
# PyTorch built for CUDA 12.8 runs on the machine's newer CUDA 13 driver (drivers are backward compatible).
uv pip install --python ~/venv/bin/python torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python ~/venv/bin/python transformers accelerate datasets peft trl liger-kernel \
  mlflow numpy scipy huggingface_hub hf_transfer pytest "kernels==0.18.2" bitsandbytes  # bitsandbytes: 4-bit 70B; scipy: TAT-QA scorer; kernels: FlashAttention-2 for train.py --flash-attn (transformers wants <0.19)
# The exams' server, in its own environment (it brings its own PyTorch).
uv venv --python 3.12 ~/vllm-venv && uv pip install --python ~/vllm-venv/bin/python vllm

# The base model, ~16 GB (8 bf16 weight files), into ~/models.
HF_HUB_ENABLE_HF_TRANSFER=1 ~/venv/bin/hf download meta-llama/Meta-Llama-3-8B \
  --exclude "original/*" --local-dir ~/models/Meta-Llama-3-8B

~/venv/bin/python -c "import torch; print('torch', torch.__version__, 'GPUs', torch.cuda.device_count(), torch.cuda.get_device_name(0))"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
df -h ~ | tail -1
