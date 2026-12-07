#!/usr/bin/env bash
# One-shot setup on the GPU instance (Ubuntu Deep Learning AMI, g6.xlarge / L4).
#   bash scripts/setup_instance.sh
# Then:  tmux new -s bench   ->   source .venv/bin/activate && bash scripts/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"

echo "=== GPU"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

echo "=== venv + packages (vllm takes a few minutes)"
python3 -m venv .venv
source .venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt
python -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())"

echo "=== model pre-download (${MODEL}, ~15GB) so the first server start is not a download"
hf download "${MODEL}" --exclude "*.pth" --exclude "original/*" >/dev/null
echo "model cached"

echo "=== flag check"
vllm serve --help=all 2>/dev/null | grep -E -- "--enable-prefix-caching|--enable-prompt-tokens-details" || \
  echo "WARN: expected flags not found in help; check before running"

mkdir -p results
echo "ready. next:  tmux new -s bench   then   source .venv/bin/activate && bash scripts/run_all.sh"
