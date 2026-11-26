#!/bin/bash
# Script to run only Llama 3 experiment with HF Token

# Ensure we are in the right directory
cd "$(dirname "$0")"

# Set HF Token (read from your environment; never hardcode it here)
if [ -z "$HF_TOKEN" ]; then
    echo "⚠️  WARNING: HF_TOKEN is not set."
    echo "Gated models (e.g. Llama 3) will fail to download."
    echo "Export it with: export HF_TOKEN='your_token'"
fi

# Fix for MPS OOM error
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0

echo "🚀 Starting Llama 3 Experiment (GSM8K)..."
echo "Config: configs/hero_llama3_gsm8k.yaml"

python3 -m amc.cli run --config configs/hero_llama3_gsm8k.yaml --epochs 1 --save_dir outputs/hero_llama3_gsm8k

echo "✅ Llama 3 Experiment Completed!"
