#!/bin/bash
# Script to run only Qwen 2.5 experiment

# Ensure we are in the right directory
cd "$(dirname "$0")"

# Fix for MPS OOM error
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0

echo "🚀 Starting Qwen 2.5 Experiment (GSM8K)..."
echo "Config: configs/hero_qwen_gsm8k.yaml"

python3 -m amc.cli run --config configs/hero_qwen_gsm8k.yaml --epochs 1 --save_dir outputs/hero_qwen_gsm8k

echo "✅ Qwen 2.5 Experiment Completed!"
