#!/bin/bash
# Script to re-run Llama 3 and Qwen experiments

# Ensure we are in the right directory
cd "$(dirname "$0")"

echo "🚀 Restarting Llama 3 and Qwen Experiments..."

# 1. Run Llama 3 (GSM8K)
echo "----------------------------------------------------------------"
echo "🦙 Running Llama 3 on GSM8K..."
echo "Config: configs/hero_llama3_gsm8k.yaml"
python3 -m amc.cli run --config configs/hero_llama3_gsm8k.yaml --epochs 1 --save_dir outputs/hero_llama3_gsm8k

# 2. Run Qwen (GSM8K)
echo "----------------------------------------------------------------"
echo "🤖 Running Qwen on GSM8K..."
echo "Config: configs/hero_qwen_gsm8k.yaml"
python3 -m amc.cli run --config configs/hero_qwen_gsm8k.yaml --epochs 1 --save_dir outputs/hero_qwen_gsm8k

echo "----------------------------------------------------------------"
echo "✅ Llama 3 and Qwen Experiments Completed!"
