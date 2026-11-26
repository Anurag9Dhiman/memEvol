#!/bin/bash
# Script to run Hero Experiments for MemEVol

# Ensure we are in the right directory
cd "$(dirname "$0")"

# Check for caffeinate
if ! pgrep -x "caffeinate" > /dev/null; then
    echo "⚠️  WARNING: 'caffeinate' is not running!"
    echo "Your Mac might sleep and pause the experiments."
    echo "Run './prevent_sleep.sh' in a separate tab."
fi

# Check for Google API Key
if [ -z "$GOOGLE_API_KEY" ]; then
    echo "⚠️  WARNING: GOOGLE_API_KEY is not set."
    echo "Gemini experiments will fail."
    echo "Export it with: export GOOGLE_API_KEY='your_key'"
fi

echo "🚀 Starting Hero Experiments..."
echo "This will take a significant amount of time."

# 1. Prepare Datasets
echo "📦 Preparing datasets..."
python3 -m amc.cli datasets --dataset gsm8k
python3 -m amc.cli datasets --dataset hotpotqa

# 2. Run Llama 3 (GSM8K)
echo "----------------------------------------------------------------"
echo "🦙 Running Llama 3 on GSM8K..."
echo "Config: configs/hero_llama3_gsm8k.yaml"
python3 -m amc.cli run --config configs/hero_llama3_gsm8k.yaml --epochs 1 --save_dir outputs/hero_llama3_gsm8k

# 3. Run Qwen (GSM8K)
echo "----------------------------------------------------------------"
echo "🤖 Running Qwen on GSM8K..."
echo "Config: configs/hero_qwen_gsm8k.yaml"
python3 -m amc.cli run --config configs/hero_qwen_gsm8k.yaml --epochs 1 --save_dir outputs/hero_qwen_gsm8k

# 4. Run Gemini (HotpotQA)
echo "----------------------------------------------------------------"
echo "✨ Running Gemini on HotpotQA..."
echo "Config: configs/hero_gemini_hotpotqa.yaml"
python3 -m amc.cli run --config configs/hero_gemini_hotpotqa.yaml --epochs 1 --save_dir outputs/hero_gemini_hotpotqa

echo "----------------------------------------------------------------"
echo "✅ All Hero Experiments Completed!"
