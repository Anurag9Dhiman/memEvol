#!/bin/bash
# Quick script to check experiment progress

BASE_OUTPUT_DIR="outputs"
PROGRESS_FILE="experiment_logs/progress.txt"

if [ ! -f "$PROGRESS_FILE" ]; then
    echo "No progress file found. Run experiments first."
    exit 1
fi

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "EXPERIMENT PROGRESS"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

# Count experiments
total=0
completed=0
in_progress=0
failed=0

for exp_dir in "$BASE_OUTPUT_DIR"/*/seed*; do
    if [ -d "$exp_dir" ]; then
        total=$((total + 1))
        if [ -f "$exp_dir/checkpoint.pt" ] && [ -f "$exp_dir/metrics.csv" ]; then
            completed=$((completed + 1))
        elif [ -f "$exp_dir/metrics.csv" ]; then
            in_progress=$((in_progress + 1))
        fi
    fi
done

echo "Total experiment directories: $total"
echo "✅ Completed: $completed"
echo "⏳ In Progress: $in_progress"
echo "❌ Failed/Not Started: $((total - completed - in_progress))"
echo ""

# Show recent progress
if [ -f "$PROGRESS_FILE" ]; then
    echo "Recent activity:"
    tail -20 "$PROGRESS_FILE" | head -10
    echo ""
fi

# Show failed experiments
if [ -f "experiment_logs/errors.log" ] && [ -s "experiment_logs/errors.log" ]; then
    echo "Failed experiments:"
    cat "experiment_logs/errors.log"
    echo ""
fi

