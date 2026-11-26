#!/bin/bash
# Robust experiment matrix runner with resume capability
# Handles interruptions, laptop shutdowns, and session disconnections

# Don't use set -e - we want to continue on errors
set +e

# Configuration
EPOCHS=20
SEEDS=(0 1 2)
BASE_OUTPUT_DIR="outputs"
LOG_DIR="experiment_logs"
PROGRESS_FILE="$LOG_DIR/progress.txt"
ERROR_LOG="$LOG_DIR/errors.log"

# Create directories
mkdir -p "$BASE_OUTPUT_DIR" "$LOG_DIR"

# Initialize progress tracking
if [ ! -f "$PROGRESS_FILE" ]; then
    touch "$PROGRESS_FILE"
fi

# Function to check if experiment is complete
is_experiment_complete() {
    local exp_dir="$1"
    local expected_episodes=$((EPOCHS * 500))  # Assuming 500 episodes per epoch
    
    # Check if final checkpoint exists
    if [ -f "$exp_dir/checkpoint.pt" ]; then
        # Check if metrics file exists and has enough entries
        if [ -f "$exp_dir/metrics.csv" ]; then
            local last_episode=$(tail -1 "$exp_dir/metrics.csv" | cut -d',' -f1)
            if [ -n "$last_episode" ] && [ "$last_episode" -ge $((expected_episodes - 100)) ]; then
                return 0  # Complete
            fi
        fi
    fi
    return 1  # Not complete
}

# Function to log progress
log_progress() {
    local status="$1"
    local exp_name="$2"
    local seed="$3"
    local timestamp=$(date '+%Y-%m-%d %H:%M:%S')
    echo "[$timestamp] $status: $exp_name (seed $seed)" >> "$PROGRESS_FILE"
}

# Function to run single experiment with error handling
run_experiment() {
    local config="$1"
    local seed="$2"
    local exp_name=$(basename "$config" .yaml)
    local output_dir="$BASE_OUTPUT_DIR/$exp_name/seed$seed"
    
    # Check if already complete
    if is_experiment_complete "$output_dir"; then
        log_progress "SKIP" "$exp_name" "$seed"
        echo "  ⏭️  Already complete: $exp_name (seed $seed)"
        return 0
    fi
    
    log_progress "START" "$exp_name" "$seed"
    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "Running: $exp_name (seed $seed)"
    echo "  Config: $config"
    echo "  Output: $output_dir"
    echo "  Started: $(date)"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    
    # Run experiment with error handling
    # Note: timeout command not available on macOS by default, removed for compatibility
    if python3 -m amc.cli run \
        --config "$config" \
        --seed "$seed" \
        --epochs "$EPOCHS" \
        --save_dir "$output_dir" 2>&1 | tee "$LOG_DIR/${exp_name}_seed${seed}.log"; then
        
        # Verify completion
        if is_experiment_complete "$output_dir"; then
            log_progress "COMPLETE" "$exp_name" "$seed"
            echo "  ✅ Completed: $exp_name (seed $seed)"
            return 0
        else
            log_progress "INCOMPLETE" "$exp_name" "$seed"
            echo "  ⚠️  Incomplete: $exp_name (seed $seed) - may resume later"
            return 1
        fi
    else
        local exit_code=$?
        log_progress "ERROR" "$exp_name" "$seed"
        echo "  ❌ Failed: $exp_name (seed $seed) (exit code: $exit_code)" | tee -a "$ERROR_LOG"
        return $exit_code
    fi
}

# Function to show progress summary
show_progress() {
    local total=0
    local completed=0
    local skipped=0
    local failed=0
    
    for local_seed in "${SEEDS[@]}"; do
        for local_config in configs/comp_*.yaml; do
            if [ ! -f "$local_config" ]; then
                continue
            fi
            total=$((total + 1))
            exp_name=$(basename "$local_config" .yaml)
            output_dir="$BASE_OUTPUT_DIR/$exp_name/seed$local_seed"
            
            if is_experiment_complete "$output_dir"; then
                completed=$((completed + 1))
            elif grep -q "SKIP.*$exp_name.*seed $local_seed" "$PROGRESS_FILE" 2>/dev/null; then
                skipped=$((skipped + 1))
            elif grep -q "ERROR.*$exp_name.*seed $local_seed" "$PROGRESS_FILE" 2>/dev/null; then
                failed=$((failed + 1))
            fi
        done
    done
    
    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "PROGRESS SUMMARY"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "  Total experiments: $total"
    echo "  ✅ Completed: $completed"
    echo "  ⏭️  Skipped: $skipped"
    echo "  ❌ Failed: $failed"
    echo "  ⏳ Remaining: $((total - completed - skipped))"
    echo "  Progress: $(( (completed * 100) / total ))%"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo ""
}

# Main execution
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "AMC EXPERIMENT MATRIX RUNNER"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Configuration:"
echo "  Epochs per experiment: $EPOCHS"
echo "  Seeds: ${SEEDS[@]}"
echo "  Total experiments: $(( ${#SEEDS[@]} * $(ls configs/comp_*.yaml 2>/dev/null | wc -l) ))"
echo "  Output directory: $BASE_OUTPUT_DIR"
echo "  Progress log: $PROGRESS_FILE"
echo "  Error log: $ERROR_LOG"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

# Show initial progress
show_progress

# Run experiments
for seed in "${SEEDS[@]}"; do
    echo ""
    echo "════════════════════════════════════════════════════════════════════════════"
    echo "SEED $seed"
    echo "════════════════════════════════════════════════════════════════════════════"
    
    for config in configs/comp_*.yaml; do
        if [ ! -f "$config" ]; then
            continue
        fi
        
        # Run with error handling (continue on error)
        if ! run_experiment "$config" "$seed"; then
            # Log error but continue
            echo "  Continuing despite error..."
        fi
        
        # Show progress after each experiment
        show_progress
        
        # Small delay to avoid overwhelming system
        sleep 2
    done
done

# Final summary
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "EXPERIMENT MATRIX COMPLETE"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
show_progress

if [ -f "$ERROR_LOG" ] && [ -s "$ERROR_LOG" ]; then
    echo ""
    echo "⚠️  Some experiments failed. Check $ERROR_LOG for details."
fi

echo ""
echo "Results saved in: $BASE_OUTPUT_DIR/"
echo "Progress log: $PROGRESS_FILE"
echo ""

