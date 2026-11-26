# Running Full Experiment Matrix - Robust Guide

This guide explains how to run all 36 experiments (12 configs × 3 seeds) reliably, even if your laptop shuts down or you disconnect.

## Quick Start

### Option 1: Using Screen (Recommended for macOS/Linux)

```bash
# Start experiments in a screen session
./run_with_screen.sh

# Later, reconnect to see progress
screen -r amc_experiments

# To detach (without stopping): Press Ctrl+A, then D
```

### Option 2: Using Tmux (Alternative)

```bash
# Start experiments in a tmux session
./run_with_tmux.sh

# Later, reconnect to see progress
tmux attach -t amc_experiments

# To detach (without stopping): Press Ctrl+B, then D
```

### Option 3: Direct Run (if you'll keep terminal open)

```bash
# Run directly (will stop if terminal closes)
./run_experiment_matrix_robust.sh
```

## Features

### ✅ Resume Capability
- **Automatically skips completed experiments** - if you restart, it won't re-run finished ones
- **Checks for final checkpoint** - verifies experiments are truly complete
- **Progress tracking** - logs all activity to `experiment_logs/progress.txt`

### ✅ Error Handling
- **Continues on errors** - one failed experiment won't stop the whole run
- **Error logging** - all failures logged to `experiment_logs/errors.log`
- **Timeout protection** - each experiment has 24-hour timeout (prevents hanging)

### ✅ Progress Monitoring
```bash
# Check progress anytime
./check_progress.sh

# Or manually check
tail -f experiment_logs/progress.txt
```

## How It Works

1. **Before each experiment**: Checks if `outputs/{exp_name}/seed{seed}/checkpoint.pt` exists
2. **If complete**: Skips and moves to next
3. **If incomplete**: Runs the experiment
4. **After completion**: Verifies final checkpoint exists
5. **On restart**: Automatically resumes from where it left off

## Handling Interruptions

### Laptop Shuts Down
1. **Before shutdown**: Experiments save checkpoints every 1000 episodes
2. **After restart**: Just run the script again - it will skip completed ones
3. **Partial experiments**: Will be re-run (but checkpoints are saved, so minimal loss)

### Terminal Disconnects
- **Using screen/tmux**: Just reconnect - experiments continue running
- **Direct run**: Will stop, but you can restart and it will resume

### Network Issues
- Experiments run locally, so network issues don't affect them
- Only affects if you're SSH'd in (use screen/tmux in that case)

## Monitoring Progress

### Real-time Monitoring
```bash
# Attach to screen session
screen -r amc_experiments

# Or tmux
tmux attach -t amc_experiments

# Watch progress file
tail -f experiment_logs/progress.txt
```

### Check Status
```bash
# Quick status check
./check_progress.sh

# View recent activity
tail -20 experiment_logs/progress.txt

# Check for errors
cat experiment_logs/errors.log
```

### View Individual Experiment Logs
```bash
# Each experiment has its own log
ls experiment_logs/*.log

# View specific experiment
tail -f experiment_logs/comp_yes_prio_yes_lambda0.1_seed0.log
```

## Expected Timeline

- **Per experiment**: ~1-2 hours (20 epochs × 500 episodes)
- **Total time**: ~36-72 hours (depending on hardware)
- **With interruptions**: May take longer, but will complete eventually

## Troubleshooting

### Session Already Exists
```bash
# For screen
screen -r amc_experiments  # Attach
# Or kill: screen -S amc_experiments -X quit

# For tmux
tmux attach -t amc_experiments  # Attach
# Or kill: tmux kill-session -t amc_experiments
```

### Experiment Stuck
- Check logs: `tail -f experiment_logs/{exp_name}_seed{seed}.log`
- Kill specific process if needed
- Script will continue with next experiment

### Disk Space
- Each experiment: ~10-50 MB
- Total: ~500 MB - 2 GB
- Monitor with: `du -sh outputs/`

### Memory Issues
- Experiments run on CPU by default (configurable)
- If OOM: Reduce batch size or use smaller dataset

## Best Practices

1. **Start with screen/tmux** - allows disconnection
2. **Check progress regularly** - `./check_progress.sh`
3. **Monitor disk space** - ensure enough free space
4. **Keep laptop plugged in** - prevent battery shutdown
5. **Disable sleep** - `caffeinate -i` (macOS) or `systemctl mask sleep.target` (Linux)

## macOS Specific: Prevent Sleep

```bash
# Prevent sleep while running (until you cancel with Ctrl+C)
caffeinate -i

# Or run in background
caffeinate -i &
```

## After Completion

Once all experiments complete:

```bash
# Generate final analysis
python3 -c "
from amc.eval import aggregate_results
import pandas as pd
df = aggregate_results('outputs', 'accuracy')
print(df.to_string())
df.to_csv('final_results.csv', index=False)
"

# Plot learning curves
# (see notebooks/analysis.ipynb)
```

## Files Created

- `experiment_logs/progress.txt` - All experiment activity
- `experiment_logs/errors.log` - Failed experiments
- `experiment_logs/*.log` - Individual experiment logs
- `outputs/{exp_name}/seed{seed}/` - Experiment results

