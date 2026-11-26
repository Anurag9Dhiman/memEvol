# Quick Start: Running Full Experiment Matrix

## 🚀 Start Experiments (Recommended)

```bash
# 1. Prevent laptop from sleeping (optional, in separate terminal)
./prevent_sleep.sh

# 2. Start experiments in screen session (survives disconnections)
./run_with_screen.sh

# 3. Detach from screen: Press Ctrl+A, then D
#    (Experiments continue running in background)
```

## 📊 Check Progress Anytime

```bash
# Quick status
./check_progress.sh

# Reconnect to see live output
screen -r amc_experiments
```

## 🔄 Resume After Shutdown

If your laptop shuts down or you disconnect:

```bash
# Just run the script again - it automatically skips completed experiments
./run_with_screen.sh

# Or if screen session still exists
screen -r amc_experiments
```

## ✅ How It Works

- **Auto-resume**: Checks if experiments are complete before running
- **Progress tracking**: Logs everything to `experiment_logs/progress.txt`
- **Error handling**: Continues even if one experiment fails
- **Session persistence**: Screen keeps running even if you disconnect

## 📈 Expected Time

- **Per experiment**: 1-2 hours
- **Total (36 experiments)**: 36-72 hours
- **With interruptions**: Will complete eventually (auto-resumes)

## 🛠️ Troubleshooting

**Session already running?**
```bash
screen -r amc_experiments  # Attach
# Or: screen -S amc_experiments -X quit  # Kill and restart
```

**Check what's running?**
```bash
screen -list
./check_progress.sh
```

**View logs?**
```bash
tail -f experiment_logs/progress.txt
ls experiment_logs/*.log
```

## 📝 Files Created

- `experiment_logs/progress.txt` - All activity
- `experiment_logs/errors.log` - Failures
- `outputs/{exp_name}/seed{seed}/` - Results

See `EXPERIMENT_RUNNING_GUIDE.md` for detailed documentation.

