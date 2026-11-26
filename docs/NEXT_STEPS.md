# Next Steps - AMC Experimental Framework

## ✅ Current Status
- ✅ Framework code is complete
- ✅ Config files created
- ✅ Datasets downloaded (GSM8K, HotpotQA, ERM)
- ⏳ Ready to run experiments

## Step 1: Install Dependencies

Make sure you have all required packages:

```bash
# Activate your virtual environment
source venv/bin/activate  # or: source amc_env/bin/activate

# Install/update dependencies
pip install -r requirements.txt

# Verify installation
python -c "import torch, transformers, datasets; print('✓ All dependencies installed')"
```

## Step 2: Quick Test Run

Run a quick development test to verify everything works:

```bash
# Generate sample datasets if not already done
amc datasets --dataset sample --data_dir data

# Run a quick dev experiment (fast, uses sample data)
amc run --config configs/amc_dev.yaml --seed 0 --epochs 1 --save_dir outputs/test_run
```

This should complete in a few minutes and verify:
- ✅ Config loading works
- ✅ Dataset loading works
- ✅ AMC controller initializes
- ✅ Metrics logging works
- ✅ Checkpointing works

## Step 3: Run Your First Real Experiment

Once the test works, run a small real experiment:

```bash
# Run on ERM dataset (synthetic, fast)
amc run --config configs/amc_full.yaml --seed 0 --epochs 3 --save_dir outputs/erm_amc_seed0
```

Or run on GSM8K (math reasoning):

```bash
# First, make sure you have GSM8K data
# Then update config to use gsm8k, or create a gsm8k config
amc run --config configs/amc_full.yaml --seed 0 --epochs 3 --save_dir outputs/gsm8k_amc_seed0
```

## Step 4: Check Results

After an experiment completes, check the results:

```bash
# View metrics
cat outputs/erm_amc_seed0/metrics.csv | tail -20

# Or load in Python
python -c "
import pandas as pd
df = pd.read_csv('outputs/erm_amc_seed0/metrics.csv')
print(df.tail())
print(f'\nFinal accuracy: {df[\"accuracy\"].iloc[-1]:.4f}')
"
```

## Step 5: Run Ablation Studies

Test individual components:

```bash
# No compression
amc run --config configs/no_compression.yaml --seed 0 --epochs 3 --save_dir outputs/no_comp_seed0

# No priority
amc run --config configs/no_priority.yaml --seed 0 --epochs 3 --save_dir outputs/no_prio_seed0

# No entropy
amc run --config configs/no_entropy.yaml --seed 0 --epochs 3 --save_dir outputs/no_entropy_seed0
```

## Step 6: Run Full Experiment Matrix

For the complete 2×2×3 experiment matrix (12 configs × 3 seeds = 36 runs):

```bash
# Option 1: Use the provided script
./run_experiment_matrix.sh

# Option 2: Run manually (example for one config)
for seed in 0 1 2; do
  amc run --config configs/comp_yes_prio_yes_lambda0.1.yaml \
         --seed $seed \
         --epochs 20 \
         --save_dir outputs/comp_yes_prio_yes_lambda0.1/seed$seed
done
```

## Step 7: Analyze Results

Use the analysis notebook:

```bash
# Open Jupyter
jupyter notebook notebooks/analysis.ipynb

# Or use the eval command
amc eval --checkpoint outputs/erm_amc_seed0/checkpoint.pt \
         --dataset data/erm.jsonl \
         --out_dir outputs/erm_amc_seed0/eval
```

## Step 8: Generate Plots

```python
# In Python or notebook
from amc.eval import plot_learning_curve, load_metrics_log
from pathlib import Path

# Plot learning curves
metrics_files = [
    "outputs/erm_amc_seed0/metrics.jsonl",
    "outputs/no_comp_seed0/metrics.jsonl"
]
plot_learning_curve(metrics_files, "plots", ["AMC Full", "No Compression"])
```

## Recommended Workflow

1. **Quick validation** (5 min):
   ```bash
   amc run --config configs/ci_quick.yaml --seed 0 --epochs 1 --save_dir outputs/ci_test
   ```

2. **Small experiment** (30 min - 1 hour):
   ```bash
   amc run --config configs/amc_dev.yaml --seed 0 --epochs 5 --save_dir outputs/dev_exp
   ```

3. **Single full experiment** (few hours):
   ```bash
   amc run --config configs/amc_full.yaml --seed 0 --epochs 20 --save_dir outputs/amc_full_seed0
   ```

4. **Multiple seeds** (for statistical significance):
   ```bash
   for seed in 0 1 2; do
     amc run --config configs/amc_full.yaml --seed $seed --epochs 20 \
            --save_dir outputs/amc_full_seed$seed
   done
   ```

5. **Full ablation suite** (days/weeks):
   - Run all 12 experiment configs
   - Run each with 3 seeds
   - Aggregate and analyze results

## Troubleshooting

### Out of Memory
- Use CPU: set `device: cpu` in config
- Reduce dataset size: use `data/sample/`
- Reduce batch size or compression window

### Slow Training
- Use `amc_dev.yaml` for faster iteration
- Reduce `epochs` for testing
- Use smaller models

### Missing Checkpoints
- Checkpoints saved every 1000 episodes
- Final checkpoint saved at end
- Check `outputs/{exp_name}/seed{S}/` directory

## What Each Component Does

- **Compression**: Clusters cases into patterns to reduce memory
- **Priority**: Uses utility/recency/confidence to weight retrieval
- **Entropy**: Regularizes retrieval to encourage diversity
- **Metrics**: Tracks accuracy, efficiency, entropy, stability

## Next Actions

1. ✅ Install dependencies: `pip install -r requirements.txt`
2. ✅ Run quick test: `amc run --config configs/ci_quick.yaml --seed 0 --epochs 1 --save_dir outputs/test`
3. ✅ Verify it works, then run your first real experiment
4. ✅ Analyze results and iterate

Good luck with your experiments! 🚀

