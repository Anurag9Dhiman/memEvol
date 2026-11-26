# AMC Experimental Framework

This document describes the experimental framework for Adaptive Memory Compression (AMC) with full reproducibility support.

## Quick Start

### 1. Setup Environment

```bash
# Activate virtual environment
source amc_env/bin/activate

# Install package in editable mode
pip install -e .

# Install dependencies
pip install -r requirements.txt
```

### 2. Download and Preprocess Datasets

```bash
# Download all datasets
amc datasets --dataset all --data_dir data --seed 0

# Or download individually
amc datasets --dataset gsm8k --data_dir data
amc datasets --dataset hotpotqa --data_dir data
amc datasets --dataset erm --data_dir data --n 20000 --overlap 0.3

# Create sample datasets for quick testing
amc datasets --dataset sample --data_dir data
```

### 3. Run Experiments

#### Quick Development Run

```bash
# Quick dev run (uses sample data, CPU, fast settings)
amc run --config configs/amc_dev.yaml --seed 0 --epochs 1 --save_dir outputs/dev_amc_seed0
```

#### Full Experiment

```bash
# Full AMC experiment
amc run --config configs/amc_full.yaml --seed 0 --epochs 20 --save_dir outputs/amc_full_seed0
```

#### Ablation Studies

```bash
# No compression
amc run --config configs/no_compression.yaml --seed 0 --epochs 20 --save_dir outputs/no_comp_seed0

# No priority
amc run --config configs/no_priority.yaml --seed 0 --epochs 20 --save_dir outputs/no_prio_seed0

# No entropy regularization
amc run --config configs/no_entropy.yaml --seed 0 --epochs 20 --save_dir outputs/no_entropy_seed0

# High entropy
amc run --config configs/high_entropy.yaml --seed 0 --epochs 20 --save_dir outputs/high_entropy_seed0
```

### 4. Evaluate Checkpoints

```bash
# Evaluate a checkpoint
amc eval --checkpoint outputs/amc_full_seed0/checkpoint.pt --dataset data/gsm8k_test.jsonl --out_dir outputs/amc_full_seed0/eval
```

## Experiment Matrix

The full experiment matrix consists of 2×2×3 = 12 configurations:

- **Compression**: {on, off}
- **Priority Control**: {on, off}
- **Entropy Regularizer**: {λ=0.0, λ=0.1, λ=0.5}

Config files are named: `comp_{yes|no}_prio_{yes|no}_lambda{0.0|0.1|0.5}.yaml`

### Running Full Matrix

```bash
# Run all 12 experiments with 3 seeds each (36 total runs)
for seed in 0 1 2; do
  for config in configs/comp_*.yaml; do
    exp_name=$(basename $config .yaml)
    amc run --config $config --seed $seed --epochs 20 --save_dir outputs/$exp_name/seed$seed
  done
done
```

## Metrics

The framework tracks the following metrics:

1. **Reasoning Accuracy (Acc)**: Exact-match or normalized-match for QA; numeric equality for GSM8K
2. **Memory Efficiency (Eff)**: `|patterns| / (|cases| + |patterns|)`. Lower means less compression
3. **Retrieval Entropy (H)**: Shannon entropy of retrieval distribution over top-N items
4. **Stability (S)**: Moving-window standard deviation of per-episode accuracy (500-episode windows)
5. **Utility Calibration**: Correlation between U_i and empirical marginal gain

Metrics are logged every 100 episodes and saved to:
- `outputs/{exp_name}/seed{S}/metrics.jsonl` (time-series)
- `outputs/{exp_name}/seed{S}/metrics.csv` (CSV format)

## Checkpoints

Checkpoints are saved every 1000 episodes and include:
- Model state
- AMC memory dump
- Config file
- Seed
- Git commit hash and diff
- Environment (pip freeze)

Checkpoint structure:
```
outputs/{exp_name}/seed{S}/
├── config.yaml
├── seed.txt
├── git_info.txt
├── pip_freeze.txt
├── metrics.jsonl
├── metrics.csv
├── checkpoint.pt
├── checkpoint_ep1000.pt
├── checkpoint_ep2000.pt
└── memory.json
```

## Statistical Testing

For each metric, run 3 seeds and report mean ± std. Use paired t-test between AMC and each baseline on accuracy over seeds (α=0.05). For multiple comparisons (12 experiments), control FDR using Benjamini-Hochberg.

Example analysis script:
```python
from amc.eval import statistical_test, fdr_correction
import pandas as pd

# Load results from multiple seeds
results = []
for seed in [0, 1, 2]:
    df = pd.read_csv(f"outputs/amc_full_seed{seed}/metrics.csv")
    results.append(df["accuracy"].iloc[-1])

# Statistical test
test_result = statistical_test(results, baseline_results)
print(f"p-value: {test_result['p_value']}")
```

## Datasets

### GSM8K (Math Reasoning)
- **Source**: OpenAI Grade School Math
- **Splits**: train/val/test
- **Quick experiments**: 2k train / 500 val / 1k test (random sample)
- **Format**: JSONL with `{"id":..., "input": "...", "target": "..."}`

### HotpotQA (Multi-hop QA)
- **Source**: HotpotQA dataset
- **Splits**: train/test (validation set used as test)
- **Quick experiments**: 5k sampled training episodes
- **Format**: JSONL with flattened supporting facts in context

### Synthetic ERM (Episodic Reasoning Memory)
- **Generated**: Deterministic synthetic dataset
- **Parameters**: `--seed 0, --n=20000, --overlap=0.3`
- **Format**: JSONL with `{"id":..., "input": "...", "target": "..."}`

## Configuration Files

All configs are YAML files in `configs/`:

- `amc_full.yaml`: Full AMC with all components
- `amc_dev.yaml`: Development config (fast, small data)
- `ci_quick.yaml`: CI smoke test config
- `no_compression.yaml`: Ablation - compression disabled
- `no_priority.yaml`: Ablation - priority disabled
- `no_entropy.yaml`: Ablation - entropy disabled
- `high_entropy.yaml`: Ablation - high entropy regularization
- `comp_{yes|no}_prio_{yes|no}_lambda{0.0|0.1|0.5}.yaml`: Full experiment matrix (12 configs)

## Hyperparameters (Defaults)

- **Embedding model**: `sentence-transformers/all-MiniLM-L6-v2`
- **Base LLM**: `EleutherAI/gpt-neo-1.3B` (small for dev; swap to larger for final runs)
- **Pattern compression**: Every 500 episodes, window size W=2000
- **Clustering**: HDBSCAN if available; fallback to MiniBatchKMeans with K=128
- **Priority update**: alpha=0.1, gamma=0.9
- **Priority weights**: λ1=1.0, λ2=1.0, λ3=1.0
- **Entropy regulator**: λ ∈ {0.0, 0.1, 0.5}
- **Retrieval budget**: top-K=10 candidates, final top-3 fused hints
- **Batch size**: 1 (online episodes)
- **Iterations**: 10k for final, 1k for dev/CI

## Reproducibility Checklist

For paper submission, ensure:

- [ ] Code + requirements.txt published
- [ ] Config files for every experiment published
- [ ] Random seeds + hardware listed
- [ ] Metrics and plotting scripts included
- [ ] Checkpoints and memory dumps published (or script to regenerate)

## Example End-to-End Pipeline

```bash
# 1. Setup
source amc_env/bin/activate
pip install -e .

# 2. Download datasets
amc datasets --dataset all --data_dir data --seed 0

# 3. Run quick dev experiment
amc run --config configs/amc_dev.yaml --seed 0 --epochs 1 --save_dir outputs/dev_amc_seed0

# 4. Run full experiment
amc run --config configs/amc_full.yaml --seed 0 --epochs 20 --save_dir outputs/amc_full_seed0

# 5. Evaluate
amc eval --checkpoint outputs/amc_full_seed0/checkpoint.pt --dataset data/gsm8k_test.jsonl --out_dir outputs/amc_full_seed0/eval
```

## Troubleshooting

### Out of Memory
- Use CPU mode: set `device: cpu` in config
- Reduce batch size or dataset size
- Use sample datasets for testing

### Slow Training
- Use `amc_dev.yaml` for faster iteration
- Reduce `compression_interval` and `compression_window`
- Use smaller embedding model

### Missing Dependencies
```bash
pip install -r requirements.txt
```

## File Structure

```
MemEVol/
├── amc/
│   ├── __init__.py
│   ├── cli.py              # CLI entry point
│   ├── run.py              # Experiment harness
│   ├── eval.py             # Metrics and evaluation
│   ├── datasets.py         # Dataset loading/preprocessing
│   ├── controller.py       # AMC controller
│   ├── config.py           # Config class
│   └── ...
├── configs/                 # YAML config files
├── data/                    # Dataset files
│   ├── sample/             # Sample datasets for CI
│   ├── gsm8k_*.jsonl
│   ├── hotpotqa_*.jsonl
│   └── erm.jsonl
├── outputs/                # Experiment results
│   └── {exp_name}/
│       └── seed{S}/
│           ├── config.yaml
│           ├── metrics.jsonl
│           ├── checkpoint.pt
│           └── ...
├── notebooks/              # Analysis notebooks
├── requirements.txt
└── setup.py
```

