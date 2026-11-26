# AMC Experimental Framework - Setup Summary

## ✅ Completed Components

### 1. Dataset Infrastructure (`amc/datasets.py`)
- ✅ GSM8K dataset download and preprocessing
- ✅ HotpotQA dataset download and preprocessing  
- ✅ Synthetic ERM dataset generation
- ✅ Sample dataset creation for CI/quick tests
- ✅ JSONL format with standardized structure

### 2. Experiment Harness (`amc/run.py`)
- ✅ YAML config loading
- ✅ Deterministic seeding
- ✅ Comprehensive logging (metrics.jsonl, metrics.csv)
- ✅ Checkpointing (every 1000 episodes)
- ✅ Reproducibility artifacts (config, seed, git info, environment)
- ✅ Priority update with TD-like learning
- ✅ Entropy regularization support
- ✅ Memory efficiency tracking

### 3. Evaluation & Metrics (`amc/eval.py`)
- ✅ Accuracy computation (numeric for GSM8K, exact match for others)
- ✅ Retrieval entropy computation
- ✅ Memory efficiency metrics
- ✅ Stability (moving window std)
- ✅ Learning curve plotting
- ✅ Statistical testing (paired t-test, FDR correction)
- ✅ Ablation result aggregation

### 4. CLI (`amc/cli.py`)
- ✅ `amc run` command with --config, --seed, --epochs, --save_dir
- ✅ `amc eval` command for checkpoint evaluation
- ✅ `amc datasets` command for dataset management
- ✅ Backward compatible with existing CLI

### 5. Configuration Files (`configs/`)
- ✅ `amc_full.yaml` - Full AMC configuration
- ✅ `amc_dev.yaml` - Development config (fast iteration)
- ✅ `ci_quick.yaml` - CI smoke test config
- ✅ Ablation configs: `no_compression.yaml`, `no_priority.yaml`, `no_entropy.yaml`, `high_entropy.yaml`
- ✅ Full experiment matrix: 12 configs (2×2×3) for compression × priority × entropy

### 6. Controller Updates (`amc/controller.py`)
- ✅ Configurable compression (enable/disable, interval, window)
- ✅ Priority-weighted retrieval
- ✅ Entropy regularization in retrieval
- ✅ HDBSCAN support with KMeans fallback
- ✅ Windowed compression

### 7. Documentation
- ✅ `README_EXPERIMENTS.md` - Comprehensive usage guide
- ✅ `notebooks/analysis.ipynb` - Analysis notebook template
- ✅ `run_experiment_matrix.sh` - Script to run full experiment matrix

### 8. Dependencies (`requirements.txt`)
- ✅ All required packages with version constraints
- ✅ PyYAML for config loading
- ✅ pandas, matplotlib, seaborn for analysis
- ✅ scipy for statistical testing

## 📊 Metrics Tracked

1. **Reasoning Accuracy**: Exact-match or numeric equality
2. **Memory Efficiency**: `|patterns| / (|cases| + |patterns|)`
3. **Retrieval Entropy**: Shannon entropy of retrieval distribution
4. **Stability**: Moving-window std of accuracy (500-episode windows)
5. **Utility Calibration**: (framework ready, computation in eval.py)

## 🧪 Experiment Matrix

**2 × 2 × 3 = 12 configurations:**
- Compression: {on, off}
- Priority: {on, off}  
- Entropy λ: {0.0, 0.1, 0.5}

**Total runs**: 12 configs × 3 seeds = 36 runs per dataset

## 📁 Directory Structure

```
MemEVol/
├── amc/
│   ├── datasets.py      # Dataset loading/preprocessing
│   ├── run.py           # Experiment harness
│   ├── eval.py          # Metrics & evaluation
│   ├── cli.py           # CLI commands
│   ├── controller.py    # AMC controller (updated)
│   └── ...
├── configs/             # YAML config files (12 experiment configs + ablations)
├── data/                # Dataset files
│   └── sample/          # Sample datasets for CI
├── outputs/             # Experiment results
│   └── {exp_name}/
│       └── seed{S}/
│           ├── config.yaml
│           ├── metrics.jsonl
│           ├── checkpoint.pt
│           └── ...
├── notebooks/           # Analysis notebooks
├── requirements.txt
└── README_EXPERIMENTS.md
```

## 🚀 Quick Start Commands

```bash
# Setup
source amc_env/bin/activate
pip install -e .
pip install -r requirements.txt

# Download datasets
amc datasets --dataset all --data_dir data --seed 0

# Quick dev run
amc run --config configs/amc_dev.yaml --seed 0 --epochs 1 --save_dir outputs/dev_amc_seed0

# Full experiment
amc run --config configs/amc_full.yaml --seed 0 --epochs 20 --save_dir outputs/amc_full_seed0

# Evaluate
amc eval --checkpoint outputs/amc_full_seed0/checkpoint.pt --dataset data/gsm8k_test.jsonl
```

## 🔧 Key Features

- **Reproducibility**: Seeds, configs, git info, environment snapshots
- **Modularity**: Easy ablation studies via config files
- **Scalability**: Supports CPU/GPU, configurable batch sizes
- **Monitoring**: Real-time metrics logging, checkpointing
- **Analysis**: Built-in plotting and statistical testing

## 📝 Next Steps

1. Run quick dev test: `amc run --config configs/amc_dev.yaml --seed 0 --epochs 1 --save_dir outputs/test`
2. Generate sample datasets: `amc datasets --dataset sample`
3. Run full experiment matrix: `./run_experiment_matrix.sh`
4. Analyze results: Use `notebooks/analysis.ipynb`

## ⚠️ Notes

- Default model is `EleutherAI/gpt-neo-1.3B` (small for dev). Swap to larger models for final runs.
- HDBSCAN is optional; falls back to KMeans if not installed.
- For CPU-only runs, set `device: cpu` in config and reduce batch sizes.
- Sample datasets are in `data/sample/` for quick CI tests.

