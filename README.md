# MemEVol

**Adaptive Memory Compression (AMC) for LLM agents.**

MemEVol is a research framework for studying how an agent's episodic memory
should grow, compress, and be prioritized over a long run of tasks. Instead of
letting an experience buffer grow without bound, AMC periodically clusters
stored episodes into reusable patterns and maintains a learned priority over
what to keep and what to retrieve.

The repository contains the `amc` package, the experiment configurations used
in the study, the datasets, and the raw outputs and figures from the runs.

## How it works

An episode is stored as a `MemoryItem` — content, reasoning trace, embedding,
and provenance, plus running statistics (usage count, success count, recency,
confidence, utility). Three mechanisms act on that store:

- **Compression** (`amc/controller.py`) — every `compression_interval` episodes,
  recent memory is clustered (HDBSCAN or k-means) and near-duplicate episodes
  above `pattern_similarity_threshold` collapse into pattern items. This is what
  bounds memory growth.
- **Priority control** — each item carries a score combining utility, recency,
  and confidence (weights `lambda1`, `lambda2`, `lambda3`), decayed over time by
  `decay_alpha` and updated from task outcomes with `priority_alpha` / `priority_gamma`.
- **Retrieval** (`amc/fusion.py`) — a two-stage retrieve: `retrieval_k` candidates
  by embedding similarity, narrowed to `retrieval_final_k` for the prompt, with
  optional entropy regularization (`entropy_lambda`) to discourage collapse onto
  a few items.

Embeddings default to `all-MiniLM-L6-v2`. The task model is pluggable via
`model_provider`: local Hugging Face models (`hf`) or the Gemini API (`gemini`).

## Install

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Credentials are read from the environment — never commit them:

```bash
export HF_TOKEN='...'        # for gated models such as Llama 3
export GOOGLE_API_KEY='...'  # for model_provider: gemini
```

## Usage

The entry point is `python3 -m amc.cli`, with three subcommands.

```bash
# Fetch and preprocess datasets (gsm8k | hotpotqa | erm | all | sample)
python3 -m amc.cli datasets --dataset all --data_dir data

# Run an experiment
python3 -m amc.cli run \
    --config configs/hero_gemini_hotpotqa.yaml \
    --save_dir outputs/hero_gemini_hotpotqa \
    --epochs 1 --seed 0

# Evaluate a saved checkpoint
python3 -m amc.cli eval --checkpoint outputs/<run>/checkpoint.pt --out_dir outputs/<run>
```

Convenience wrappers: `run_hero.sh`, `run_qwen_only.sh`, `run_llama3_only.sh`,
`run_llama_qwen.sh`, and `run_experiment_matrix_robust.sh` for the full ablation
sweep. Analysis helpers are `analyze_results.py`, `analyze_hero.py`,
`generate_final_report.py`, and `verify_all.py`.

## Configuration

Experiments are declared as YAML in `configs/`; keys override the defaults in
`amc/config.py`.

```yaml
dataset: hotpotqa
split: test
lm_model: gemini-1.5-flash
model_provider: gemini
compression:
  enabled: true
  interval: 100
  cluster_method: kmeans
  k: 64
priority:
  enabled: true
  alpha: 0.1
  gamma: 0.9
retrieval:
  k: 5
  final_k: 3
entropy:
  lambda: 0.01
```

Two families are included:

- **Hero runs** on real benchmarks — `hero_gemini_hotpotqa`, `hero_qwen_gsm8k`,
  `hero_llama3_gsm8k`.
- **Ablations** — a `comp_{yes,no}_prio_{yes,no}_lambda{0.0,0.1,0.5}` grid
  crossing compression, priority control, and entropy weight, each over 3 seeds,
  plus single-factor configs (`no_compression`, `no_priority`, `no_entropy`,
  `high_entropy`, `cases_only`, `pattern_only`).

## Results

Current status, with the caveat below:

| Experiment | Status | Accuracy | Memory eff. | Episodes |
|---|---|---|---|---|
| `hero_gemini_hotpotqa` | complete | 0.0220 | 0.0086 | 7400 |
| `hero_qwen_gsm8k` | complete | 0.0000 | 0.0000 | 0 |
| `hero_llama3_gsm8k` | not run | — | — | — |

In the ablation grid, enabling compression yields a non-zero memory-efficiency
figure (0.0128 vs 0.0000) as intended. Accuracy separates on the entropy term
rather than on compression: configurations with `prio_no` score 1.0000 and those
with `prio_yes` cluster around 0.88, across all three lambda values.

> **These numbers are not yet a result.** The hero accuracies are at or near
> zero and `hero_qwen_gsm8k` logged 0 episodes, which points at a harness or
> parsing failure rather than a property of the method; the ablation accuracies
> of exactly 1.0000 with 0.0000 standard deviation suggest a degenerate
> synthetic task. `FINAL_REPORT.md` still carries unfilled placeholders in its
> findings section. Treat the pipeline as working and the measurements as
> pending. See `docs/RESEARCH_STATUS.md` and `docs/NEXT_STEPS.md`.

Figures are in `plots/` and `plots/ablation_analysis/`; per-run metrics, configs,
and logs are in `outputs/`.

## Layout

```
amc/            core package — controller, fusion, memory_item, agent,
                datasets, eval, verifier, cli
configs/        experiment YAML (hero runs + ablation grid)
data/           GSM8K, HotpotQA, ERM datasets and samples
outputs/        per-run metrics, configs, logs
plots/          generated figures and summary CSVs
docs/           setup guides, running guide, research status, next steps
```

Note that `outputs/` tracks metrics and logs but excludes model checkpoints and
memory dumps (`*.pt`, `memory*.json`) — results are reproducible by rerunning a
config, not by loading state from a clone.

## License

MIT — see [LICENSE](LICENSE).
