"""
Evaluation and metrics computation for AMC experiments.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from .datasets import load_dataset
from .run import load_checkpoint


def compute_accuracy(predictions: List[str], targets: List[str], 
                    dataset_type: str = "gsm8k") -> float:
    """
    Compute accuracy based on dataset type.
    For GSM8K: numeric equality
    For HotpotQA: exact match
    For ERM: exact match
    """
    correct = 0
    total = len(predictions)
    
    for pred, target in zip(predictions, targets):
        if dataset_type == "gsm8k":
            # Extract numeric answer from prediction
            pred_num = _extract_number(pred)
            target_num = _extract_number(target)
            if pred_num is not None and target_num is not None:
                correct += (abs(pred_num - target_num) < 1e-6)
        else:
            # Exact match (case-insensitive)
            correct += (pred.strip().lower() == target.strip().lower())
    
    return correct / total if total > 0 else 0.0


def _extract_number(text: str) -> Optional[float]:
    """Extract numeric value from text."""
    import re
    # Try to find numbers in the text
    numbers = re.findall(r'-?\d+\.?\d*', text.replace(',', ''))
    if numbers:
        try:
            return float(numbers[-1])  # Take last number
        except ValueError:
            return None
    return None


def compute_episode_metrics(episode_logs: List[Dict]) -> Dict:
    """Compute aggregate metrics from episode logs."""
    if not episode_logs:
        return {}
    
    accuracies = [e.get("accuracy", 0.0) for e in episode_logs]
    entropies = [e.get("retrieval_entropy", 0.0) for e in episode_logs]
    efficiencies = [e.get("memory_efficiency", 0.0) for e in episode_logs]
    
    # Stability: moving window std of accuracy
    window_size = min(500, len(accuracies))
    if window_size > 0:
        stability = np.std(accuracies[-window_size:])
    else:
        stability = 0.0
    
    return {
        "accuracy": np.mean(accuracies),
        "accuracy_std": np.std(accuracies),
        "avg_entropy": np.mean(entropies),
        "entropy_std": np.std(entropies),
        "memory_efficiency": np.mean(efficiencies),
        "stability": stability,
        "num_episodes": len(episode_logs)
    }


def compute_metrics(checkpoint_path: str, dataset_path: str, 
                   dataset_type: str = "gsm8k") -> Dict:
    """
    Compute metrics for a checkpoint on a dataset.
    
    Args:
        checkpoint_path: Path to checkpoint file
        dataset_path: Path to test dataset JSONL
        dataset_type: Type of dataset (gsm8k, hotpotqa, erm)
    
    Returns:
        Dictionary of metrics
    """
    # Load checkpoint
    checkpoint = load_checkpoint(checkpoint_path)
    
    # Load dataset
    from .datasets import load_jsonl
    data = load_jsonl(dataset_path)
    
    # For now, return metrics from checkpoint if available
    # In a full implementation, would reload model and run inference
    metrics = checkpoint.get("metrics", {})
    
    return {
        "accuracy": metrics.get("accuracy", 0.0),
        "avg_entropy": metrics.get("avg_entropy", 0.0),
        "memory_efficiency": metrics.get("memory_efficiency", 0.0),
        "stability": metrics.get("stability", 0.0),
        "num_episodes": checkpoint.get("episode", 0)
    }


def load_metrics_log(metrics_path: str) -> pd.DataFrame:
    """Load metrics log (JSONL or CSV) as DataFrame."""
    path = Path(metrics_path)
    
    if path.suffix == ".jsonl":
        data = []
        with open(path, 'r') as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
        return pd.DataFrame(data)
    else:
        return pd.read_csv(path)


def plot_learning_curve(metrics_logs: List[str], out_dir: str, 
                        labels: Optional[List[str]] = None):
    """
    Plot learning curves from multiple metrics logs.
    
    Args:
        metrics_logs: List of paths to metrics.jsonl or metrics.csv files
        out_dir: Directory to save plots
        labels: Optional labels for each log
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    if labels is None:
        labels = [f"Run {i+1}" for i in range(len(metrics_logs))]
    
    # Load all metrics
    dfs = []
    for log_path in metrics_logs:
        df = load_metrics_log(log_path)
        dfs.append(df)
    
    # Plot accuracy vs episodes
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    for df, label in zip(dfs, labels):
        if "episode" in df.columns and "accuracy" in df.columns:
            plt.plot(df["episode"], df["accuracy"], label=label, alpha=0.7)
    plt.xlabel("Episode")
    plt.ylabel("Accuracy")
    plt.title("Learning Curve: Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    for df, label in zip(dfs, labels):
        if "episode" in df.columns and "avg_entropy" in df.columns:
            plt.plot(df["episode"], df["avg_entropy"], label=label, alpha=0.7)
    plt.xlabel("Episode")
    plt.ylabel("Retrieval Entropy")
    plt.title("Learning Curve: Entropy")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(out_path / "learning_curves.png", dpi=150)
    plt.close()
    
    # Plot memory size vs episodes
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    for df, label in zip(dfs, labels):
        if "episode" in df.columns and "num_cases" in df.columns:
            plt.plot(df["episode"], df["num_cases"], label=f"{label} (cases)", alpha=0.7)
        if "episode" in df.columns and "num_patterns" in df.columns:
            plt.plot(df["episode"], df["num_patterns"], label=f"{label} (patterns)", 
                    linestyle="--", alpha=0.7)
    plt.xlabel("Episode")
    plt.ylabel("Memory Size")
    plt.title("Memory Growth")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    for df, label in zip(dfs, labels):
        if "episode" in df.columns and "memory_efficiency" in df.columns:
            plt.plot(df["episode"], df["memory_efficiency"], label=label, alpha=0.7)
    plt.xlabel("Episode")
    plt.ylabel("Memory Efficiency")
    plt.title("Compression Ratio Over Time")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(out_path / "memory_curves.png", dpi=150)
    plt.close()
    
    print(f"Plots saved to {out_path}")


def statistical_test(results_a: List[float], results_b: List[float], 
                    alpha: float = 0.05) -> Dict:
    """
    Perform paired t-test between two sets of results.
    
    Returns:
        Dictionary with test statistics and p-value
    """
    if len(results_a) != len(results_b):
        raise ValueError("Results must have same length for paired test")
    
    t_stat, p_value = stats.ttest_rel(results_a, results_b)
    
    return {
        "t_statistic": float(t_stat),
        "p_value": float(p_value),
        "significant": p_value < alpha,
        "alpha": alpha
    }


def fdr_correction(p_values: List[float], alpha: float = 0.05) -> List[bool]:
    """
    Benjamini-Hochberg FDR correction for multiple comparisons.
    
    Returns:
        List of booleans indicating which hypotheses are significant after correction
    """
    if not p_values:
        return []
    
    n = len(p_values)
    sorted_indices = sorted(range(n), key=lambda i: p_values[i])
    corrected = [False] * n
    
    for i, idx in enumerate(sorted_indices):
        critical_value = (i + 1) / n * alpha
        if p_values[idx] <= critical_value:
            corrected[idx] = True
        else:
            break
    
    return corrected


def aggregate_results(results_dir: str, metric: str = "accuracy") -> pd.DataFrame:
    """
    Aggregate results from multiple experiment runs.
    
    Args:
        results_dir: Directory containing experiment outputs
        metric: Metric to aggregate
    
    Returns:
        DataFrame with aggregated results
    """
    results_path = Path(results_dir)
    runs = []
    
    for exp_dir in results_path.iterdir():
        if not exp_dir.is_dir():
            continue
        
        metrics_file = exp_dir / "metrics.jsonl"
        if not metrics_file.exists():
            continue
        
        df = load_metrics_log(str(metrics_file))
        if metric in df.columns:
            final_value = df[metric].iloc[-1] if len(df) > 0 else 0.0
            runs.append({
                "experiment": exp_dir.name,
                metric: final_value
            })
    
    return pd.DataFrame(runs)


def plot_ablation_results(results_dir: str, out_path: str):
    """Plot ablation study results."""
    df = aggregate_results(results_dir)
    
    if len(df) == 0:
        print("No results found")
        return
    
    plt.figure(figsize=(10, 6))
    sns.barplot(data=df, x="experiment", y="accuracy")
    plt.xticks(rotation=45, ha='right')
    plt.ylabel("Accuracy")
    plt.title("Ablation Study Results")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    
    print(f"Ablation plot saved to {out_path}")

