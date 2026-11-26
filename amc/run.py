"""
Experiment harness for AMC with config loading, logging, checkpointing, and reproducibility.
"""
import json
import logging
import time
import yaml
import shutil
import subprocess
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any
from tqdm import tqdm
import torch

from .controller import AdaptiveMemoryController
from .fusion import FusionModel
from .verifier import simple_verifier
from .agent import Agent
from .config import Config
from .datasets import load_dataset, set_seed
from .constants import (
    DEFAULT_LOG_INTERVAL, DEFAULT_CHECKPOINT_INTERVAL, DEFAULT_STABILITY_WINDOW,
    METRICS_JSONL, METRICS_CSV, CONFIG_FILENAME, SEED_FILENAME,
    GIT_INFO_FILENAME, PIP_FREEZE_FILENAME, MEMORY_FILENAME
)

# Configure logging
logger = logging.getLogger(__name__)


class ExperimentRunner:
    """Orchestrates AMC experiments with full logging and checkpointing."""
    
    def __init__(self, config_path: str, seed: int, save_dir: str):
        """
        Initialize experiment runner.
        
        Args:
            config_path: Path to YAML configuration file
            seed: Random seed for reproducibility
            save_dir: Directory to save experiment results
        """
        self.config_path = Path(config_path)
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        self.seed = seed
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # Load config
        try:
            with open(self.config_path, 'r') as f:
                self.config_dict = yaml.safe_load(f)
                if not self.config_dict:
                    raise ValueError(f"Config file is empty: {config_path}")
        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML in config file: {e}")
        
        # Create config object
        self.cfg = self._create_config()
        
        # Set seeds
        set_seed(seed)
        
        # Initialize components
        try:
            self.amc = AdaptiveMemoryController(self.cfg)
            self.fusion = FusionModel(self.cfg)
            self.agent = Agent(self.amc, self.fusion, simple_verifier)
        except Exception as e:
            logger.error(f"Failed to initialize components: {e}")
            raise
        
        # Metrics storage
        self.metrics_log: List[Dict[str, Any]] = []
        self.episode_logs: List[Dict[str, Any]] = []
        
        # Save config and metadata
        self._save_metadata()
        logger.info(f"Initialized experiment runner: seed={seed}, save_dir={save_dir}")
    
    def _create_config(self) -> Config:
        """Create Config object from YAML with complete field mapping."""
        from .constants import (
            DEFAULT_COMPRESSION_INTERVAL, DEFAULT_COMPRESSION_WINDOW,
            DEFAULT_COMPRESSION_K, DEFAULT_PRIORITY_ALPHA, DEFAULT_PRIORITY_GAMMA,
            DEFAULT_ENTROPY_LAMBDA, DEFAULT_RETRIEVAL_K, DEFAULT_RETRIEVAL_FINAL_K,
            DEFAULT_LAMBDA1, DEFAULT_LAMBDA2, DEFAULT_LAMBDA3,
            CLUSTER_KMEANS
        )
        
        cfg = Config()
        
        # Update config from YAML
        for key, value in self.config_dict.items():
            if hasattr(cfg, key):
                setattr(cfg, key, value)
            elif key == "compression":
                # Handle compression settings
                if isinstance(value, dict):
                    cfg.enable_compression = value.get("enabled", True)
                    cfg.compression_interval = value.get("interval", DEFAULT_COMPRESSION_INTERVAL)
                    cfg.compression_window = value.get("window", DEFAULT_COMPRESSION_WINDOW)
                    cfg.compression_cluster_method = value.get("cluster_method", CLUSTER_KMEANS)
                    cfg.default_k_for_kmeans = value.get("k", DEFAULT_COMPRESSION_K)
            elif key == "priority":
                # Handle priority settings
                if isinstance(value, dict):
                    cfg.enable_priority = value.get("enabled", True)
                    cfg.priority_alpha = value.get("alpha", DEFAULT_PRIORITY_ALPHA)
                    cfg.priority_gamma = value.get("gamma", DEFAULT_PRIORITY_GAMMA)
                    cfg.lambda1 = value.get("lambda1", DEFAULT_LAMBDA1)
                    cfg.lambda2 = value.get("lambda2", DEFAULT_LAMBDA2)
                    cfg.lambda3 = value.get("lambda3", DEFAULT_LAMBDA3)
            elif key == "entropy":
                # Handle entropy regularization
                if isinstance(value, dict):
                    cfg.entropy_lambda = value.get("lambda", DEFAULT_ENTROPY_LAMBDA)
            elif key == "retrieval":
                # Handle retrieval settings
                if isinstance(value, dict):
                    cfg.retrieval_k = value.get("k", DEFAULT_RETRIEVAL_K)
                    cfg.retrieval_final_k = value.get("final_k", DEFAULT_RETRIEVAL_FINAL_K)
        
        # Set seed
        cfg.seed = self.seed
        
        return cfg
    
    def _save_metadata(self) -> None:
        """Save experiment metadata for reproducibility."""
        # Save config
        shutil.copy(self.config_path, self.save_dir / CONFIG_FILENAME)
        
        # Save seed
        with open(self.save_dir / SEED_FILENAME, 'w') as f:
            f.write(str(self.seed))
        
        # Save git info
        try:
            git_hash = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], 
                stderr=subprocess.DEVNULL,
                timeout=5
            ).decode().strip()
            git_diff = subprocess.check_output(
                ["git", "diff"], 
                stderr=subprocess.DEVNULL,
                timeout=5
            ).decode()
            
            with open(self.save_dir / GIT_INFO_FILENAME, 'w') as f:
                f.write(f"Commit: {git_hash}\n\n")
                f.write("Diff:\n")
                f.write(git_diff)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError, FileNotFoundError) as e:
            logger.warning(f"Could not save git info: {e}")
            with open(self.save_dir / GIT_INFO_FILENAME, 'w') as f:
                f.write("Git info not available\n")
        
        # Save environment
        try:
            result = subprocess.check_output(
                ["pip", "freeze"], 
                stderr=subprocess.DEVNULL,
                timeout=10
            ).decode()
            with open(self.save_dir / PIP_FREEZE_FILENAME, 'w') as f:
                f.write(result)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError, FileNotFoundError) as e:
            logger.warning(f"Could not save pip freeze: {e}")
            with open(self.save_dir / PIP_FREEZE_FILENAME, 'w') as f:
                f.write("pip freeze not available\n")
    
    def _update_priority(self, item, reward: float):
        """Update priority using TD-like update."""
        if not self.cfg.enable_priority:
            return
        
        # TD-like update: U_i = U_i + alpha * (reward + gamma * max_U_next - U_i)
        # For simplicity, use reward as target
        alpha = getattr(self.cfg, 'priority_alpha', 0.1)
        gamma = getattr(self.cfg, 'priority_gamma', 0.9)
        
        old_utility = item.utility
        item.utility = old_utility + alpha * (reward + gamma * 0.0 - old_utility)  # Simplified
        
        # Update confidence based on success
        if reward > 0:
            item.success_count += 1
        item.usage_count += 1
        item.confidence = item.success_count / max(1, item.usage_count)
        item.last_used = time.time()
    
    def _compute_retrieval_entropy(self, scores: List[float]) -> float:
        """
        Compute Shannon entropy of retrieval distribution.
        
        Args:
            scores: List of similarity scores
            
        Returns:
            Entropy value (float)
        """
        from .constants import DEFAULT_ENTROPY_EPSILON
        
        if not scores:
            return 0.0
        
        # Convert scores to probabilities using softmax
        scores_array = np.array(scores, dtype=np.float32)
        exp_scores = np.exp(scores_array - np.max(scores_array))
        probs = exp_scores / exp_scores.sum()
        
        # Compute entropy: H = -Σ p(i) log p(i)
        entropy = -np.sum(probs * np.log(probs + DEFAULT_ENTROPY_EPSILON))
        return float(entropy)
    
    def _compute_memory_efficiency(self) -> float:
        """Compute memory efficiency: |patterns| / (|cases| + |patterns|)."""
        n_patterns = len(self.amc.patterns)
        n_cases = len(self.amc.cases)
        total = n_cases + n_patterns
        if total == 0:
            return 0.0
        return n_patterns / total
    
    def run_episode(self, query: str, target: str, episode_idx: int) -> Dict:
        """Run a single episode and return metrics."""
        # Retrieve with configurable priority and entropy
        use_priority = getattr(self.cfg, 'enable_priority', True)
        entropy_lambda = getattr(self.cfg, 'entropy_lambda', 0.0)
        items, scores = self.amc.retrieve(
            query, 
            k=self.cfg.retrieval_k, 
            return_scores=True,
            use_priority=use_priority,
            entropy_lambda=entropy_lambda
        )
        
        # Compute retrieval entropy
        retrieval_entropy = self._compute_retrieval_entropy(scores)
        
        # Fuse top items
        final_items = items[:getattr(self.cfg, 'retrieval_final_k', 3)]
        answer = self.fusion.fuse(query, final_items)
        
        # Verify
        reward = self.agent.verifier(query, answer, target)
        
        # Update priorities for retrieved items
        for item in items:
            self._update_priority(item, reward)
        
        # Insert new case
        new_item = self.amc.insert_case(query, target)
        self._update_priority(new_item, reward)
        
        # Compute metrics
        metrics = {
            "episode": episode_idx,
            "query": query,
            "target": target,
            "answer": answer,
            "reward": float(reward),
            "accuracy": 1.0 if reward > 0.5 else 0.0,
            "retrieval_entropy": retrieval_entropy,
            "num_cases": len(self.amc.cases),
            "num_patterns": len(self.amc.patterns),
            "memory_efficiency": self._compute_memory_efficiency(),
            "timestamp": time.time()
        }
        
        return metrics
    
    def run(self, dataset_name: str, split: str, epochs: int, 
            log_interval: int = DEFAULT_LOG_INTERVAL, 
            checkpoint_interval: int = DEFAULT_CHECKPOINT_INTERVAL) -> List[Dict[str, Any]]:
        """
        Run full experiment.
        
        Args:
            dataset_name: Name of dataset (gsm8k, hotpotqa, erm)
            split: Dataset split (train, test, val)
            epochs: Number of training epochs
            log_interval: Episodes between metric logging
            checkpoint_interval: Episodes between checkpoints
            
        Returns:
            List of metric dictionaries
        """
        from .constants import DEFAULT_STABILITY_WINDOW
        
        # Load dataset
        data_dir = self.config_dict.get("data_dir", "data")
        try:
            data = load_dataset(dataset_name, split, data_dir=data_dir)
            if not data:
                raise ValueError(f"Dataset {dataset_name}/{split} is empty")
        except Exception as e:
            logger.error(f"Failed to load dataset: {e}")
            raise
        
        logger.info(f"Running experiment: {dataset_name}/{split}")
        logger.info(f"Dataset size: {len(data)}")
        logger.info(f"Epochs: {epochs}")
        logger.info(f"Save dir: {self.save_dir}")
        
        episode_idx = 0
        accuracy_window: List[float] = []  # For stability computation
        
        try:
            for epoch in range(epochs):
                # Shuffle data each epoch
                np.random.shuffle(data)
                
                for item in tqdm(data, desc=f"Epoch {epoch+1}/{epochs}"):
                    query = item.get("input", "")
                    target = item.get("target", item.get("answer", ""))
                    
                    if not query:
                        logger.warning(f"Skipping item with empty query at episode {episode_idx}")
                        continue
                        
                    # Run episode
                    metrics = self.run_episode(query, target, episode_idx)
                    self.episode_logs.append(metrics)
                    accuracy_window.append(metrics["accuracy"])
                    
                    # Log metrics periodically
                    if episode_idx % log_interval == 0:
                        # Compute windowed metrics
                        window_size = min(DEFAULT_STABILITY_WINDOW, len(accuracy_window))
                        window_acc = np.mean(accuracy_window[-window_size:]) if window_size > 0 else 0.0
                        window_std = np.std(accuracy_window[-window_size:]) if window_size > 1 else 0.0
                        
                        # Compute average entropy over log interval
                        recent_entropies = [
                            m["retrieval_entropy"] 
                            for m in self.episode_logs[-log_interval:]
                        ]
                        avg_entropy = np.mean(recent_entropies) if recent_entropies else 0.0
                        
                        log_entry = {
                            "episode": episode_idx,
                            "epoch": epoch,
                            "accuracy": float(window_acc),
                            "stability": float(window_std),
                            "avg_entropy": float(avg_entropy),
                            "memory_efficiency": float(metrics["memory_efficiency"]),
                            "num_cases": int(metrics["num_cases"]),
                            "num_patterns": int(metrics["num_patterns"]),
                            "timestamp": time.time()
                        }
                        self.metrics_log.append(log_entry)
                        
                        # Save incremental logs
                        self._save_logs()
                    
                    # Checkpoint periodically
                    if episode_idx > 0 and episode_idx % checkpoint_interval == 0:
                        self._save_checkpoint(episode_idx)
                    
                    # Compression
                    if (getattr(self.cfg, 'enable_compression', True) and 
                        episode_idx > 0 and 
                        episode_idx % getattr(self.cfg, 'compression_interval', 500) == 0):
                        try:
                            self.amc.compress_patterns()
                        except Exception as e:
                            logger.warning(f"Compression failed at episode {episode_idx}: {e}")
                    
                    episode_idx += 1
        except KeyboardInterrupt:
            logger.warning("Experiment interrupted by user")
            raise
        except Exception as e:
            logger.error(f"Experiment failed at episode {episode_idx}: {e}")
            raise
        
        # Final checkpoint
        self._save_checkpoint(episode_idx, final=True)
        self._save_logs()
        
        logger.info(f"Experiment complete. Results saved to {self.save_dir}")
        return self.metrics_log
    
    def _save_logs(self) -> None:
        """Save metrics logs to JSONL and CSV files."""
        # Save JSONL
        metrics_jsonl_path = self.save_dir / METRICS_JSONL
        try:
            with open(metrics_jsonl_path, 'w', encoding='utf-8') as f:
                for entry in self.metrics_log:
                    f.write(json.dumps(entry, ensure_ascii=False) + '\n')
        except IOError as e:
            logger.error(f"Failed to save JSONL metrics: {e}")
            raise
        
        # Save CSV
        if self.metrics_log:
            import csv
            metrics_csv_path = self.save_dir / METRICS_CSV
            try:
                with open(metrics_csv_path, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=self.metrics_log[0].keys())
                    writer.writeheader()
                    writer.writerows(self.metrics_log)
            except IOError as e:
                logger.error(f"Failed to save CSV metrics: {e}")
                raise
    
    def _save_checkpoint(self, episode_idx: int, final: bool = False) -> None:
        """
        Save checkpoint with model state and memory dump.
        
        Args:
            episode_idx: Current episode index
            final: Whether this is the final checkpoint
        """
        if final:
            checkpoint_path = self.save_dir / "checkpoint.pt"
            memory_path = self.save_dir / MEMORY_FILENAME
        else:
            checkpoint_path = self.save_dir / f"checkpoint_ep{episode_idx}.pt"
            memory_path = self.save_dir / f"memory_ep{episode_idx}.json"
        
        checkpoint = {
            "episode": episode_idx,
            "config": self.config_dict,
            "seed": self.seed,
            "metrics": self.metrics_log[-1] if self.metrics_log else {},
            "timestamp": time.time()
        }
        
        # Save AMC memory
        try:
            self.amc.save_memory(str(memory_path))
            checkpoint["memory_path"] = str(memory_path)
        except Exception as e:
            logger.warning(f"Failed to save memory dump: {e}")
            checkpoint["memory_path"] = None
        
        # Save checkpoint
        try:
            torch.save(checkpoint, checkpoint_path)
            logger.debug(f"Checkpoint saved: {checkpoint_path}")
        except Exception as e:
            logger.error(f"Failed to save checkpoint: {e}")
            raise


def load_checkpoint(checkpoint_path: str) -> Dict[str, Any]:
    """
    Load a checkpoint file.
    
    Args:
        checkpoint_path: Path to checkpoint file
        
    Returns:
        Dictionary containing checkpoint data
        
    Raises:
        FileNotFoundError: If checkpoint file doesn't exist
        RuntimeError: If checkpoint cannot be loaded
    """
    checkpoint_file = Path(checkpoint_path)
    if not checkpoint_file.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        logger.info(f"Loaded checkpoint from {checkpoint_path}")
        return checkpoint
    except Exception as e:
        logger.error(f"Failed to load checkpoint: {e}")
        raise RuntimeError(f"Cannot load checkpoint: {e}") from e

