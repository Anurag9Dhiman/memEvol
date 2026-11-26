"""
Configuration class for AMC experiments.
"""
import torch 
from typing import Optional


class Config:
    """
    Configuration class for AMC framework.
    
    All settings can be overridden via YAML config files.
    """
    
    # Embedding and model settings
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    lm_model: str = "EleutherAI/gpt-neo-1.3B"
    use_hf_lm: bool = False
    model_provider: str = "hf"  # "hf" or "gemini"
    api_key: Optional[str] = None
    
    @property
    def device_auto(self) -> str:
        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"
        return "cpu"
        
    device: str = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    embedding_dim: int = 384
    max_episodic: int = 20000
   
   # Compression settings
    enable_compression: bool = True
    compression_interval: int = 500
    compression_window: int = 2000
    pattern_similarity_threshold: float = 0.9
    compression_cluster_method: str = "hdbscan"  # or "kmeans"
    default_k_for_kmeans: int = 128
   
   # Priority control settings
    enable_priority: bool = True
    priority_alpha: float = 0.1
    priority_gamma: float = 0.9
    lambda1: float = 1.0  # Utility weight
    lambda2: float = 1.0  # Recency weight
    lambda3: float = 1.0  # Confidence weight
    decay_alpha: float = 1e-4
   
   # Entropy regularization
    entropy_lambda: float = 0.0
   
   # Retrieval settings
    retrieval_k: int = 10
    retrieval_final_k: int = 3
   
    # Other hyperparameters
    beta: float = 5.0
    seed: int = 0
   
   # Dataset settings
    dataset: str = "erm"
    split: str = "train"
    data_dir: str = "data"
    
    def __repr__(self) -> str:
        """String representation of config."""
        return f"Config(dataset={self.dataset}, seed={self.seed}, device={self.device})"
