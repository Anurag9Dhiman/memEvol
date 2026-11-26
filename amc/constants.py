"""
Constants and default values for AMC framework.
"""
from typing import Final

# Default values
DEFAULT_LOG_INTERVAL: Final[int] = 100
DEFAULT_CHECKPOINT_INTERVAL: Final[int] = 1000
DEFAULT_STABILITY_WINDOW: Final[int] = 500
DEFAULT_ENTROPY_EPSILON: Final[float] = 1e-10
DEFAULT_NUMERIC_TOLERANCE: Final[float] = 1e-6

# File extensions
CONFIG_EXTENSION: Final[str] = ".yaml"
CHECKPOINT_EXTENSION: Final[str] = ".pt"
METRICS_JSONL: Final[str] = "metrics.jsonl"
METRICS_CSV: Final[str] = "metrics.csv"
CONFIG_FILENAME: Final[str] = "config.yaml"

# Metadata files
SEED_FILENAME: Final[str] = "seed.txt"
GIT_INFO_FILENAME: Final[str] = "git_info.txt"
PIP_FREEZE_FILENAME: Final[str] = "pip_freeze.txt"
MEMORY_FILENAME: Final[str] = "memory.json"

# Dataset types
DATASET_GSM8K: Final[str] = "gsm8k"
DATASET_HOTPOTQA: Final[str] = "hotpotqa"
DATASET_ERM: Final[str] = "erm"
DATASET_SAMPLE: Final[str] = "sample"

# Clustering methods
CLUSTER_KMEANS: Final[str] = "kmeans"
CLUSTER_HDBSCAN: Final[str] = "hdbscan"

# Memory item types
ITEM_TYPE_CASE: Final[str] = "case"
ITEM_TYPE_PATTERN: Final[str] = "pattern"

# Priority weights (defaults)
DEFAULT_LAMBDA1: Final[float] = 1.0  # Utility weight
DEFAULT_LAMBDA2: Final[float] = 1.0  # Recency weight
DEFAULT_LAMBDA3: Final[float] = 1.0  # Confidence weight

# Retrieval defaults
DEFAULT_RETRIEVAL_K: Final[int] = 10
DEFAULT_RETRIEVAL_FINAL_K: Final[int] = 3
DEFAULT_RETRIEVAL_MULTIPLIER: Final[int] = 3  # Retrieve k*3 candidates

# Compression defaults
DEFAULT_COMPRESSION_INTERVAL: Final[int] = 500
DEFAULT_COMPRESSION_WINDOW: Final[int] = 2000
DEFAULT_COMPRESSION_K: Final[int] = 128
MIN_CASES_FOR_COMPRESSION: Final[int] = 5
MIN_CLUSTER_SIZE: Final[int] = 2

# Priority defaults
DEFAULT_PRIORITY_ALPHA: Final[float] = 0.1
DEFAULT_PRIORITY_GAMMA: Final[float] = 0.9
DEFAULT_DECAY_ALPHA: Final[float] = 1e-4

# Entropy defaults
DEFAULT_ENTROPY_LAMBDA: Final[float] = 0.0

# Similarity defaults
DEFAULT_PATTERN_SIMILARITY_THRESHOLD: Final[float] = 0.9
DEFAULT_PRIORITY_WEIGHT: Final[float] = 0.1  # Weight for priority in retrieval

