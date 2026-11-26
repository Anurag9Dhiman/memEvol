"""
AMC: Adaptive Memory Compression Framework

A framework for case-based reasoning with adaptive memory compression,
priority-based retrieval, and entropy regularization.
"""
__version__ = "0.1.0"

from .controller import AdaptiveMemoryController
from .agent import Agent
from .fusion import FusionModel
from .verifier import simple_verifier
from .config import Config
from .run import ExperimentRunner, load_checkpoint
from .utils import setup_logging, validate_config_path, validate_save_dir

__all__ = [
    "AdaptiveMemoryController",
    "Agent",
    "FusionModel",
    "simple_verifier",
    "Config",
    "ExperimentRunner",
    "load_checkpoint",
    "setup_logging",
    "validate_config_path",
    "validate_save_dir",
]
 