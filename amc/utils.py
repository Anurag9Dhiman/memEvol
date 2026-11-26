"""
Utility functions for AMC framework.
"""
import logging
import sys
from pathlib import Path
from typing import Optional


def setup_logging(
    level: int = logging.INFO,
    log_file: Optional[Path] = None,
    format_string: Optional[str] = None
) -> None:
    """
    Set up logging configuration.
    
    Args:
        level: Logging level (default: INFO)
        log_file: Optional file to write logs to
        format_string: Optional custom format string
    """
    if format_string is None:
        format_string = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    handlers = [logging.StreamHandler(sys.stdout)]
    
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=level,
        format=format_string,
        handlers=handlers,
        force=True  # Override any existing configuration
    )


def validate_config_path(config_path: str) -> Path:
    """
    Validate and return config file path.
    
    Args:
        config_path: Path to config file
        
    Returns:
        Path object
        
    Raises:
        FileNotFoundError: If config file doesn't exist
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    if not path.is_file():
        raise ValueError(f"Config path is not a file: {config_path}")
    return path


def validate_save_dir(save_dir: str, create: bool = True) -> Path:
    """
    Validate and optionally create save directory.
    
    Args:
        save_dir: Path to save directory
        create: Whether to create directory if it doesn't exist
        
    Returns:
        Path object
        
    Raises:
        ValueError: If directory cannot be created
    """
    path = Path(save_dir)
    if path.exists() and not path.is_dir():
        raise ValueError(f"Save path exists but is not a directory: {save_dir}")
    
    if create:
        path.mkdir(parents=True, exist_ok=True)
    
    return path

