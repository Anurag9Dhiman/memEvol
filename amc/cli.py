"""
Command-line interface for AMC framework.
"""
import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

from .utils import setup_logging, validate_config_path, validate_save_dir

logger = logging.getLogger(__name__)


def main() -> None:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="AMC: Adaptive Memory Compression CLI",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Global arguments
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging"
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress non-error output"
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # Run command
    run_parser = subparsers.add_parser("run", help="Run an AMC experiment")
    run_parser.add_argument(
        "--config", 
        type=str, 
        required=True, 
        help="Path to YAML config file"
    )
    run_parser.add_argument(
        "--seed", 
        type=int, 
        default=0, 
        help="Random seed"
    )
    run_parser.add_argument(
        "--epochs", 
        type=int, 
        default=1, 
        help="Number of epochs"
    )
    run_parser.add_argument(
        "--save_dir", 
        type=str, 
        required=True, 
        help="Directory to save results"
    )
    run_parser.add_argument(
        "--mode", 
        type=str, 
        default="train", 
        choices=["train", "eval", "demo"],
        help="Run mode"
    )
    
    # Eval command
    eval_parser = subparsers.add_parser("eval", help="Evaluate a checkpoint")
    eval_parser.add_argument(
        "--checkpoint", 
        type=str, 
        required=True, 
        help="Path to checkpoint file"
    )
    eval_parser.add_argument(
        "--dataset", 
        type=str, 
        help="Path to test dataset JSONL"
    )
    eval_parser.add_argument(
        "--out_dir", 
        type=str, 
        help="Directory to save evaluation results"
    )
    
    # Datasets command
    datasets_parser = subparsers.add_parser("datasets", help="Download and preprocess datasets")
    datasets_parser.add_argument(
        "--dataset", 
        type=str, 
        choices=["gsm8k", "hotpotqa", "erm", "all", "sample"],
        default="all", 
        help="Dataset to process"
    )
    datasets_parser.add_argument(
        "--data_dir", 
        type=str, 
        default="data", 
        help="Data directory"
    )
    datasets_parser.add_argument(
        "--seed", 
        type=int, 
        default=0, 
        help="Random seed"
    )
    datasets_parser.add_argument(
        "--n", 
        type=int, 
        default=20000, 
        help="For ERM: number of examples"
    )
    datasets_parser.add_argument(
        "--overlap", 
        type=float, 
        default=0.3, 
        help="For ERM: overlap fraction"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    if args.quiet:
        log_level = logging.ERROR
    elif args.verbose:
        log_level = logging.DEBUG
    else:
        log_level = logging.INFO
    
    setup_logging(level=log_level)
    
    # Handle commands
    if args.command == "run":
        _handle_run_command(args)
        
    elif args.command == "eval":
        _handle_eval_command(args)
    elif args.command == "datasets":
        _handle_datasets_command(args)
    else:
        parser.print_help()
        sys.exit(1)


def _handle_run_command(args: argparse.Namespace) -> None:
    """Handle the run command."""
    from .run import ExperimentRunner
    import yaml
    
    try:
        # Validate inputs
        config_path = validate_config_path(args.config)
        save_dir = validate_save_dir(args.save_dir, create=True)
        
        # Load config to get dataset info
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        dataset_name = config.get("dataset", "erm")
        split = config.get("split", "train")
        
        # Run experiment
        runner = ExperimentRunner(str(config_path), args.seed, str(save_dir))
        runner.run(dataset_name, split, args.epochs)
        
        logger.info("Experiment completed successfully")
    except Exception as e:
        logger.error(f"Experiment failed: {e}", exc_info=True)
        sys.exit(1)


def _handle_eval_command(args: argparse.Namespace) -> None:
    """Handle the eval command."""
    from .eval import compute_metrics
    from .run import load_checkpoint
    import json
    
    try:
        checkpoint_path = Path(args.checkpoint)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
        
        if args.dataset:
            # Evaluate on dataset
            metrics = compute_metrics(str(checkpoint_path), args.dataset)
            print("Metrics:")
            for key, value in metrics.items():
                print(f"  {key}: {value:.4f}")
            
            if args.out_dir:
                out_path = Path(args.out_dir)
                out_path.mkdir(parents=True, exist_ok=True)
                with open(out_path / "eval_metrics.json", 'w') as f:
                    json.dump(metrics, f, indent=2)
        else:
            # Just show checkpoint info
            checkpoint = load_checkpoint(str(checkpoint_path))
            print("Checkpoint info:")
            print(f"  Episode: {checkpoint.get('episode', 'N/A')}")
            print(f"  Seed: {checkpoint.get('seed', 'N/A')}")
            print(f"  Metrics: {checkpoint.get('metrics', {})}")
    except Exception as e:
        logger.error(f"Evaluation failed: {e}", exc_info=True)
        sys.exit(1)


def _handle_datasets_command(args: argparse.Namespace) -> None:
    """Handle the datasets command."""
    from .datasets import (
        preprocess_gsm8k, preprocess_hotpotqa, 
        generate_erm_dataset, create_sample_datasets
    )
    
    errors = []
        
    try:
        if args.dataset == "gsm8k" or args.dataset == "all":
            try:
                preprocess_gsm8k(data_dir=args.data_dir, seed=args.seed)
                logger.info("GSM8K dataset processed successfully")
            except Exception as e:
                error_msg = f"Error processing GSM8K: {e}"
                logger.error(error_msg)
                if args.dataset != "all":
                    raise
                errors.append(error_msg)
        
        if args.dataset == "hotpotqa" or args.dataset == "all":
            try:
                preprocess_hotpotqa(data_dir=args.data_dir, seed=args.seed)
                logger.info("HotpotQA dataset processed successfully")
            except ImportError:
                if args.dataset == "hotpotqa":
                    raise
                logger.warning("Skipping HotpotQA (datasets library not installed)")
                logger.info("Install with: pip install datasets")
            except Exception as e:
                error_msg = f"Error processing HotpotQA: {e}"
                logger.error(error_msg)
                if args.dataset == "hotpotqa":
                    raise
                errors.append(error_msg)
        
        if args.dataset == "erm" or args.dataset == "all":
            try:
                output_path = Path(args.data_dir) / "erm.jsonl"
                generate_erm_dataset(
                    n=args.n, 
                    overlap=args.overlap, 
                    seed=args.seed,
                    output_path=str(output_path)
                )
                logger.info("ERM dataset generated successfully")
            except Exception as e:
                error_msg = f"Error processing ERM: {e}"
                logger.error(error_msg)
                if args.dataset != "all":
                    raise
                errors.append(error_msg)
        
        if args.dataset == "sample":
            try:
                create_sample_datasets(data_dir=args.data_dir, seed=args.seed)
                logger.info("Sample datasets created successfully")
            except Exception as e:
                logger.error(f"Error creating sample datasets: {e}")
                raise

    except Exception as e:
        logger.error(f"Dataset processing failed: {e}")
        sys.exit(1)

    if errors:
        logger.warning(f"Some datasets failed: {errors}")

if __name__ == "__main__":
    main()