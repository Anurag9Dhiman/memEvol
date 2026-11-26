"""
Dataset loading and preprocessing utilities for AMC experiments.
Supports GSM8K, HotpotQA, and synthetic ERM datasets.
"""
import json
import random
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import requests
from tqdm import tqdm


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_jsonl(filepath: str) -> List[Dict]:
    """Load JSONL file."""
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def save_jsonl(data: List[Dict], filepath: str):
    """Save data to JSONL file."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')


def download_gsm8k(data_dir: str = "data"):
    """Download GSM8K dataset if not present."""
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    
    urls = {
        "train": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl",
        "test": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
    }
    
    for split, url in urls.items():
        filepath = data_path / f"gsm8k_{split}.jsonl"
        if filepath.exists():
            continue
        
        print(f"Downloading GSM8K {split}...")
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        
        # Convert to our format
        data = []
        for line in response.text.strip().split('\n'):
            if not line:
                continue
            item = json.loads(line)
            data.append({
                "id": item.get("question", "")[:50],  # Use question as ID
                "input": item["question"],
                "target": item["answer"].split("####")[-1].strip()
            })
        
        save_jsonl(data, str(filepath))
        print(f"Saved {len(data)} examples to {filepath}")


def preprocess_gsm8k(data_dir: str = "data", train_size: Optional[int] = None, 
                     val_size: Optional[int] = None, test_size: Optional[int] = None,
                     seed: int = 0):
    """Preprocess GSM8K dataset."""
    set_seed(seed)
    data_path = Path(data_dir)
    
    # Download if needed
    download_gsm8k(data_dir)
    
    # Load full datasets
    train_data = load_jsonl(str(data_path / "gsm8k_train.jsonl"))
    test_data = load_jsonl(str(data_path / "gsm8k_test.jsonl"))
    
    # Sample if sizes specified
    if train_size and train_size < len(train_data):
        train_data = random.sample(train_data, train_size)
    
    if test_size and test_size < len(test_data):
        test_data = random.sample(test_data, test_size)
    
    # Split train into train/val
    if val_size:
        random.shuffle(train_data)
        val_data = train_data[:val_size]
        train_data = train_data[val_size:]
    else:
        val_data = []
    
    # Save processed files
    if train_data:
        save_jsonl(train_data, str(data_path / "gsm8k_train.jsonl"))
    if val_data:
        save_jsonl(val_data, str(data_path / "gsm8k_val.jsonl"))
    if test_data:
        save_jsonl(test_data, str(data_path / "gsm8k_test.jsonl"))
    
    return train_data, val_data, test_data


def download_hotpotqa(data_dir: str = "data"):
    """Download HotpotQA dataset if not present using HuggingFace datasets."""
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    
    # Check if files already exist
    train_file = data_path / "hotpotqa_train.jsonl"
    dev_file = data_path / "hotpotqa_dev.jsonl"
    
    if train_file.exists() and dev_file.exists():
        print("HotpotQA files already exist, skipping download.")
        return
    
    try:
        from datasets import load_dataset
        print("Downloading HotpotQA from HuggingFace...")
        
        # Load train split
        if not train_file.exists():
            print("Downloading HotpotQA train...")
            dataset_train = load_dataset("hotpot_qa", "fullwiki", split="train")
            data = []
            for item in dataset_train:
                # Flatten supporting facts into context
                context_parts = []
                supporting_facts = item.get("supporting_facts", [])
                for fact in supporting_facts:
                    if isinstance(fact, dict):
                        title = fact.get("title", "")
                        sent_idx = fact.get("sent_id", -1)
                        if title and sent_idx >= 0:
                            # Try to get the sentence from context
                            context_list = item.get("context", [])
                            if isinstance(context_list, list) and sent_idx < len(context_list):
                                sent_text = context_list[sent_idx][1] if isinstance(context_list[sent_idx], list) else str(context_list[sent_idx])
                                context_parts.append(f"{title}: {sent_text}")
                            else:
                                context_parts.append(f"{title}: {fact}")
                        else:
                            context_parts.append(str(fact))
                    else:
                        context_parts.append(str(fact))
                
                context = " | ".join(context_parts) if context_parts else ""
                if not context:
                    # Fallback: use question as context
                    context = item.get("question", "")
                
                data.append({
                    "id": item.get("id", ""),
                    "input": item.get("question", ""),
                    "target": item.get("answer", ""),
                    "context": context
                })
            
            save_jsonl(data, str(train_file))
            print(f"Saved {len(data)} examples to {train_file}")
        
        # Load dev split
        if not dev_file.exists():
            print("Downloading HotpotQA dev...")
            dataset_dev = load_dataset("hotpot_qa", "fullwiki", split="validation")
            data = []
            for item in dataset_dev:
                # Flatten supporting facts into context
                context_parts = []
                supporting_facts = item.get("supporting_facts", [])
                for fact in supporting_facts:
                    if isinstance(fact, dict):
                        title = fact.get("title", "")
                        sent_idx = fact.get("sent_id", -1)
                        if title and sent_idx >= 0:
                            context_list = item.get("context", [])
                            if isinstance(context_list, list) and sent_idx < len(context_list):
                                sent_text = context_list[sent_idx][1] if isinstance(context_list[sent_idx], list) else str(context_list[sent_idx])
                                context_parts.append(f"{title}: {sent_text}")
                            else:
                                context_parts.append(f"{title}: {fact}")
                        else:
                            context_parts.append(str(fact))
                    else:
                        context_parts.append(str(fact))
                
                context = " | ".join(context_parts) if context_parts else ""
                if not context:
                    context = item.get("question", "")
                
                data.append({
                    "id": item.get("id", ""),
                    "input": item.get("question", ""),
                    "target": item.get("answer", ""),
                    "context": context
                })
            
            save_jsonl(data, str(dev_file))
            print(f"Saved {len(data)} examples to {dev_file}")
    
    except ImportError:
        print("=" * 60)
        print("ERROR: HuggingFace datasets library is required for HotpotQA")
        print("=" * 60)
        print("\nTo install, run:")
        print("  pip install datasets")
        print("\nOr install all requirements:")
        print("  pip install -r requirements.txt")
        print("\nAfter installation, run the download command again.")
        print("=" * 60)
        raise ImportError(
            "HuggingFace datasets library is required. "
            "Install with: pip install datasets"
        )


def preprocess_hotpotqa(data_dir: str = "data", train_size: Optional[int] = None,
                        test_size: Optional[int] = None, seed: int = 0):
    """Preprocess HotpotQA dataset."""
    set_seed(seed)
    data_path = Path(data_dir)
    
    # Download if needed
    download_hotpotqa(data_dir)
    
    # Load datasets
    train_data = load_jsonl(str(data_path / "hotpotqa_train.jsonl"))
    dev_data = load_jsonl(str(data_path / "hotpotqa_dev.jsonl"))
    
    # Sample if sizes specified
    if train_size and train_size < len(train_data):
        train_data = random.sample(train_data, train_size)
    
    # Use dev as test
    if test_size and test_size < len(dev_data):
        test_data = random.sample(dev_data, test_size)
    else:
        test_data = dev_data
    
    # Save processed files
    if train_data:
        save_jsonl(train_data, str(data_path / "hotpotqa_train.jsonl"))
    if test_data:
        save_jsonl(test_data, str(data_path / "hotpotqa_test.jsonl"))
    
    return train_data, test_data


def generate_erm_dataset(n: int = 20000, overlap: float = 0.3, seed: int = 0,
                        output_path: Optional[str] = None) -> List[Dict]:
    """
    Generate synthetic Episodic Reasoning Memory (ERM) dataset.
    
    Args:
        n: Number of episodes
        overlap: Fraction of tasks with overlapping contexts
        seed: Random seed
        output_path: Optional path to save dataset
    """
    set_seed(seed)
    data_path = Path(output_path) if output_path else Path("data")
    data_path.mkdir(parents=True, exist_ok=True)
    
    bases = [
        "sort numbers in ascending order",
        "compute greatest common divisor",
        "factorize into primes",
        "solve quadratic equation",
        "sum arithmetic series",
        "find maximum value",
        "compute factorial",
        "check if prime number"
    ]
    
    # Create overlapping contexts
    n_overlap = int(n * overlap)
    n_unique = n - n_overlap
    
    data = []
    used_contexts = set()
    
    # Generate unique contexts
    for i in range(n_unique):
        base = random.choice(bases)
        param = random.randint(2, 1000)
        context = f"{base} for n={param}"
        
        # Ensure uniqueness
        while context in used_contexts:
            param = random.randint(2, 1000)
            context = f"{base} for n={param}"
        used_contexts.add(context)
        
        # Generate deterministic response
        response = f"Result_{base.replace(' ', '_')}_{param}"
        data.append({
            "id": f"erm_{i}",
            "input": context,
            "target": response
        })
    
    # Generate overlapping contexts
    overlap_contexts = list(used_contexts)[:n_overlap]
    for i, context in enumerate(overlap_contexts):
        # Reuse context but with slight variation
        base = context.split(" for ")[0]
        param = random.randint(2, 1000)
        context_variant = f"{base} for n={param}"
        response = f"Result_{base.replace(' ', '_')}_{param}"
        
        data.append({
            "id": f"erm_overlap_{i}",
            "input": context_variant,
            "target": response
        })
    
    # Shuffle
    random.shuffle(data)
    
    # Save
    output_file = data_path / "erm.jsonl"
    save_jsonl(data, str(output_file))
    print(f"Generated {len(data)} ERM examples (overlap={overlap:.1%}) -> {output_file}")
    
    return data


def load_dataset(dataset_name: str, split: str, data_dir: str = "data") -> List[Dict]:
    """Load a dataset split."""
    data_path = Path(data_dir)
    filepath = data_path / f"{dataset_name}_{split}.jsonl"
    
    # Special case: ERM might be saved as just "erm.jsonl" (legacy format)
    if not filepath.exists() and dataset_name == "erm" and split == "train":
        legacy_file = data_path / "erm.jsonl"
        if legacy_file.exists():
            return load_jsonl(str(legacy_file))
    
    if not filepath.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {filepath}. Run preprocessing first.\n"
            f"For ERM, you can generate it with: amc datasets --dataset erm --data_dir {data_dir}"
        )
    
    return load_jsonl(str(filepath))


def create_sample_datasets(data_dir: str = "data", seed: int = 0):
    """Create small sample datasets for CI/quick testing."""
    set_seed(seed)
    data_path = Path(data_dir) / "sample"
    data_path.mkdir(parents=True, exist_ok=True)
    
    # Sample sizes
    sizes = {
        "gsm8k": {"train": 100, "val": 50, "test": 100},
        "hotpotqa": {"train": 100, "test": 50},
        "erm": 500
    }
    
    # GSM8K sample
    try:
        train = load_jsonl(str(Path(data_dir) / "gsm8k_train.jsonl"))
        val = load_jsonl(str(Path(data_dir) / "gsm8k_val.jsonl")) if (Path(data_dir) / "gsm8k_val.jsonl").exists() else []
        test = load_jsonl(str(Path(data_dir) / "gsm8k_test.jsonl"))
        
        for split, size in sizes["gsm8k"].items():
            source = {"train": train, "val": val, "test": test}[split]
            if source and len(source) >= size:
                sample = random.sample(source, size)
                save_jsonl(sample, str(data_path / f"gsm8k_{split}.jsonl"))
    except FileNotFoundError:
        pass
    
    # HotpotQA sample
    try:
        train = load_jsonl(str(Path(data_dir) / "hotpotqa_train.jsonl"))
        test = load_jsonl(str(Path(data_dir) / "hotpotqa_test.jsonl"))
        
        for split, size in sizes["hotpotqa"].items():
            source = {"train": train, "test": test}[split]
            if source and len(source) >= size:
                sample = random.sample(source, size)
                save_jsonl(sample, str(data_path / f"hotpotqa_{split}.jsonl"))
    except FileNotFoundError:
        pass
    
    # ERM sample - generate and save as train split
    erm_data = generate_erm_dataset(n=sizes["erm"], overlap=0.3, seed=seed,
                                   output_path=None)  # Don't save yet, we'll save with proper name
    save_jsonl(erm_data, str(data_path / "erm_train.jsonl"))
    print(f"Created sample datasets in {data_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["gsm8k", "hotpotqa", "erm", "all", "sample"],
                       default="all")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n", type=int, default=20000, help="For ERM: number of examples")
    parser.add_argument("--overlap", type=float, default=0.3, help="For ERM: overlap fraction")
    args = parser.parse_args()
    
    if args.dataset == "gsm8k" or args.dataset == "all":
        preprocess_gsm8k(data_dir=args.data_dir, seed=args.seed)
    
    if args.dataset == "hotpotqa" or args.dataset == "all":
        preprocess_hotpotqa(data_dir=args.data_dir, seed=args.seed)
    
    if args.dataset == "erm" or args.dataset == "all":
        generate_erm_dataset(n=args.n, overlap=args.overlap, seed=args.seed,
                           output_path=str(Path(args.data_dir) / "erm.jsonl"))
    
    if args.dataset == "sample":
        create_sample_datasets(data_dir=args.data_dir, seed=args.seed)

