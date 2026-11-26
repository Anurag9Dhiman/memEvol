#!/usr/bin/env python3
"""Generate all experiment matrix config files (2x2x3 = 12 configs)."""
import yaml
from pathlib import Path

base_config = {
    "dataset": "erm",
    "split": "train",
    "data_dir": "data",
    "embed_model": "sentence-transformers/all-MiniLM-L6-v2",
    "lm_model": "EleutherAI/gpt-neo-1.3B",
    "use_hf_lm": False,
    "device": "cuda",
    "compression": {
        "interval": 500,
        "window": 2000,
        "cluster_method": "kmeans",
        "k": 128
    },
    "priority": {
        "alpha": 0.1,
        "gamma": 0.9,
        "lambda1": 1.0,
        "lambda2": 1.0,
        "lambda3": 1.0
    },
    "retrieval": {
        "k": 10,
        "final_k": 3
    },
    "decay_alpha": 0.0001,
    "beta": 5.0
}

configs_dir = Path("configs")
configs_dir.mkdir(exist_ok=True)

# Generate all combinations
for comp_enabled in [True, False]:
    for prio_enabled in [True, False]:
        for entropy_lambda in [0.0, 0.1, 0.5]:
            config = base_config.copy()
            config["compression"]["enabled"] = comp_enabled
            config["priority"]["enabled"] = prio_enabled
            config["entropy"] = {"lambda": entropy_lambda}
            
            # Generate filename
            comp_str = "yes" if comp_enabled else "no"
            prio_str = "yes" if prio_enabled else "no"
            lam_str = str(entropy_lambda).replace(".", "")
            filename = f"comp_{comp_str}_prio_{prio_str}_lambda{entropy_lambda}.yaml"
            
            # Save config
            with open(configs_dir / filename, 'w') as f:
                yaml.dump(config, f, default_flow_style=False, sort_keys=False)
            
            print(f"Generated: {filename}")

print(f"\nGenerated 12 experiment configs in {configs_dir}/")

