import os
import glob
import pandas as pd

SEEDS = [0, 1, 2]
CONFIG_DIR = "configs"
OUTPUT_DIR = "outputs"
EXPECTED_EPISODES = 9900

def check_experiment(config_name, seed):
    exp_name = os.path.splitext(os.path.basename(config_name))[0]
    metrics_path = os.path.join(OUTPUT_DIR, exp_name, f"seed{seed}", "metrics.csv")
    
    if not os.path.exists(metrics_path):
        return "MISSING"
    
    try:
        df = pd.read_csv(metrics_path)
        if len(df) == 0:
            return "EMPTY"
        last_episode = df.iloc[-1]['episode']
        if last_episode >= EXPECTED_EPISODES:
            return "COMPLETE"
        else:
            return f"INCOMPLETE ({last_episode})"
    except Exception as e:
        return f"ERROR ({e})"

def main():
    configs = sorted(glob.glob(os.path.join(CONFIG_DIR, "comp_*.yaml")))
    print(f"Found {len(configs)} configs.")
    
    results = {"COMPLETE": 0, "MISSING": 0, "INCOMPLETE": 0, "ERROR": 0}
    
    print(f"{'Experiment':<40} | {'Seed':<4} | {'Status'}")
    print("-" * 60)
    
    for config in configs:
        for seed in SEEDS:
            status = check_experiment(config, seed)
            exp_name = os.path.splitext(os.path.basename(config))[0]
            print(f"{exp_name:<40} | {seed:<4} | {status}")
            
            if status == "COMPLETE":
                results["COMPLETE"] += 1
            elif status == "MISSING":
                results["MISSING"] += 1
            elif status.startswith("INCOMPLETE"):
                results["INCOMPLETE"] += 1
            else:
                results["ERROR"] += 1
                
    print("-" * 60)
    print("Summary:")
    for k, v in results.items():
        print(f"{k}: {v}")
    print(f"Total: {sum(results.values())}")

if __name__ == "__main__":
    main()
