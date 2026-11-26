import sys
from pathlib import Path
from amc.eval import plot_ablation_results, aggregate_results

def main():
    results_dir = "outputs"
    out_dir = "plots/ablation_analysis"
    
    print(f"Analyzing results in {results_dir}...")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    
    # Plot ablation bar chart
    try:
        plot_ablation_results(results_dir, f"{out_dir}/ablation_summary.png")
        print("Generated ablation summary plot.")
    except Exception as e:
        print(f"Error generating ablation plot: {e}")

    # Aggregate results to CSV
    try:
        # Custom aggregation for nested structure
        import pandas as pd
        import json
        
        runs = []
        p = Path(results_dir)
        for exp_dir in p.iterdir():
            if not exp_dir.is_dir() or exp_dir.name.startswith('.'):
                continue
                
            # Check for seed directories
            for seed_dir in exp_dir.iterdir():
                if not seed_dir.is_dir() or not seed_dir.name.startswith('seed'):
                    continue
                    
                metrics_file = seed_dir / "metrics.jsonl"
                if metrics_file.exists():
                    try:
                        # Read last line of jsonl
                        with open(metrics_file, 'r') as f:
                            lines = f.readlines()
                            if lines:
                                last_metric = json.loads(lines[-1])
                                runs.append({
                                    "experiment": exp_dir.name,
                                    "seed": seed_dir.name,
                                    "accuracy": last_metric.get("accuracy", 0.0),
                                    "memory_efficiency": last_metric.get("memory_efficiency", 0.0)
                                })
                    except Exception as e:
                        print(f"Error reading {metrics_file}: {e}")

        if not runs:
            print("No results found.")
            return

        df = pd.DataFrame(runs)
        csv_path = f"{out_dir}/summary_metrics.csv"
        df.to_csv(csv_path, index=False)
        print(f"Saved summary metrics to {csv_path}")
        
        # Group by experiment and take mean
        print("\nTop 5 Configurations by Mean Accuracy:")
        mean_df = df.groupby("experiment")[["accuracy", "memory_efficiency"]].mean()
        print(mean_df.sort_values("accuracy", ascending=False).head(5))
        
    except Exception as e:
        print(f"Error aggregating results: {e}")

if __name__ == "__main__":
    main()
