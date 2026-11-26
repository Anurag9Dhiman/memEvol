import pandas as pd
from pathlib import Path
import json
import sys

def main():
    hero_experiments = [
        "hero_llama3_gsm8k",
        "hero_qwen_gsm8k",
        "hero_gemini_hotpotqa"
    ]
    
    results_dir = Path("outputs")
    results = []
    
    print("Analyzing Hero Experiments...")
    print("-" * 60)
    
    for exp_name in hero_experiments:
        exp_path = results_dir / exp_name
        if not exp_path.exists():
            print(f"❌ {exp_name}: Directory not found")
            continue
            
        # Check for metrics.jsonl directly in the experiment dir (since hero scripts might not use seed subdir or use seed0)
        # Based on run_hero.sh, it saves to outputs/hero_... directly, but amc might add seed subdir if --seed is passed?
        # Let's check both direct and seed subdirs
        
        metrics_file = None
        
        # Check direct
        if (exp_path / "metrics.jsonl").exists():
            metrics_file = exp_path / "metrics.jsonl"
        else:
            # Check subdirs
            for child in exp_path.iterdir():
                if child.is_dir() and (child / "metrics.jsonl").exists():
                    metrics_file = child / "metrics.jsonl"
                    break
        
        if metrics_file and metrics_file.exists():
            try:
                with open(metrics_file, 'r') as f:
                    lines = f.readlines()
                    if lines:
                        last_metric = json.loads(lines[-1])
                        accuracy = last_metric.get("accuracy", 0.0)
                        memory_eff = last_metric.get("memory_efficiency", 0.0)
                        episodes = last_metric.get("episode", 0)
                        
                        results.append({
                            "Experiment": exp_name,
                            "Status": "✅ Complete",
                            "Accuracy": f"{accuracy:.4f}",
                            "Memory Eff.": f"{memory_eff:.4f}",
                            "Episodes": episodes
                        })
                        print(f"✅ {exp_name}: Found results (Acc: {accuracy:.4f})")
                    else:
                        print(f"⚠️ {exp_name}: Metrics file empty")
                        results.append({"Experiment": exp_name, "Status": "⚠️ Empty Log"})
            except Exception as e:
                print(f"❌ {exp_name}: Error reading metrics: {e}")
                results.append({"Experiment": exp_name, "Status": "❌ Error"})
        else:
            print(f"❌ {exp_name}: No metrics.jsonl found")
            results.append({"Experiment": exp_name, "Status": "❌ Missing"})

    print("-" * 60)
    if results:
        df = pd.DataFrame(results)
        print("\nSummary Table:")
        print(df.to_string(index=False))
        
        # Save to CSV
        df.to_csv("hero_results_summary.csv", index=False)
        print("\nSaved summary to hero_results_summary.csv")
    else:
        print("No results found.")

if __name__ == "__main__":
    main()
