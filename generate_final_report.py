import os
import sys
from pathlib import Path
import pandas as pd
import json
import subprocess

def run_script(script_name):
    print(f"Running {script_name}...")
    result = subprocess.run([sys.executable, script_name], capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Error running {script_name}:")
        print(result.stderr)
    else:
        print(f"Successfully ran {script_name}")
        # print(result.stdout)

def generate_markdown_report():
    print("Generating FINAL_REPORT.md...")
    
    report_content = """# MemEVol Research Project - Final Report

## 1. Executive Summary
This report summarizes the results of the MemEVol research project, investigating the impact of Adaptive Memory Compression (AMC) on Large Language Model performance.

## 2. Experiment Status
"""
    
    # Hero Experiments
    hero_csv = Path("hero_results_summary.csv")
    if hero_csv.exists():
        df_hero = pd.read_csv(hero_csv)
        report_content += "\n### Hero Experiments (Real-world Benchmarks)\n"
        report_content += df_hero.to_markdown(index=False)
        report_content += "\n"
    else:
        report_content += "\n### Hero Experiments\n*No summary data found.*\n"

    # Matrix Experiments
    matrix_csv = Path("plots/ablation_analysis/summary_metrics.csv")
    if matrix_csv.exists():
        df_matrix = pd.read_csv(matrix_csv)
        
        # Calculate stats
        summary_stats = df_matrix.groupby("experiment").agg({
            "accuracy": ["mean", "std", "count"],
            "memory_efficiency": ["mean"]
        }).reset_index()
        
        # Flatten columns
        summary_stats.columns = ['Experiment', 'Acc Mean', 'Acc Std', 'Count', 'Mem Eff Mean']
        summary_stats = summary_stats.sort_values('Acc Mean', ascending=False)
        
        report_content += "\n### Ablation Matrix (Synthetic/Dev Benchmarks)\n"
        report_content += summary_stats.to_markdown(index=False, floatfmt=".4f")
        report_content += "\n"
    else:
        report_content += "\n### Ablation Matrix\n*No summary data found.*\n"

    report_content += """
## 3. Key Findings
- **Hero Performance**: [To be filled based on results]
- **Best Configuration**: [To be filled based on results]
- **Impact of Compression**: [To be filled based on results]

## 4. Artifacts
- **Plots**: See `plots/ablation_analysis/` for detailed visualizations.
- **Raw Data**: See `outputs/` for raw experiment logs.
"""

    with open("FINAL_REPORT.md", "w") as f:
        f.write(report_content)
    
    print("✅ FINAL_REPORT.md generated successfully.")

def main():
    # 1. Run Hero Analysis
    run_script("analyze_hero.py")
    
    # 2. Run Matrix Analysis
    run_script("analyze_results.py")
    
    # 3. Generate Report
    generate_markdown_report()

if __name__ == "__main__":
    main()
