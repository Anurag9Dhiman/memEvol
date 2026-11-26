import argparse
import json
import re
from glob import glob
from pathlib import Path
from typing import Dict, List


def load_json(path: str):
    with open(path, "r") as f:
        return json.load(f)


def infer_k_from_name(path: str) -> str:
    # tries to find _k{num} in filename
    m = re.search(r"_k(\d+)", Path(path).stem)
    return m.group(1) if m else Path(path).stem


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot summaries from aggregate_k*.json and export a CSV table")
    parser.add_argument("--aggregates", required=True, help="Glob for aggregate files, e.g., 'aggregate_k*.json'")
    parser.add_argument("--outdir", default="plots", help="Directory to save plots and CSV")
    parser.add_argument("--csv", default="aggregate_table.csv", help="Output CSV filename (inside outdir)")
    args = parser.parse_args()

    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise SystemExit("matplotlib is required. Try: pip install matplotlib") from exc

    files = sorted(glob(args.aggregates))
    if not files:
        raise SystemExit(f"No files matched: {args.aggregates}")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    summary_rows: List[List] = []
    bars_x: List[str] = []
    bars_y: List[float] = []

    for fp in files:
        obj = load_json(fp)
        k_label = infer_k_from_name(fp)
        avg_of_avgs = obj.get("avg_of_avgs", None)
        per_run = obj.get("per_run", [])

        bars_x.append(str(k_label))
        bars_y.append(avg_of_avgs if isinstance(avg_of_avgs, (int, float)) else 0.0)

        # table rows: one row per run
        for i, r in enumerate(per_run):
            summary_rows.append([
                fp,
                k_label,
                i,
                r.get("avg"),
                r.get("median"),
                r.get("min"),
                r.get("max"),
                r.get("count"),
                r.get("seed"),
                r.get("k"),
                r.get("epochs"),
            ])

    # write CSV
    import csv
    csv_path = outdir / args.csv
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "k_label", "run_index", "avg", "median", "min", "max", "count", "seed", "k_meta", "epochs"])
        w.writerows(summary_rows)

    # bar plot of avg_of_avgs per k
    plt.figure(figsize=(6, 4))
    plt.bar(bars_x, bars_y)
    plt.xlabel("k setting")
    plt.ylabel("avg_of_avgs (reward)")
    plt.title("Aggregate performance vs k")
    plt.tight_layout()
    bar_path = outdir / "aggregate_bars.png"
    plt.savefig(bar_path, dpi=200)
    plt.close()

    print(f"Saved: {csv_path}")
    print(f"Saved: {bar_path}")


if __name__ == "__main__":
    main()


