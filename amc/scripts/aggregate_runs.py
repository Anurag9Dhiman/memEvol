import argparse
import json
import statistics as stats
from pathlib import Path
from typing import List, Dict


def load_many(paths: List[str]) -> List[Dict]:
    runs = []
    for p in paths:
        with open(p, "r") as f:
            runs.append(json.load(f))
    return runs


def summarize_run(run) -> Dict:
    if isinstance(run, dict) and "logs" in run:
        logs = run["logs"]
    elif isinstance(run, list):
        logs = run
    else:
        logs = []
    rewards = [e.get("reward", 0) for e in logs]
    n = len(rewards)
    return {
        "count": n,
        "avg": sum(rewards) / n if n else 0.0,
        "median": stats.median(rewards) if n else 0.0,
        "min": min(rewards) if n else 0.0,
        "max": max(rewards) if n else 0.0,
        "seed": (run.get("meta", {}).get("seed") if isinstance(run, dict) else None),
        "k": (run.get("meta", {}).get("k") if isinstance(run, dict) else None),
        "epochs": (run.get("meta", {}).get("epochs") if isinstance(run, dict) else None),
    }


def aggregate(runs: List[Dict]) -> Dict:
    summaries = [summarize_run(r) for r in runs]
    avg_of_avgs = sum(s["avg"] for s in summaries) / len(summaries) if summaries else 0.0
    return {"per_run": summaries, "avg_of_avgs": avg_of_avgs}


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate multiple AMC results.json files")
    parser.add_argument("files", nargs="+", help="List of results json files")
    parser.add_argument("--out", default="aggregate.json", help="Output JSON path")
    args = parser.parse_args()

    runs = load_many(args.files)
    out = aggregate(runs)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()


