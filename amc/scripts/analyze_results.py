import argparse
import json
import statistics as stats
from typing import List, Dict


def load_json(path: str):
    with open(path, "r") as f:
        return json.load(f)


def to_records(obj) -> List[Dict]:
    if isinstance(obj, dict) and "logs" in obj:
        return obj["logs"]
    if isinstance(obj, list):
        return obj
    raise ValueError("Unsupported results format; expected list or {'logs': [...]} dict")


def summarize(results_obj) -> Dict:
    records = to_records(results_obj)
    rewards = [e.get("reward", 0) for e in records if isinstance(e, dict)]
    n = len(records)
    avg = sum(rewards) / n if n else 0.0
    med = stats.median(rewards) if n else 0.0
    mn = min(rewards) if n else 0.0
    mx = max(rewards) if n else 0.0
    return {"count": n, "avg_reward": avg, "median_reward": med, "min_reward": mn, "max_reward": mx}


def print_examples(title: str, examples: List[Dict]) -> None:
    print(f"\n{title}")
    for e in examples:
        q = e.get("query") or e.get("ctx") or ""
        gt = e.get("gt") or e.get("response") or ""
        ans = e.get("ans") or ""
        rew = e.get("reward")
        print(f"- reward={rew} | query={q} | gt={gt} | ans={ans}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze results.json from AMC runs")
    parser.add_argument("--file", default="results.json", help="Path to results JSON (default: results.json)")
    parser.add_argument("--top", type=int, default=3, help="Show top-N by reward")
    parser.add_argument("--bottom", type=int, default=3, help="Show bottom-N by reward")
    parser.add_argument("--export-csv", default=None, help="Optional path to export rewards as CSV")
    args = parser.parse_args()

    data = load_json(args.file)
    summary = summarize(data)

    print("Summary:")
    for k, v in summary.items():
        print(f"- {k}: {v}")

    records = to_records(data)
    sorted_data = sorted(records, key=lambda x: x.get("reward", 0) if isinstance(x, dict) else 0)
    print_examples("Bottom examples", sorted_data[: args.bottom])
    print_examples("Top examples", list(reversed(sorted_data[-args.top :])) )

    if args.export_csv:
        try:
            import csv

            with open(args.export_csv, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["index", "reward"])
                for i, e in enumerate(data):
                    writer.writerow([i, e.get("reward", 0)])
            print(f"\nExported rewards to {args.export_csv}")
        except Exception as exc:
            print(f"Failed to export CSV: {exc}")


if __name__ == "__main__":
    main()


