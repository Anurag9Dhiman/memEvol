import argparse
import json
from pathlib import Path
from typing import Dict, List


def load_json(path: str):
    with open(path, "r") as f:
        return json.load(f)


def to_records(obj) -> List[Dict]:
    if isinstance(obj, dict) and "logs" in obj:
        return obj["logs"]
    if isinstance(obj, list):
        return obj
    raise ValueError("Unsupported results format; expected list or {'logs': [...]} dict")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot reward curves and histograms from AMC results")
    parser.add_argument("--file", required=True, help="Path to results JSON")
    parser.add_argument("--outdir", default="plots", help="Directory to save PNGs")
    parser.add_argument("--prefix", default=None, help="Filename prefix for outputs")
    parser.add_argument("--show", action="store_true", help="Also open the plots in a GUI window")
    args = parser.parse_args()

    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise SystemExit("matplotlib is required. Try: pip install matplotlib") from exc

    data = load_json(args.file)
    logs = to_records(data)
    rewards = [e.get("reward", 0) for e in logs if isinstance(e, dict)]
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix or Path(args.file).stem

    # Curve
    plt.figure(figsize=(8, 4))
    plt.plot(rewards)
    plt.title("Reward over steps")
    plt.xlabel("Step")
    plt.ylabel("Reward")
    curve_path = outdir / f"{prefix}_curve.png"
    plt.tight_layout()
    plt.savefig(curve_path, dpi=200)
    if args.show:
        plt.show()
    plt.close()

    # Histogram
    plt.figure(figsize=(6, 4))
    plt.hist(rewards, bins=30)
    plt.title("Reward histogram")
    plt.xlabel("Reward")
    plt.ylabel("Count")
    hist_path = outdir / f"{prefix}_hist.png"
    plt.tight_layout()
    plt.savefig(hist_path, dpi=200)
    if args.show:
        plt.show()
    plt.close()

    print(f"Saved: {curve_path}")
    print(f"Saved: {hist_path}")


if __name__ == "__main__":
    main()


