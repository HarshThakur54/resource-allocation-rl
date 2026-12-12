from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="results/evaluation.csv")
    parser.add_argument("--out", default="results/metrics.png")
    args = parser.parse_args()

    with open(args.csv, newline="") as f:
        rows = list(csv.DictReader(f))

    metrics = ["avg_completion_time", "load_variance", "utilization", "reward"]
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["policy"], row["regime"])].append(row)

    policies = sorted({r["policy"] for r in rows})
    regimes = sorted({r["regime"] for r in rows})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))

    for ax, metric in zip(axes.ravel(), metrics):
        x = np.arange(len(regimes))
        width = 0.8 / len(policies)
        for i, policy in enumerate(policies):
            values = [np.mean([float(r[metric]) for r in grouped[(policy, regime)]]) for regime in regimes]
            ax.bar(x + i * width, values, width, label=policy)
        ax.set_title(metric.replace("_", " ").title())
        ax.set_xticks(x + width * (len(policies) - 1) / 2, regimes)
        ax.grid(axis="y", alpha=0.25)

    axes[0, 0].legend()
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    print(out)


if __name__ == "__main__":
    main()
