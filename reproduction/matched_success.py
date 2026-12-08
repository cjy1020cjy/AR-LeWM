"""Recompute the matched benchmark success rates and paired intervals."""
import argparse
import csv
from pathlib import Path

import numpy as np

ENVIRONMENTS = ("tworoom", "reacher", "pusht", "cube")
METHODS = ("raw", "pca", "ao", "am")
ORDER = [(method, budget) for method in METHODS for budget in (100, 300)]


def intervals(samples, family_size):
    tail = 0.05 / (2 * family_size)
    return np.quantile(samples, [tail, 1 - tail], method="linear")


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    counts = {}
    with args.input.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["environment"], row["method"], int(row["budget"]), int(row["task"]))
            value = int(row["successes_of3"])
            if key in counts or value not in range(4):
                raise ValueError(f"Invalid count or duplicate task: {key}")
            counts[key] = value
    if len(counts) != 9600:
        raise ValueError("Expected 300 tasks for each environment, method and budget")

    success, method_effects, budget_effects = [], [], []
    for offset, env in enumerate(ENVIRONMENTS):
        task_counts = np.array([
            [counts[env, method, budget, task] for method, budget in ORDER]
            for task in range(300)
        ], dtype=np.int16)
        totals = task_counts.sum(axis=0)
        rng = np.random.default_rng(20261105 + offset)
        draws = np.empty((100_000, 8), dtype=np.int16)
        for start in range(0, len(draws), 1000):
            tasks = rng.integers(0, 300, size=(1000, 300))
            draws[start:start + 1000] = task_counts[tasks].sum(axis=1)
        for idx, (method, budget) in enumerate(ORDER):
            success.append((env, method, budget, totals[idx], totals[idx] / 9,
                            *intervals(draws[:, idx] / 9, 1)))
            if method != "am":
                ar = ORDER.index(("am", budget))
                difference = (draws[:, ar] - draws[:, idx]) / 9
                method_effects.append((env, budget, f"am-minus-{method}",
                                       (totals[ar] - totals[idx]) / 9,
                                       *intervals(difference, 1), *intervals(difference, 24)))
            if budget == 100:
                difference = (draws[:, idx + 1] - draws[:, idx]) / 9
                budget_effects.append((env, method, "B300-minus-B100",
                                       (totals[idx + 1] - totals[idx]) / 9,
                                       *intervals(difference, 1), *intervals(difference, 16)))
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "success.csv",
              ("environment", "method", "budget", "successes_of900", "success_percent",
               "success_CI95_low", "success_CI95_high"), success)
    effect_columns = ("contrast", "effect_pp", "point95_low", "point95_high",
                      "family95_low", "family95_high")
    write_csv(args.output / "method-effects.csv", ("environment", "budget", *effect_columns),
              method_effects)
    write_csv(args.output / "budget-effects.csv", ("environment", "method", *effect_columns),
              budget_effects)


if __name__ == "__main__":
    main()
