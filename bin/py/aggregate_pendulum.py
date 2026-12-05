"""Aggregate clean-evaluation returns of the Pendulum matched runs.

Usage: python bin/py/aggregate_pendulum.py <root> [last_n]

<root> holds out-<arm>/Pendulum-v1/exp-000/run-NNN/eval-logs.jsonl. Per run the
score is the mean of the last_n evaluations (default 10, i.e. the final 4000
steps at eval_step_freq=400). Per arm: mean of the run scores and a 95%
Student-t interval across the run scores.
"""

import glob
import json
import os
import statistics
import sys
from typing import Any, Dict, List, Sequence

from scipy import stats

EVAL_STEP_FREQ = 400


def aggregate(root: str, last_n: int) -> List[Dict[str, Any]]:
    """One row per arm with its run scores, mean and 95% half-width."""
    rows: List[Dict[str, Any]] = []
    for arm_dir in sorted(glob.glob(os.path.join(root, "out-*"))):
        arm = os.path.basename(arm_dir)[len("out-") :]
        scores: List[float] = []
        steps: List[int] = []
        pattern = os.path.join(arm_dir, "*/exp-000/run-*/eval-logs.jsonl")
        for path in sorted(glob.glob(pattern)):
            with open(path, encoding="utf-8") as handle:
                returns = [json.loads(line)["returns"] for line in handle]
            steps.append(len(returns) * EVAL_STEP_FREQ)
            scores.append(statistics.mean(returns[-last_n:]))
        if not scores:
            continue
        half_width = (
            stats.t.ppf(0.975, len(scores) - 1)
            * statistics.stdev(scores)
            / len(scores) ** 0.5
            if len(scores) > 1
            else float("nan")
        )
        rows.append(
            {
                "arm": arm,
                "runs": len(scores),
                "steps": min(steps),
                "mean": statistics.mean(scores),
                "ci95_half_width": half_width,
                "run_scores": [round(score) for score in scores],
            }
        )
    return rows


def main(argv: Sequence[str]) -> None:
    root = argv[1]
    last_n = int(argv[2]) if len(argv) > 2 else 10
    print(
        f"| arm | runs | steps | mean of last-{last_n} evals | 95% half-width "
        "| run scores |"
    )
    print("|---|---|---|---|---|---|")
    for row in sorted(aggregate(root, last_n), key=lambda item: -item["mean"]):
        print(
            f"| {row['arm']} | {row['runs']} | {row['steps']} | {row['mean']:.0f} | "
            f"{row['ci95_half_width']:.0f} | {row['run_scores']} |"
        )


if __name__ == "__main__":
    main(sys.argv)
