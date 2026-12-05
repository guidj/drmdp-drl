"""Summarise a GPU benchmark folder written by bin/sh/perf/run-gpu.sh.

Reads check.jsonl, single.jsonl, multi.jsonl, share-nomps.jsonl and
share-mps.jsonl from the folder (missing files are skipped) and writes
summary.md next to them.

Usage:
    python bin/py/perf/summarize_gpu.py perf-results-<host>/

Time limit: a Diaster run on HalfCheetah takes 1000 reward-model updates of
1000 score steps each. To finish in 240 hours, with about 476 s per 1000
environment steps spent outside the reward model, an update can take at most
388 s, so a score step can take at most 0.388 s.
"""

import argparse
import json
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence

UPDATE_BUDGET_SECONDS = 388.0
SCORE_STEPS_PER_UPDATE = 1000
STEP_BUDGET_SECONDS = UPDATE_BUDGET_SECONDS / SCORE_STEPS_PER_UPDATE
# Current code (torch-split) on one CPU thread, Apple M1 Pro, 2026-12-05.
CPU_BASELINE_STEP_SECONDS = 0.59
CURRENT_VARIANT = "torch-split"


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    """JSON objects from a file, skipping lines that are not JSON objects."""
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def latest_by(rows: Sequence[Mapping[str, Any]], *keys: str) -> List[Dict[str, Any]]:
    """Keep the last row for each key combination (the files are appended to)."""
    latest: Dict[tuple, Dict[str, Any]] = {}
    for row in rows:
        if "variant" not in row and keys[0] == "variant":
            continue
        latest[tuple(row.get(key) for key in keys)] = dict(row)
    return list(latest.values())


def fmt(value: Optional[float], digits: int = 3) -> str:
    return "–" if value is None else f"{value:.{digits}f}"


def yes_no(flag: bool) -> str:
    return "yes" if flag else "no"


def section_environment(folder: str, check: Sequence[Mapping[str, Any]]) -> List[str]:
    lines = ["## Machine", ""]
    smi = os.path.join(folder, "nvidia-smi.txt")
    header = next((row for row in check if "torch" in row and "variant" not in row), {})
    if header:
        lines.append(
            f"- GPU: {header.get('cuda')}; torch {header.get('torch')}; "
            f"jax {header.get('jax')}"
        )
    if os.path.exists(smi):
        lines.append(f"- Full `nvidia-smi` output: `{os.path.basename(smi)}`")
    lines.append("")
    return lines


def section_check(check: Sequence[Mapping[str, Any]]) -> List[str]:
    rows = [row for row in check if "variant" in row]
    if not rows:
        return []
    lines = [
        "## Do the versions compute the same thing?",
        "",
        "| Version | Largest relative difference from the current code | Same? |",
        "|---|---:|---|",
    ]
    for row in rows:
        if "error" in row:
            lines.append(f"| `{row['variant']}` | failed: {row['error'][:80]} | – |")
            continue
        diff = row.get("max_rel_diff_vs_torch_split", 0.0)
        lines.append(f"| `{row['variant']}` | {diff:.1e} | {yes_no(diff < 1e-3)} |")
    lines += ["", "Differences below 1e-3 are float32 rounding.", ""]
    return lines


def section_single(single: Sequence[Mapping[str, Any]]) -> List[str]:
    rows = latest_by(single, "variant")
    if not rows:
        return []
    current = next(
        (
            row["step_s"]
            for row in rows
            if row["variant"] == CURRENT_VARIANT and "step_s" in row
        ),
        None,
    )
    lines = [
        "## One run",
        "",
        f"Seconds per score step; an update is {SCORE_STEPS_PER_UPDATE} steps. "
        f"The limit is {STEP_BUDGET_SECONDS:.3f} s per step. The CPU figure is the "
        f"current code on one Mac CPU thread ({CPU_BASELINE_STEP_SECONDS} s).",
        "",
        "| Version | s per step | s per update | vs current code on this GPU | vs CPU | Fits 240 h? |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in sorted(rows, key=lambda item: item.get("step_s", float("inf"))):
        if "step_s" not in row:
            lines.append(
                f"| `{row['variant']}` | failed"
                f"{' (out of memory)' if row.get('oom') else ''} | – | – | – | – |"
            )
            continue
        step = row["step_s"]
        versus_gpu = f"{current / step:.2f}×" if current else "–"
        lines.append(
            f"| `{row['variant']}` | {step:.3f} | {step * SCORE_STEPS_PER_UPDATE:.0f} | "
            f"{versus_gpu} | {CPU_BASELINE_STEP_SECONDS / step:.2f}× | "
            f"{yes_no(step <= STEP_BUDGET_SECONDS)} |"
        )
    lines += ["", "Above 1× is faster.", ""]
    return lines


def best_single(single: Sequence[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    rows = [row for row in latest_by(single, "variant") if "step_s" in row]
    return min(rows, key=lambda row: row["step_s"]) if rows else None


def section_multi(multi: Sequence[Mapping[str, Any]]) -> List[str]:
    rows = latest_by(multi, "variant", "runs")
    if not rows:
        return []
    lines = [
        "## Many runs in one process",
        "",
        "All K runs advance together, so each run's update takes "
        "(s per step × 1000) of wall time. That figure decides the time limit; "
        "updates per hour across all K runs measures how well the GPU is used.",
        "",
        "| Version | K | s per step | s per update, each run | Updates per hour, all runs | Peak memory (MB) | Fits 240 h? |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in sorted(rows, key=lambda item: (item["variant"], item["runs"])):
        if "step_s" not in row:
            reason = "out of memory" if row.get("oom") else "failed"
            lines.append(
                f"| `{row['variant']}` | {row['runs']} | {reason} | – | – | – | – |"
            )
            continue
        update = row["step_s"] * SCORE_STEPS_PER_UPDATE
        memory = (
            "not measured"
            if row["variant"].startswith("jax")
            else fmt(row.get("torch_peak_mem_mb"), 0)
        )
        lines.append(
            f"| `{row['variant']}` | {row['runs']} | {row['step_s']:.3f} | {update:.0f} | "
            f"{row['runs'] * 3600 / update:.1f} | {memory} | "
            f"{yes_no(update <= UPDATE_BUDGET_SECONDS)} |"
        )
    lines.append("")
    return lines


def best_multi(multi: Sequence[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    fitting = [
        row
        for row in latest_by(multi, "variant", "runs")
        if "step_s" in row and row["step_s"] <= STEP_BUDGET_SECONDS
    ]
    return (
        max(fitting, key=lambda row: (row["runs"], -row["step_s"])) if fitting else None
    )


def section_share(name: str, rows: Sequence[Mapping[str, Any]]) -> List[str]:
    data = [row for row in rows if "processes" in row]
    if not data:
        return []
    lines = [
        f"## Separate processes sharing the GPU, {name}",
        "",
        "Each process runs the real `DiasterRewardModel`. The update time is that of "
        "the slowest process and includes the step-reward network.",
        "",
        "| Processes | s per update, slowest | Updates per hour, all | GPU busy (%) | GPU memory peak (MB) | Fits 240 h? |",
        "|---:|---:|---:|---:|---:|---|",
    ]
    for row in data:
        if "update_s_slowest" not in row:
            reason = "out of memory" if row.get("oom") else "failed"
            errors = "; ".join(row.get("errors", []))[:80]
            lines.append(
                f"| {row['processes']} | {reason} ({errors}) | – | – | "
                f"{fmt(row.get('gpu_mem_used_mb_peak'), 0)} | – |"
            )
            continue
        lines.append(
            f"| {row['processes']} | {row['update_s_slowest']:.0f} | "
            f"{row['updates_per_hour_all_processes']:.1f} | {row['gpu_util_mean_pct']:.0f} | "
            f"{row['gpu_mem_used_mb_peak']:.0f} | {yes_no(row['fits_240h'])} |"
        )
    predicted = next((row for row in data if "predicted_max_processes" in row), None)
    if predicted:
        lines += [
            "",
            f"From one process's memory use, this GPU ({predicted['gpu_mem_total_mb']:.0f} MB) "
            f"should hold about {predicted['predicted_max_processes']} processes.",
        ]
    stopped = [row["stopped"] for row in rows if "stopped" in row]
    if stopped:
        lines += ["", f"Stopped: {stopped[-1]}."]
    lines.append("")
    return lines


def best_share(rows: Sequence[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    fitting = [row for row in rows if row.get("fits_240h")]
    return max(fitting, key=lambda row: row["processes"]) if fitting else None


def section_recommendation(
    single: Sequence[Mapping[str, Any]],
    multi: Sequence[Mapping[str, Any]],
    share_plain: Sequence[Mapping[str, Any]],
    share_mps: Sequence[Mapping[str, Any]],
) -> List[str]:
    options = []
    one = best_single(single)
    if one and one["step_s"] <= STEP_BUDGET_SECONDS:
        options.append(
            (
                1,
                f"one run per GPU with `{one['variant']}` ({one['step_s']:.3f} s per step)",
                "the runner as it is, plus that version if it is not the current code",
            )
        )
    together = best_multi(multi)
    if together:
        options.append(
            (
                together["runs"],
                f"{together['runs']} runs in one process with `{together['variant']}` ({together['step_s']:.3f} s per step)",
                "a runner mode that trains several seeds' reward models together",
            )
        )
    for label, rows in (("without MPS", share_plain), ("with MPS", share_mps)):
        shared = best_share(rows)
        if shared:
            options.append(
                (
                    shared["processes"],
                    f"{shared['processes']} separate processes {label} ({shared['update_s_slowest']:.0f} s per update)",
                    "no code changes"
                    + (
                        ", and the MPS daemon on the worker"
                        if label == "with MPS"
                        else ""
                    ),
                )
            )
    lines = ["## Recommendation", ""]
    if not options:
        lines += [
            "No measured setup keeps a Diaster run within 240 hours. Options: a longer "
            "time limit, or a smaller score schedule (a compromise on the reference).",
            "",
        ]
        return lines
    options.sort(key=lambda item: -item[0])
    runs, text, needs = options[0]
    lines += [
        f"Most Diaster runs per GPU within the time limit: **{text}**, "
        f"so {runs} run{'s' if runs != 1 else ''} at once. Needs: {needs}.",
        "",
        "All setups that fit, most runs first:",
        "",
    ]
    lines += [
        f"- {count} at once: {description}; needs {need}."
        for count, description, need in options
    ]
    lines.append("")
    return lines


def summarize(folder: str) -> str:
    check = read_jsonl(os.path.join(folder, "check.jsonl"))
    single = read_jsonl(os.path.join(folder, "single.jsonl"))
    multi = read_jsonl(os.path.join(folder, "multi.jsonl"))
    share_plain = read_jsonl(os.path.join(folder, "share-nomps.jsonl"))
    share_mps = read_jsonl(os.path.join(folder, "share-mps.jsonl"))
    lines = [
        "# Diaster GRU on GPU: summary",
        "",
        f"Generated by `python bin/py/perf/summarize_gpu.py` from `{os.path.basename(os.path.abspath(folder))}/`. "
        "HalfCheetah size: 64 episodes × 1000 steps × 23 inputs, GRU width 256.",
        "",
    ]
    lines += section_recommendation(single, multi, share_plain, share_mps)
    lines += section_environment(folder, check)
    lines += section_check(check)
    lines += section_single(single)
    lines += section_multi(multi)
    lines += section_share("without MPS", share_plain)
    lines += section_share("with MPS", share_mps)
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folder", help="results folder from run-gpu.sh")
    parser.add_argument("--out", default="", help="default: <folder>/summary.md")
    args = parser.parse_args()
    out = args.out or os.path.join(args.folder, "summary.md")
    text = summarize(args.folder)
    with open(out, "w", encoding="utf-8") as handle:
        handle.write(text)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
