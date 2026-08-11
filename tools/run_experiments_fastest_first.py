#!/usr/bin/env python3
"""Run non-ablation manuscript experiments in fastest-to-slowest target order.

The order is declared in configs/run_order/experiments_fastest_to_slowest.yaml.
Each target remains a self-contained Kaggle-sized experiment group. Per-run YAML
files are materialized under the selected output directory, never into configs/.
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCHEDULE = ROOT / "configs" / "run_order" / "experiments_fastest_to_slowest.yaml"


def load_schedule(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("experiments"), list):
        raise SystemExit(f"Invalid experiment schedule: {path}")
    ranks = [int(item["rank"]) for item in data["experiments"]]
    if ranks != list(range(1, len(ranks) + 1)):
        raise SystemExit("Schedule ranks must be contiguous starting at 1.")
    return data


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--schedule", type=Path, default=DEFAULT_SCHEDULE)
    p.add_argument("--list", action="store_true", help="Print the ordered target list and exit.")
    p.add_argument("--rank", type=int, default=0, help="Run exactly one ranked experiment target.")
    p.add_argument("--start-rank", type=int, default=1)
    p.add_argument("--end-rank", type=int, default=0, help="0 means through the final experiment.")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--device", default="cuda")
    p.add_argument("--data-root", type=Path, default=ROOT / "data")
    p.add_argument("--output-root", type=Path, default=ROOT / "outputs" / "experiment_reruns")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--download-dense", action="store_true")
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--skip-if-complete", action="store_true")
    p.add_argument("--continue-on-error", action="store_true")
    ns = p.parse_args()

    schedule_path = ns.schedule if ns.schedule.is_absolute() else ROOT / ns.schedule
    schedule = load_schedule(schedule_path)
    experiments = schedule["experiments"]

    if ns.list:
        print("Fastest -> slowest non-ablation experiment order")
        for item in experiments:
            print(
                f"{int(item['rank']):02d}. {item['target']} "
                f"[{item['family']}; {item.get('dataset')}; {item.get('backbone_or_pipeline')}; "
                f"{item.get('epochs')} ep; {item.get('run_count')} runs]"
            )
        return 0

    if ns.rank:
        selected = [item for item in experiments if int(item["rank"]) == ns.rank]
        if not selected:
            raise SystemExit(f"Rank {ns.rank} is outside 1..{len(experiments)}")
    else:
        end = ns.end_rank or len(experiments)
        if not (1 <= ns.start_rank <= end <= len(experiments)):
            raise SystemExit(f"Invalid rank range {ns.start_rank}..{end}; valid range is 1..{len(experiments)}")
        selected = [item for item in experiments if ns.start_rank <= int(item["rank"]) <= end]

    output_root = ns.output_root if ns.output_root.is_absolute() else ROOT / ns.output_root
    data_root = ns.data_root if ns.data_root.is_absolute() else ROOT / ns.data_root
    output_root.mkdir(parents=True, exist_ok=True)

    plan = {
        "schedule": str(schedule_path),
        "seeds": ns.seeds,
        "selected_ranks": [int(item["rank"]) for item in selected],
        "targets": [item["target"] for item in selected],
        "experiments": selected,
    }
    (output_root / "target_execution_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    failures = []
    for position, item in enumerate(selected, 1):
        rank = int(item["rank"])
        target = item["target"]
        family = item["family"]
        target_output = output_root / f"{rank:02d}_{target}"
        manifest = ROOT / item["manifest"]

        if family == "classification":
            command = [
                sys.executable, str(ROOT / "tools" / "run_cnn_paper.py"),
                "--manifest", str(manifest), "--target", target, "--methods", "target",
                "--seeds", ns.seeds, "--data-path", str(data_root), "--device", ns.device,
                "--output-root", str(target_output),
            ]
        elif family == "dense":
            command = [
                sys.executable, str(ROOT / "tools" / "run_dense_paper.py"),
                "--manifest", str(manifest), "--target", target, "--methods", "target",
                "--seeds", ns.seeds, "--data-root", str(data_root), "--device", ns.device,
                "--num-workers", str(ns.num_workers), "--output-root", str(target_output),
            ]
            if ns.download_dense:
                command.append("--download")
        else:
            raise SystemExit(f"Unknown schedule family: {family}")

        if ns.plan_only:
            command.append("--plan-only")
        if ns.dry_run:
            command.append("--dry-run")
        if ns.skip_if_complete:
            command.append("--skip-if-complete")
        if family == "dense" and ns.continue_on_error:
            command.append("--continue-on-error")

        print(f"[{position}/{len(selected)} | rank {rank:02d}] {shlex.join(command)}", flush=True)
        completed = subprocess.run(command, cwd=ROOT)
        if completed.returncode:
            failures.append({"rank": rank, "target": target, "returncode": completed.returncode})
            if not ns.continue_on_error:
                break

    report = {"selected": len(selected), "failures": failures}
    (output_root / "target_execution_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
