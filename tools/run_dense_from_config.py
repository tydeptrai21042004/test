#!/usr/bin/env python3
"""Run one dense-prediction experiment from a committed YAML configuration."""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def cli_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        return ",".join(str(item) for item in value)
    return str(value)


def load_config(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("args"), dict):
        raise SystemExit(f"Invalid dense config: {path}")
    return payload


def build_command(payload: dict[str, Any], *, data_path: Path, output_dir: Path, device: str) -> list[str]:
    args = dict(payload["args"])
    args.update({"data_path": str(data_path), "output_dir": str(output_dir), "device": device})
    command = [sys.executable, str(ROOT / "dense_main.py")]
    for key, value in args.items():
        command.extend([f"--{key}", cli_value(value)])
    return command


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--data-path", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-if-complete", action="store_true")
    ns = parser.parse_args(argv)

    config_path = ns.config if ns.config.is_absolute() else ROOT / ns.config
    payload = load_config(config_path)
    output_dir = ns.output_dir if ns.output_dir.is_absolute() else ROOT / ns.output_dir
    data_path = ns.data_path if ns.data_path.is_absolute() else ROOT / ns.data_path
    summary = output_dir / "summary.json"
    if ns.skip_if_complete and summary.is_file():
        print(json.dumps({"status": "skipped_complete", "summary": str(summary)}, indent=2))
        return 0

    command = build_command(payload, data_path=data_path.resolve(), output_dir=output_dir.resolve(), device=ns.device)
    # Parser validation catches stale/unknown CLI fields before an expensive run.
    from dense_main import build_parser
    build_parser().parse_args(command[2:])
    print(shlex.join(command), flush=True)
    if ns.dry_run:
        return 0
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "resolved_command.json").write_text(json.dumps(command, indent=2) + "\n", encoding="utf8")
    return subprocess.run(command, cwd=ROOT).returncode


if __name__ == "__main__":
    raise SystemExit(main())
