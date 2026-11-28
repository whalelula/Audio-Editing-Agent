"""Run a single JSON task through the project's normal command-line entry point."""
import argparse
import json
from pathlib import Path
import subprocess


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path, help="Task JSON. Paths are relative to this file.")
    task_file = parser.parse_args().task.resolve()
    task = json.loads(task_file.read_text(encoding="utf-8"))
    launcher = Path(__file__).resolve().parents[1] / "run"
    command = [
        launcher, "--config", task_file.parent / task["config"],
        "run", "--audio", task_file.parent / task["audio"],
        "--instruction", task["instruction"],
        "--output-dir", task_file.parent / task["output_dir"],
    ]
    raise SystemExit(subprocess.run(command).returncode)
