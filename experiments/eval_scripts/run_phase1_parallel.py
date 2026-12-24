#!/usr/bin/env python3
"""Parallel multi-session MMAE batch runner with shared-GPU queueing for editing-agent v2 & v0."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from typing import Any

TERMINAL_STATUSES = {"completed", "uncertain", "incomplete", "agent_error", "cancelled"}
TRANSIENT_API_PATTERNS = (
    "malformed_response",
    "tool input is invalid json",
    "rate limit",
    "too many requests",
    "http 429",
    "http 502",
    "http 503",
    "http 504",
    "econnreset",
    "etimedout",
    "connection reset",
    "upstream",
)


def is_transient_agent_error(task_dir: Path, report: dict[str, Any]) -> bool:
    if report.get("status") != "agent_error":
        return False
    haystack = " ".join(str(report.get(k) or "") for k in ("error", "reason"))
    stderr_log = task_dir / "logs" / "dsh-stderr.log"
    if stderr_log.is_file():
        try:
            haystack += " " + stderr_log.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            pass
    low = haystack.lower()
    return any(pat in low for pat in TRANSIENT_API_PATTERNS)


def load_tasks(dataset_dir: Path, selection_file: Path, output_root: Path, limit: int | None = None) -> list[dict[str, Any]]:
    import csv
    sel = json.loads(selection_file.read_text(encoding="utf-8"))
    selected_ids = sel["selected_ids"]
    if limit is not None:
        selected_ids = selected_ids[:limit]
    wanted = set(selected_ids)
    by_id: dict[str, dict[str, Any]] = {}
    with (dataset_dir / "metadata.csv").open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["id"] in wanted:
                audio_files = json.loads(row["audio_files"])
                paths = [(dataset_dir / p).resolve() for p in audio_files]
                by_id[row["id"]] = {
                    "id": row["id"],
                    "modality": row["modality"].strip(),
                    "complexity": row["complexity"].strip(),
                    "instruction": row["instruction"].strip(),
                    "audio": str(paths[0]),
                    "reference_audio": str(paths[1]) if len(paths) >= 2 else None,
                    "output_dir": str((output_root / row["modality"].strip() / row["id"]).resolve()),
                }
    tasks = []
    for sid in selected_ids:
        if sid not in by_id:
            raise ValueError(f"Sample ID not found in metadata.csv: {sid}")
        tasks.append(by_id[sid])
    return tasks


def existing_terminal_report(task_dir: Path) -> dict[str, Any] | None:
    rp = task_dir / "report.json"
    if not rp.is_file():
        return None
    try:
        data = json.loads(rp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if data.get("status") in TERMINAL_STATUSES else None


def archive_incomplete(task_dir: Path, output_root: Path) -> None:
    if not task_dir.exists():
        return
    arch = output_root / ".interrupted"
    arch.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    dst = arch / f"{task_dir.name}-{stamp}"
    i = 1
    while dst.exists():
        dst = arch / f"{task_dir.name}-{stamp}-{i}"
        i += 1
    shutil.move(str(task_dir), str(dst))


def run_one(repo_dir: Path, config_path: Path, task: dict[str, Any], output_root: Path, log_lock: threading.Lock, stats: dict[str, Any]) -> dict[str, Any]:
    task_dir = Path(task["output_dir"])
    sid = task["id"]
    t0 = time.monotonic()

    existing = existing_terminal_report(task_dir)
    if existing is not None:
        with log_lock:
            stats["done"] += 1
            stats["reused"] += 1
            print(f"[{time.strftime('%H:%M:%S')}] REUSED {stats['done']}/{stats['total']} id={sid} status={existing['status']}", flush=True)
        return {"id": sid, "status": existing["status"], "output_path": existing.get("output_path"), "reused": True, "elapsed": 0.0}

    if task_dir.exists():
        archive_incomplete(task_dir, output_root)
    task_dir.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(repo_dir / "run"),
        "--config", str(config_path),
        "run",
        "--audio", task["audio"],
        "--instruction", task["instruction"],
        "--output-dir", str(task_dir),
    ]
    if task["reference_audio"]:
        cmd.extend(["--reference-audio", task["reference_audio"]])

    env = os.environ.copy()
    env["SPEECH_AGENT_NO_BWRAP"] = "1"
    env["SPEECH_AGENT_QUEUE_ON_DEMAND"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    log_dir = output_root / ".worker_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{sid}.log"

    with log_lock:
        print(f"[{time.strftime('%H:%M:%S')}] START  id={sid} ({task['modality']}/{task['complexity']})", flush=True)

    report = None
    proc = None
    for attempt in range(2):
        mode = "wb" if attempt == 0 else "ab"
        with log_file.open(mode) as lf:
            if attempt > 0:
                lf.write(f"\n=== RETRY attempt={attempt + 1} after transient API agent_error ===\n".encode("utf-8"))
                lf.flush()
            proc = subprocess.run(cmd, cwd=str(repo_dir), env=env, stdout=lf, stderr=subprocess.STDOUT)
        report = existing_terminal_report(task_dir)
        if attempt == 0 and report is not None and is_transient_agent_error(task_dir, report):
            with log_lock:
                print(f"[{time.strftime('%H:%M:%S')}] RETRY  id={sid} after transient API error: {(report.get('error') or report.get('reason') or '')[:100]}", flush=True)
            archive_incomplete(task_dir, output_root)
            task_dir.parent.mkdir(parents=True, exist_ok=True)
            time.sleep(5.0)
            continue
        break

    elapsed = time.monotonic() - t0
    if report is None:
        report = {
            "status": "agent_error",
            "output_path": None,
            "instruction": task["instruction"],
            "reason": f"Agent exited with code {proc.returncode} without terminal report.json (see {log_file})",
            "stage": "parallel-runner",
        }
        task_dir.mkdir(parents=True, exist_ok=True)
        (task_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    with log_lock:
        stats["done"] += 1
        if report["status"] == "completed" and report.get("output_path"):
            stats["completed"] += 1
        else:
            stats["non_completed"] += 1
        wall = time.monotonic() - stats["t_start"]
        ran = stats["done"] - stats["reused"]
        rate = (wall / ran) if ran > 0 else 0.0
        rem = (stats["total"] - stats["done"]) * rate
        print(
            f"[{time.strftime('%H:%M:%S')}] DONE   {stats['done']}/{stats['total']} id={sid} "
            f"status={report['status']} out={bool(report.get('output_path'))} "
            f"sample={elapsed:.1f}s wall={wall/60:.1f}m eta={rem/60:.1f}m",
            flush=True,
        )

    return {
        "id": sid,
        "status": report["status"],
        "output_path": report.get("output_path"),
        "reused": False,
        "elapsed": round(elapsed, 2),
        "returncode": proc.returncode,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-dir", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--dataset-dir", type=Path, default=Path("/root/autodl-tmp/MMAE"))
    ap.add_argument("--selection-file", type=Path, default=Path("/root/autodl-tmp/eval-suite/selection_holdout100.json"))
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--stop-models-after", action="store_true")
    args = ap.parse_args()

    repo_dir = args.repo_dir.resolve()
    config_path = args.config.resolve()
    output_root = args.output_dir.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    tasks = load_tasks(args.dataset_dir, args.selection_file, output_root, limit=args.limit)
    print(f"[{time.strftime('%H:%M:%S')}] Loaded {len(tasks)} tasks, workers={args.workers}, repo={repo_dir.name}, config={config_path.name}", flush=True)

    # 1. Preload persistent services (only enabled engines NOT in on_demand)
    env = os.environ.copy()
    env["SPEECH_AGENT_NO_BWRAP"] = "1"
    env["SPEECH_AGENT_QUEUE_ON_DEMAND"] = "1"
    cfg_data = json.loads(config_path.read_text(encoding="utf-8"))
    ms = cfg_data.get("model_services") or {}
    if not ms and (repo_dir / "config" / "local.json").is_file():
        ms = json.loads((repo_dir / "config" / "local.json").read_text(encoding="utf-8")).get("model_services") or {}
    enabled = ms.get("enabled") or []
    on_demand = set(ms.get("on_demand") or [])
    preloaded = [e for e in enabled if e not in on_demand]
    if preloaded:
        for eng in preloaded:
            print(f"[{time.strftime('%H:%M:%S')}] Starting persistent model service: {eng}...", flush=True)
            subprocess.run([str(repo_dir / "run"), "--config", str(config_path), "models", "start", "--engine", eng], cwd=str(repo_dir), env=env, check=True)
        print(f"[{time.strftime('%H:%M:%S')}] Persistent model services ready: {preloaded}", flush=True)
    else:
        print(f"[{time.strftime('%H:%M:%S')}] All enabled engines are on_demand; skipping preload.", flush=True)

    log_lock = threading.Lock()
    stats = {"done": 0, "reused": 0, "completed": 0, "non_completed": 0, "total": len(tasks), "t_start": time.monotonic()}
    results: list[dict[str, Any]] = []

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(run_one, repo_dir, config_path, t, output_root, log_lock, stats) for t in tasks]
            for fut in as_completed(futs):
                results.append(fut.result())
    finally:
        if args.stop_models_after:
            print(f"[{time.strftime('%H:%M:%S')}] Stopping all model services...", flush=True)
            subprocess.run([str(repo_dir / "run"), "--config", str(config_path), "models", "stop"], cwd=str(repo_dir), env=env, check=False)

    summary = {
        "repo": str(repo_dir),
        "config": str(config_path),
        "workers": args.workers,
        "total": len(tasks),
        "completed": sum(r["status"] == "completed" and bool(r.get("output_path")) for r in results),
        "with_output": sum(bool(r.get("output_path")) for r in results),
        "wall_seconds": round(time.monotonic() - stats["t_start"], 2),
        "results": sorted(results, key=lambda x: x["id"]),
    }
    (output_root / "parallel_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[{time.strftime('%H:%M:%S')}] BATCH_COMPLETE completed={summary['completed']}/{summary['total']} wall={summary['wall_seconds']/60:.1f}m", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
