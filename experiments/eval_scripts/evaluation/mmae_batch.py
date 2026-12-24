"""Batch-run the audio Agent on a reproducibly sampled MMAE subset."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any

from evaluation.mmae import COMPLEXITIES, MODALITIES, TERMINAL_AGENT_STATUSES, load_metadata
from evaluation.batch_report import generate_batch_report
from speech_agent.audio.storage import write_json


@dataclass
class BatchOptions:
    dataset_dir: Path
    output_dir: Path
    complexities: tuple[str, ...] = ()
    modalities: tuple[str, ...] = ()
    sample_ids: tuple[str, ...] = ()
    sample_size: int | None = None
    seed: int = 0
    dry_run: bool = False


class BatchPaused(RuntimeError):
    """A retryable infrastructure interruption stopped the batch."""


PAUSE_FILE = ".batch-pause-requested.json"
OOM_MARKERS = (
    "cuda out of memory",
    "cuda oom",
    "outofmemoryerror",
    "cuda error: out of memory",
)
RETRYABLE_MARKERS = (
    "[errno 32] broken pipe",
    "engine exited or was cancelled",
    "model service unavailable",
    "service startup failed",
)
DEPENDENCY_MARKERS = (
    'modulenotfounderror:', 'importerror:', 'undefined symbol:',
    'cannot open shared object file', 'libsndfile library not found',
    'could not load libtorchcodec', 'dll load failed',
)


def select_batch_items(items: list[dict[str, Any]], options: BatchOptions) -> list[dict[str, Any]]:
    selected = [
        item for item in items
        if (not options.complexities or item["raw"]["complexity"] in options.complexities)
        and (not options.modalities or item["raw"]["modality"] in options.modalities)
    ]
    if options.sample_ids:
        if options.sample_size is not None:
            raise ValueError("--sample-id cannot be combined with --sample-size")
        if len(set(options.sample_ids)) != len(options.sample_ids):
            raise ValueError("--sample-id values must be distinct")
        by_id = {item["raw"]["id"]: item for item in selected}
        missing = [sample_id for sample_id in options.sample_ids if sample_id not in by_id]
        if missing:
            raise ValueError(
                "requested MMAE sample IDs do not match the selected filters: "
                + ", ".join(missing)
            )
        return [by_id[sample_id] for sample_id in options.sample_ids]
    if not selected:
        raise ValueError("no MMAE samples match the selected complexity/modality filters")
    if options.sample_size is not None:
        if options.sample_size < 1:
            raise ValueError("sample size must be positive")
        if options.sample_size > len(selected):
            raise ValueError(
                f"sample size {options.sample_size} exceeds {len(selected)} matching MMAE samples"
            )
    rng = random.Random(options.seed)
    if options.sample_size is not None:
        return rng.sample(selected, options.sample_size)
    result = list(selected)
    rng.shuffle(result)
    return result


def task_from_item(item: dict[str, Any], dataset_dir: Path, output_root: Path) -> SimpleNamespace:
    raw = item["raw"]
    audio_files = item["audio_files"]
    if not 1 <= len(audio_files) <= 2:
        raise ValueError(
            f"MMAE id {raw['id']} has {len(audio_files)} input audio files; "
            "the Agent project supports at most one source and one reference"
        )
    paths = [(dataset_dir / value).resolve() for value in audio_files]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise ValueError(f"MMAE input audio is missing: {missing[0]}")
    instruction = raw.get("instruction", "").strip()
    if not instruction:
        raise ValueError(f"MMAE instruction is empty for id {raw['id']}")
    modality = raw.get("modality", "").strip()
    if not modality or Path(modality).name != modality:
        raise ValueError(f"MMAE modality is invalid for id {raw['id']}: {modality!r}")
    return SimpleNamespace(
        sample_id=raw["id"],
        audio=paths[0],
        reference_audio=paths[1] if len(paths) == 2 else None,
        instruction=instruction,
        output_dir=output_root / modality / raw["id"],
    )


def _existing_terminal_report(task_dir: Path) -> dict[str, Any] | None:
    path = task_dir / "report.json"
    if not path.is_file():
        return None
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return report if report.get("status") in TERMINAL_AGENT_STATUSES else None


def _failure_report(task_dir: Path, instruction: str, reason: str) -> dict[str, Any]:
    report = {
        "status": "agent_error",
        "output_path": None,
        "instruction": instruction,
        "reason": reason,
        "stage": "mmae-batch",
    }
    task_dir.mkdir(parents=True, exist_ok=True)
    write_json(task_dir / "report.json", report)
    return report


def _archive_task_dir(task_dir: Path, output_root: Path, reason: str) -> Path | None:
    if not task_dir.exists():
        return None
    archive_root = output_root / ".interrupted"
    archive_root.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    destination = archive_root / f"{task_dir.name}-{stamp}"
    counter = 1
    while destination.exists():
        destination = archive_root / f"{task_dir.name}-{stamp}-{counter}"
        counter += 1
    shutil.move(str(task_dir), str(destination))
    write_json(destination / "batch-interruption.json", {
        "reason": reason,
        "archived_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    return destination


def _request_pause(output_root: Path, reason: str) -> None:
    write_json(output_root / PAUSE_FILE, {
        "reason": reason,
        "requested_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })


def _has_error_evidence(task_dir: Path, markers: tuple[str, ...]) -> bool:
    suffixes = {".json", ".jsonl", ".log", ".txt"}
    for path in task_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in suffixes:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace").lower()
        except OSError:
            continue
        if any(marker in text for marker in markers):
            return True
    return False


def _has_retryable_evidence(task_dir: Path) -> bool:
    return _has_error_evidence(task_dir, RETRYABLE_MARKERS)


def _dependency_failure(task_dir: Path) -> str | None:
    """Only actual tool errors trip the gate, never instructions or agent prose."""
    for path in task_dir.glob('turns/*/events/*.json'):
        try:
            event = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if event.get('action') != 'tool_failed':
            continue
        details = event.get('details', {})
        error = str(details.get('error', ''))
        if any(marker in error.lower() for marker in DEPENDENCY_MARKERS):
            return f'{details.get("name", "tool")}: {error}'
    return None


def _stop_child(process: subprocess.Popen[Any], timeout: float = 60.0) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGINT)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=30)


def _run_isolated_task(task: SimpleNamespace, config: dict[str, Any], output_root: Path) -> int:
    payload = {
        "config": config,
        "task": {
            "sample_id": task.sample_id,
            "audio": str(task.audio),
            "reference_audio": str(task.reference_audio) if task.reference_audio else None,
            "instruction": task.instruction,
            "output_dir": str(task.output_dir),
        },
    }
    process = subprocess.Popen(
        [sys.executable, "-m", "speech_agent.interfaces.mmae_batch_worker"],
        cwd=Path(__file__).resolve().parents[1],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        text=True,
        start_new_session=True,
    )
    assert process.stdin is not None
    try:
        json.dump(payload, process.stdin, ensure_ascii=False, default=str)
        process.stdin.close()
        while process.poll() is None:
            if (output_root / PAUSE_FILE).is_file():
                _stop_child(process)
                raise BatchPaused("GPU monitor requested a pause")
            time.sleep(1)
        return int(process.returncode)
    except BaseException:
        _stop_child(process)
        raise


def _selection_record(options: BatchOptions, selected: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "dataset_dir": str(options.dataset_dir.resolve()),
        "output_dir": str(options.output_dir.resolve()),
        "complexity": list(options.complexities),
        "modality": list(options.modalities),
        "sample_ids": list(options.sample_ids),
        "sample_size": options.sample_size,
        "seed": options.seed,
        "dry_run": options.dry_run,
        "selected_ids": [item["raw"]["id"] for item in selected],
    }


def _batch_result(
    selection: dict[str, Any], selected: list[dict[str, Any]],
    outcomes: dict[str, dict[str, Any]], *,
    paused: bool = False, pause_reason: str | None = None,
) -> dict[str, Any]:
    ordered = [
        outcomes[item["raw"]["id"]]
        for item in selected
        if item["raw"]["id"] in outcomes
    ]
    return {
        **selection,
        "samples": len(selected),
        "processed": len(ordered),
        "pending": len(selected) - len(ordered),
        "completed": sum(value["status"] == "completed" for value in ordered),
        "failed": sum(value["status"] != "completed" for value in ordered),
        "with_output": sum(bool(value.get("output_path")) for value in ordered),
        "without_output": sum(not value.get("output_path") for value in ordered),
        "paused": paused,
        "pause_reason": pause_reason,
        "results": ordered,
    }


def run_batch(options: BatchOptions, config: dict[str, Any]) -> dict[str, Any]:
    metadata = options.dataset_dir / "metadata.csv"
    _, items = load_metadata(metadata)
    selected = select_batch_items(items, options)
    output_root = options.output_dir.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    selection = _selection_record(options, selected)
    write_json(output_root / "batch-selection.json", selection)
    if options.dry_run:
        result = _batch_result(selection, selected, {})
        write_json(output_root / "batch-results.json", result)
        return result

    tasks: list[tuple[dict[str, Any], SimpleNamespace]] = []
    outcomes: dict[str, dict[str, Any]] = {}
    for item in selected:
        raw = item["raw"]
        task_dir = output_root / raw["modality"] / raw["id"]
        existing = _existing_terminal_report(task_dir)
        if existing is not None:
            outcomes[raw["id"]] = {
                "id": raw["id"], "status": existing["status"],
                "output_path": existing.get("output_path"), "reused": True,
            }
            continue
        if task_dir.exists():
            archived = _archive_task_dir(
                task_dir, output_root, "non-terminal project found during batch resume",
            )
            print(f"[MMAE batch] archived interrupted project: {archived}", file=sys.stderr)
        try:
            tasks.append((item, task_from_item(item, options.dataset_dir, output_root)))
        except Exception as exc:
            report = _failure_report(task_dir, raw.get("instruction", ""), str(exc))
            outcomes[raw["id"]] = {
                "id": raw["id"], "status": report["status"],
                "output_path": None, "reused": False, "error": str(exc),
            }

    pause_reason: str | None = None
    if tasks:
        from speech_agent.configuration.loader import load_credentials
        from speech_agent.installation.runtime import task_runtime_config, verify_runtime
        from speech_agent.installation.preflight import asset_checks, engine_checks
        from speech_agent.models.lifecycle import prepared_model_services

        try:
            credentials = load_credentials({"dsh": config.get("dsh", {})})
            missing = [config[name].get("api_key_env", name) for name, ok in credentials.items() if not ok]
            if missing:
                raise ValueError("Missing API credentials: " + ", ".join(missing))
            task_config = task_runtime_config(config)
            try:
                verify_runtime(task_config)
            except Exception as exc:
                write_json(output_root / 'batch-preflight.json', {
                    'ready': False, 'checks': [{'name': 'installation.runtime',
                                              'ok': False, 'detail': str(exc)}],
                })
                raise
            checks = asset_checks(task_config) + engine_checks(task_config)
            failed = [item for item in checks if not item['ok']]
            write_json(output_root / 'batch-preflight.json', {
                'ready': not failed, 'checks': checks,
                'scope': 'Assets, locked environments, adapter imports and native audio codec; no inference',
            })
            if failed:
                raise RuntimeError('Batch preflight failed: ' + '; '.join(
                    f'{item["name"]}: {item["detail"]}' for item in failed))
            with prepared_model_services(config):
                for position, (_, task) in enumerate(tasks, start=1):
                    if (output_root / PAUSE_FILE).is_file():
                        raise BatchPaused("GPU monitor requested a pause between samples")
                    print(
                        f"[MMAE batch] {position}/{len(tasks)} id={task.sample_id} "
                        f"output={task.output_dir}",
                        file=sys.stderr,
                        flush=True,
                    )
                    try:
                        returncode = _run_isolated_task(task, config, output_root)
                    except BatchPaused:
                        archived = _archive_task_dir(
                            task.output_dir, output_root, "GPU monitor paused the active sample",
                        )
                        print(f"[MMAE batch] paused; archived active project: {archived}", file=sys.stderr)
                        raise

                    report = _existing_terminal_report(task.output_dir)
                    dependency_error = _dependency_failure(task.output_dir)
                    if dependency_error:
                        # A fallback can finish the sample while its model environment
                        # remains broken. Retain its evidence and pause the batch.
                        if report is not None:
                            outcomes[task.sample_id] = {
                                'id': task.sample_id, 'status': report['status'],
                                'output_path': report.get('output_path'), 'reused': False,
                                'dependency_error': dependency_error, 'requires_review': True,
                            }
                        reason = f'Model dependency failure in sample {task.sample_id}: {dependency_error}'
                        _request_pause(output_root, reason)
                        raise BatchPaused(reason)
                    if report is None or report["status"] != "completed":
                        if _has_retryable_evidence(task.output_dir):
                            reason = (
                                f"retryable GPU/service failure in sample {task.sample_id} "
                                f"(worker exit {returncode})"
                            )
                            archived = _archive_task_dir(task.output_dir, output_root, reason)
                            print(f"[MMAE batch] retryable failure; archived: {archived}", file=sys.stderr)
                            _request_pause(output_root, reason)
                            raise BatchPaused(reason)
                        if _has_error_evidence(task.output_dir, OOM_MARKERS):
                            # A long sample can exhaust a healthy model service's GPU.
                            # Keep its evidence and record a terminal sample failure.
                            report = {
                                "instruction": task.instruction,
                                "reason": "GPU out of memory while processing this sample",
                                "stage": "mmae-batch",
                                **(report or {}),
                                "status": "uncertain",
                                "output_path": None,
                            }
                            write_json(task.output_dir / "report.json", report)
                    if report is None:
                        reason = f"isolated Agent exited with code {returncode} without a terminal report"
                        archived = _archive_task_dir(task.output_dir, output_root, reason)
                        print(f"[MMAE batch] retryable failure; archived: {archived}", file=sys.stderr)
                        _request_pause(output_root, reason)
                        raise BatchPaused(reason)
                    outcome = {
                        "id": task.sample_id, "status": report["status"],
                        "output_path": report.get("output_path"), "reused": False,
                    }
                    if returncode not in {0, 2}:
                        outcome["error"] = f"isolated Agent exited with code {returncode}"
                    outcomes[task.sample_id] = outcome
                    write_json(
                        output_root / "batch-results.json",
                        _batch_result(selection, selected, outcomes),
                    )
        except BatchPaused as exc:
            pause_reason = str(exc)
        except Exception as exc:
            pause_reason = f"{type(exc).__name__}: {exc}"
            _request_pause(output_root, pause_reason)
            print(
                f"[MMAE batch] infrastructure failure; leaving pending samples retryable: "
                f"{pause_reason}",
                file=sys.stderr,
                flush=True,
            )

    result = _batch_result(
        selection, selected, outcomes,
        paused=pause_reason is not None, pause_reason=pause_reason,
    )
    write_json(output_root / "batch-results.json", result)
    # Read existing Judge metrics and classify every selected instruction,
    # including pending tasks, then analyze adopted output lineage and each
    # failed IFR/CR requirement in overview, and write task averages
    # alongside the HTML with combined task-type/EMR/search filters,
    # without starting an evaluation service.
    generate_batch_report(output_root, batch_result=result, selected=selected)
    return result


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset-dir", type=Path, required=True, help="MMAE directory containing metadata.csv.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Root for <modality>/<id> Agent projects.")
    parser.add_argument(
        "--complexity", action="append", choices=COMPLEXITIES, default=[],
        help="Select a complexity; repeat for several (default: all).",
    )
    parser.add_argument(
        "--modality", action="append", choices=MODALITIES, default=[],
        help="Select a modality; repeat for several (default: all).",
    )
    parser.add_argument(
        "--sample-id", action="append", default=[],
        help="Run one exact MMAE sample ID; repeat for several (preserves argument order).",
    )
    parser.add_argument("--sample-size", type=int, help="Randomly sample this many matching rows.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for sampling/order (default: 0).")
    parser.add_argument("--dry-run", action="store_true", help="Only write the deterministic selection; do not run Agents.")


def options_from_args(args: argparse.Namespace) -> BatchOptions:
    return BatchOptions(
        dataset_dir=args.dataset_dir, output_dir=args.output_dir,
        complexities=tuple(args.complexity), modalities=tuple(args.modality),
        sample_ids=tuple(args.sample_id),
        sample_size=args.sample_size, seed=args.seed, dry_run=args.dry_run,
    )
